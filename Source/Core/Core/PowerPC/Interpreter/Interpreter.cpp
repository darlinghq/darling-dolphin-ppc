// Copyright 2008 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/Interpreter/Interpreter.h"

#include <atomic>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "Common/CommonTypes.h"
#include "Common/FPURoundMode.h"
#include "Core/PowerPC/Host.h"
#include "Core/PowerPC/HostFault.h"
#include "Core/PowerPC/Interpreter/ExceptionUtils.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"

namespace
{
// The interpreter whose guest code the thread is running in Run(); null while the host handles a
// system call or an exception, so that the host's own faults are not taken for the guest's. The
// signal handler reads it, and the library is dlopen'ed: the default TLS model could call malloc.
__attribute__((tls_model("initial-exec"))) thread_local Interpreter* t_guest_interpreter = nullptr;
}  // namespace

void Interpreter::UpdatePC()
{
  m_ppc_state.pc = m_ppc_state.npc;
}

Interpreter::Interpreter(PowerPC::PowerPCState& ppc_state, PowerPC::MMU& mmu)
    : m_ppc_state(ppc_state), m_mmu(mmu)
{
}

Interpreter::Interpreter(PowerPC::PowerPCState& ppc_state, PowerPC::MMU& mmu, PowerPC::Host& host)
    : Interpreter(ppc_state, mmu)
{
  SetHost(&host);
}

Interpreter::~Interpreter() = default;

void Interpreter::SingleStep()
{
  m_ppc_state.npc = m_ppc_state.pc + sizeof(UGeckoInstruction);
  UGeckoInstruction inst;
  m_frame->fetching_instruction = true;
  std::atomic_signal_fence(std::memory_order_acq_rel);
  inst.hex = m_mmu.Read_Opcode(m_ppc_state.pc);
  std::atomic_signal_fence(std::memory_order_acq_rel);
  m_frame->fetching_instruction = false;

  if (inst.hex != 0)
  {
    // MSR[FP] is always set in user mode: the floating-point unit is never unavailable.
    RunInterpreterOp(*this, inst);
    if (m_ppc_state.Exceptions != 0)
    {
      CheckExceptions();
    }
  }
  else
  {
    // 0 is not an instruction
    GenerateProgramException(m_ppc_state, ProgramExceptionCause::IllegalInstruction);
    CheckExceptions();
  }

  UpdatePC();
}

// The guest's floating-point mode (FPSCR[RN] and FPSCR[NI]) is the host thread's while the guest
// runs, and the host's own while the host handles a system call or an exception.
template <typename F>
void Interpreter::CallHost(F&& f)
{
  Interpreter* const guest = t_guest_interpreter;
  t_guest_interpreter = nullptr;
  Common::FPU::LoadDefaultSIMDState();
  m_ppc_state.MaterializeFPRF();
  f();
  PowerPC::RoundingModeUpdated(m_ppc_state);
  t_guest_interpreter = guest;
}

bool Interpreter::HandleHostFault(const void* host_address)
{
  Interpreter* const interpreter = t_guest_interpreter;
  if (interpreter == nullptr)
    return false;
  const uintptr_t base = interpreter->m_mmu.GetBase();
  const uintptr_t address = reinterpret_cast<uintptr_t>(host_address);
  if (address < base || address - base > UINT32_MAX)
    return false;
  interpreter->m_frame->fault_address = static_cast<u32>(address - base);
  // The instruction is abandoned where it faulted. A load or store with update has not updated its
  // base register yet; a multiple or string one may have moved some of its words, as the
  // architecture allows for a DSI.
  std::longjmp(interpreter->m_frame->fault_return, 1);
}

JitBase* Interpreter::RunningJit()
{
  const Interpreter* const interpreter = t_guest_interpreter;
  return interpreter == nullptr ? nullptr : interpreter->m_frame->jit;
}

void Interpreter::RaiseHostFault()
{
  const u32 address = m_frame->fault_address;
  if (m_frame->fetching_instruction)
  {
    m_frame->fetching_instruction = false;
    m_ppc_state.Exceptions |= EXCEPTION_ISI;
  }
  else
  {
    m_ppc_state.Exceptions |= EXCEPTION_DSI;
    m_ppc_state.spr[SPR_DAR] = address;
  }
  CheckExceptions();
  UpdatePC();
}

PowerPC::RunEnd Interpreter::Run(int max_instructions)
{
  return RunFrameLoop(m_frame->host, max_instructions);
}

PowerPC::RunEnd Interpreter::Run(PowerPC::Host& host, int max_instructions)
{
  return RunFrameLoop(&host, max_instructions);
}

PowerPC::RunEnd Interpreter::RunFrameLoop(PowerPC::Host* host, int max_instructions, RunLoop loop,
                                          JitBase* core)
{
  if (host == nullptr)
  {
    std::fprintf(stderr, "Interpreter::Run: no host\n");
    std::abort();
  }
  if (max_instructions < 0)
  {
    std::fprintf(stderr, "Interpreter::Run: negative instruction budget %d\n", max_instructions);
    std::abort();
  }
  if (m_frame->in_block)
  {
    std::fprintf(stderr, "Interpreter::Run: a run was entered from inside a block\n");
    std::abort();
  }
  PowerPC::EnsureSignalStack();
  const bool has_budget = max_instructions > 0;
  // A run nested in a host callback must leave the outer run's budget as it found it
  const int outer_downcount = m_ppc_state.downcount;
  // The interpreter counts down its budget in downcount. Another core keeps it in the frame.
  if (has_budget && loop == nullptr)
    m_ppc_state.downcount = max_instructions;
  PowerPC::RoundingModeUpdated(m_ppc_state);
  PowerPC::RunFrame frame;
  frame.host = host;
  frame.jit = core;
  frame.has_budget = has_budget;
  frame.budget_left = max_instructions;
  PowerPC::RunFrame* const outer_frame = m_frame;
  Interpreter* const outer = t_guest_interpreter;
  m_frame = &frame;
  // HandleHostFault comes back here, in the guest's floating-point mode
  bool after_fault = false;
  if (setjmp(frame.fault_return) != 0)
  {
    after_fault = true;
    frame.in_block = false;
    RaiseHostFault();
  }
  t_guest_interpreter = this;
  // The loop of another core returns only when the frame has stopped
  if (loop != nullptr && !frame.stop)
    loop(core, frame, after_fault);
  while (!frame.stop)
  {
    frame.end_block = false;
    while (!frame.end_block)
    {
      if (has_budget)
      {
        if (m_ppc_state.downcount <= 0)
        {
          frame.budget_exhausted = true;
          frame.stop = true;
          break;
        }
        m_ppc_state.downcount--;
      }
      if (InterruptRequested())
      {
        // The host says where to go on; end_block makes the loop look at frame.stop
        TakeInterrupt();
        break;
      }
      SingleStep();
    }
  }
  t_guest_interpreter = outer;
  m_frame = outer_frame;
  Common::FPU::LoadDefaultSIMDState();
  m_ppc_state.MaterializeFPRF();
  m_ppc_state.downcount = outer_downcount;
  return frame.budget_exhausted ? PowerPC::RunEnd::Budget : PowerPC::RunEnd::Stop;
}

void Interpreter::Stop()
{
  m_frame->stop = true;
  m_frame->end_block = true;
}

void Interpreter::unknown_instruction(Interpreter& interpreter, UGeckoInstruction inst)
{
  GenerateProgramException(interpreter.m_ppc_state, ProgramExceptionCause::IllegalInstruction);
}

void Interpreter::TakeInterrupt()
{
  // Cleared first: a request that comes in while the host runs is served at the next safe point
  m_base_frame.interrupt_requested.store(false, std::memory_order_relaxed);
  m_ppc_state.npc = m_ppc_state.pc;
  m_ppc_state.reserve = false;
  CallHost([this] { GetHost().Interrupt(m_ppc_state); });
  m_ppc_state.pc = m_ppc_state.npc;
  m_frame->end_block = true;
}

void Interpreter::CheckExceptions()
{
  if (m_ppc_state.Exceptions & EXCEPTION_SYSCALL)
  {
    // Execution goes on after the sc, unless the host says otherwise (npc).
    m_ppc_state.Exceptions &= ~EXCEPTION_SYSCALL;
    m_ppc_state.npc = m_ppc_state.pc + sizeof(UGeckoInstruction);
    CallHost([this] { GetHost().SystemCall(m_ppc_state, m_ppc_state.syscall_inst); });
  }
  else
  {
    // The host takes the exception and says where execution goes on (npc).
    m_ppc_state.npc = m_ppc_state.pc;
    CallHost([this] { GetHost().Exception(m_ppc_state); });
  }
  m_frame->end_block = true;
}
