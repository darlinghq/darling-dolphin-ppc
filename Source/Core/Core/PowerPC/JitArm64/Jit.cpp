// Copyright 2014 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/JitArm64/Jit.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <optional>
#include <utility>

#include <fmt/format.h>

#include "Common/Arm64Emitter.h"
#include "Common/CommonTypes.h"
#include "Common/Logging/Log.h"
#include "Common/MathUtil.h"
#include "Common/MsgHandler.h"
#include "Common/StringUtil.h"
#include "Common/Swap.h"

#include "Core/PowerPC/CPUContext.h"
#include "Core/PowerPC/Gekko.h"
#include "Core/PowerPC/Interpreter/Interpreter.h"
#include "Core/PowerPC/JitArm64/JitArm64_RegCache.h"
#include "Core/PowerPC/JitCommon/ConstantPropagation.h"
#include "Core/PowerPC/PowerPC.h"

using namespace Arm64Gen;

JitArm64::JitArm64(PowerPC::CPUContext& context, size_t code_size)
    : JitBase(context), m_float_emit(this), m_code_size(code_size)
{
}

JitArm64::~JitArm64() = default;

bool JitArm64::Init()
{
  InitFastmemArena();

  RefreshConfig();

  // Every guest thread has a context, so the code space is split into four regions rather than
  // upstream's 64 MiB each. JitArm64 emits farcode for every loadstore slow path, which grows
  // ~1.4-1.8x faster than near code on real PowerPC binaries, so give each far region 5/8 of its
  // half and each near region 3/8 (12 MiB near + 20 MiB far per half at the 64 MiB default).
  const size_t HALF_CODE_SIZE = m_code_size / 2;
  const size_t NEAR_CODE_SIZE = ((HALF_CODE_SIZE / 8) * 3) & ~size_t{3};
  const size_t FAR_CODE_SIZE = (HALF_CODE_SIZE - NEAR_CODE_SIZE) & ~size_t{3};
  const size_t TOTAL_CODE_SIZE = NEAR_CODE_SIZE * 2 + FAR_CODE_SIZE * 2;

  // We want the regions to be laid out in this order in memory:
  // m_far_code_0, m_near_code_0, m_near_code_1, m_far_code_1.
  // AddChildCodeSpace grabs space from the end of the parent region,
  // so we have to call AddChildCodeSpace in reverse order.
  AllocCodeSpace(TOTAL_CODE_SIZE);
  AddChildCodeSpace(&m_far_code_1, FAR_CODE_SIZE);
  AddChildCodeSpace(&m_near_code_1, NEAR_CODE_SIZE);
  AddChildCodeSpace(&m_near_code_0, NEAR_CODE_SIZE);
  AddChildCodeSpace(&m_far_code_0, FAR_CODE_SIZE);
  ASSERT(m_far_code_0.GetCodeEnd() == m_near_code_0.GetCodePtr());
  ASSERT(m_near_code_0.GetCodeEnd() == m_near_code_1.GetCodePtr());
  ASSERT(m_near_code_1.GetCodeEnd() == m_far_code_1.GetCodePtr());

  SetBlockLinkingEnabled(true);
  SetOptimizationEnabled(true);
  gpr.Init(this);
  fpr.Init(this);

  if (!blocks.Init())
    return false;

  code_block.m_stats = &js.st;
  code_block.m_gpa = &js.gpa;
  code_block.m_fpa = &js.fpa;

  InitBLROptimization();

  GenerateAsmAndResetFreeMemoryRanges();

  return true;
}

void JitArm64::SetBlockLinkingEnabled(bool enabled)
{
  jo.enableBlocklink = enabled;
}

void JitArm64::SetOptimizationEnabled(bool enabled)
{
  if (enabled)
  {
    analyzer.SetOption(PPCAnalyst::PPCAnalyzer::OPTION_CONDITIONAL_CONTINUE);
    analyzer.SetOption(PPCAnalyst::PPCAnalyzer::OPTION_CARRY_MERGE);
    analyzer.SetOption(PPCAnalyst::PPCAnalyzer::OPTION_BRANCH_FOLLOW);
  }
  else
  {
    analyzer.ClearOption(PPCAnalyst::PPCAnalyzer::OPTION_CONDITIONAL_CONTINUE);
    analyzer.ClearOption(PPCAnalyst::PPCAnalyzer::OPTION_CARRY_MERGE);
    analyzer.ClearOption(PPCAnalyst::PPCAnalyzer::OPTION_BRANCH_FOLLOW);
  }
}

bool JitArm64::HandleFault(uintptr_t access_address, SContext* ctx)
{
  // Only a fastmem access in a block of this JIT, at a guest address or straddling the top into the
  // guard page after it, is backpatched here
  const uintptr_t base = m_mmu.GetBase();
  if (access_address < base ||
      access_address - base >= (uintptr_t(1) << 32) + PowerPC::MMU::MAX_ACCESS)
    return false;
  return HandleFastmemFault(ctx);
}

void JitArm64::ClearCache()
{
  AbortIfInBlock("ClearCache was called");
  CountCacheClear();
  m_fault_to_handler.clear();

  blocks.Clear();
  blocks.ClearRangesToFree();
  const Common::ScopedJITPageWriteAndNoExecute enable_jit_page_writes;
  m_far_code_0.ClearCodeSpace();
  m_near_code_0.ClearCodeSpace();
  // The routines at the start of region 1 stay: a host call from the dispatcher (a nested run) can
  // clear the cache, and the outer run goes on in them.
  PoisonAfterRoutines(m_near_code_1, m_routines_near_size);
  PoisonAfterRoutines(m_far_code_1, m_routines_far_size);
  RefreshConfig();

  ResetFreeMemoryRanges(m_routines_near_size, m_routines_far_size);
}

void JitArm64::PoisonAfterRoutines(Arm64Gen::ARM64CodeBlock& region, size_t routines_size)
{
  // AArch64: 0xD4200000 = BRK 0, as ARM64CodeBlock::PoisonMemory writes
  constexpr u32 brk_0 = 0xD4200000;
  for (u8* p = region.GetWritableCodePtr() + routines_size;
       p + sizeof(u32) <= region.GetWritableCodeEnd(); p += sizeof(u32))
  {
    std::memcpy(p, &brk_0, sizeof(u32));
  }
}

void JitArm64::GenerateAsmAndResetFreeMemoryRanges()
{
  SetCodePtr(m_near_code_1.GetWritableCodePtr(), m_near_code_1.GetWritableCodeEnd());
  m_far_code.SetCodePtr(m_far_code_1.GetWritableCodePtr(), m_far_code_1.GetWritableCodeEnd());

  const u8* routines_near_start = GetCodePtr();
  const u8* routines_far_start = m_far_code.GetCodePtr();

  GenerateAsm();
  ASSERT(!HasWriteFailed() && !m_far_code.HasWriteFailed());

  m_routines_near_size = GetCodePtr() - routines_near_start;
  m_routines_far_size = m_far_code.GetCodePtr() - routines_far_start;

  ResetFreeMemoryRanges(m_routines_near_size, m_routines_far_size);
}

void JitArm64::FreeRanges()
{
  // Check if any code blocks have been freed in the block cache and transfer this information to
  // the local rangesets to allow overwriting them with new code.
  for (const auto& [from, to] : blocks.GetRangesToFreeNear())
  {
    // This erase isn't just a matter of memory usage: because lookups first use lower_bound to get
    // the entries of the currently running block, a destroyed block could interfere if left here.
    m_fault_to_handler.erase(from);

    if (from < m_near_code_0.GetCodeEnd())
      m_free_ranges_near_0.insert(from, to);
    else
      m_free_ranges_near_1.insert(from, to);
  }
  for (const auto& [from, to] : blocks.GetRangesToFreeFar())
  {
    if (from < m_far_code_0.GetCodeEnd())
      m_free_ranges_far_0.insert(from, to);
    else
      m_free_ranges_far_1.insert(from, to);
  }
  blocks.ClearRangesToFree();
}

void JitArm64::ResetFreeMemoryRanges(size_t routines_near_size, size_t routines_far_size)
{
  // Set the near and far code regions as unused.
  m_free_ranges_far_0.clear();
  m_free_ranges_far_0.insert(m_far_code_0.GetWritableCodePtr() + routines_near_size,
                             m_far_code_0.GetWritableCodeEnd());
  m_free_ranges_near_0.clear();
  m_free_ranges_near_0.insert(m_near_code_0.GetWritableCodePtr(),
                              m_near_code_0.GetWritableCodeEnd());
  m_free_ranges_near_1.clear();
  m_free_ranges_near_1.insert(m_near_code_1.GetWritableCodePtr() + routines_near_size,
                              m_near_code_1.GetWritableCodeEnd());
  m_free_ranges_far_1.clear();
  m_free_ranges_far_1.insert(m_far_code_1.GetWritableCodePtr() + routines_far_size,
                             m_far_code_1.GetWritableCodeEnd());
}

void JitArm64::Shutdown()
{
  FreeCodeSpace();
  blocks.Shutdown();
}

void JitArm64::FallBackToInterpreter(UGeckoInstruction inst)
{
  m_fell_back = true;
  FlushCarry();
  gpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG, IgnoreDiscardedRegisters::Yes);
  fpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG, IgnoreDiscardedRegisters::Yes);

  {
    // What Interpreter::SingleStep sets before an instruction: pc is where an exception, or a host
    // fault of the access it makes, is reported.
    auto WA = gpr.GetScopedReg();
    MOVI2R(WA, js.compilerPC);
    STR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF(pc));
    ADD(WA, WA, 4);
    STR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF(npc));
  }

  Interpreter::Instruction instr = Interpreter::GetInterpreterOp(inst);
  ABI_CallFunction(instr, &m_context.GetInterpreter(), inst.hex);

  // If the instruction wrote to any registers which were marked as discarded,
  // we must mark them as no longer discarded
  gpr.ResetRegisters(js.op->regsOut);
  fpr.ResetRegisters(js.op->GetFregsOut());
  gpr.ResetCRRegisters(js.op->crOut);

  // We must also update constant propagation
  m_constant_propagation.ClearGPRs(js.op->regsOut);

  if (js.op->opinfo->flags & FL_SET_MSR)
    EmitUpdateMembase();

  WriteExitIfExceptionPending();

  if (js.op->canEndBlock)
  {
    if (js.isLastInstruction)
    {
      auto WA = gpr.GetScopedReg();
      LDR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF(npc));
      WriteExit(WA);
    }
    else
    {
      // only exit if ppcstate.npc was changed
      auto WA = gpr.GetScopedReg();
      LDR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF(npc));
      {
        auto WB = gpr.GetScopedReg();
        MOVI2R(WB, js.compilerPC + 4);
        CMP(WB, WA);
      }
      FixupBranch c = B(CC_EQ);
      WriteExit(WA);
      SetJumpTarget(c);
    }
  }
}

// Interpreter::icbi only tells the host, so the blocks of the line are dropped here, from the
// registers in memory, before it runs.
void JitArm64::icbi(UGeckoInstruction inst)
{
  FlushCarry();
  gpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG, IgnoreDiscardedRegisters::Yes);
  {
    auto WA = gpr.GetScopedReg();
    LDR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF_GPR(inst.RB));
    if (inst.RA != 0)
    {
      auto WB = gpr.GetScopedReg();
      LDR(IndexType::Unsigned, WB, PPC_REG, PPCSTATE_OFF_GPR(inst.RA));
      ADD(WA, WA, WB);
    }
    ABI_CallFunction(&JitBase::InvalidateICacheLineFromJIT, static_cast<JitBase*>(this),
                     static_cast<ARM64Reg>(WA));
  }
  FallBackToInterpreter(inst);
}

// An acquire fence, as the interpreter's: lwz; cmp; bne; isync orders the loads after it behind the
// load the branch depends on, which a branch does not do on aarch64.
void JitArm64::isync(UGeckoInstruction inst)
{
  DMB(BarrierType::ISHLD);
  // A linked exit skips dispatcher_no_check, so isync drains pending invalidations before
  // continuing (plan section 3).
  {
    auto WA = gpr.GetScopedReg();
    LDR(IndexType::Unsigned, EncodeRegTo64(WA), PPC_REG, PPCSTATE_OFF(pending_invalidations));
    LDRB(IndexType::Unsigned, WA, EncodeRegTo64(WA), 0);
    FixupBranch no_pending = CBZ(WA);
    FixupBranch to_far = B();

    SwitchToFarCode();
    SetJumpTarget(to_far);
    gpr.Flush(FlushMode::MaintainState, WA);
    fpr.Flush(FlushMode::MaintainState, ARM64Reg::INVALID_REG);
    MOVI2R(DISPATCHER_PC, js.compilerPC + 4);
    WriteExit(DISPATCHER_PC);
    SwitchToNearCode();

    SetJumpTarget(no_pending);
  }

  if (!analyzer.HasOption(PPCAnalyst::PPCAnalyzer::OPTION_CONDITIONAL_CONTINUE))
  {
    gpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG);
    fpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG);
    WriteExit(js.compilerPC + 4);
  }
}

void JitArm64::DoNothing(UGeckoInstruction inst)
{
  // Yup, just don't do anything.
}

void JitArm64::Break(UGeckoInstruction inst)
{
  WARN_LOG_FMT(DYNA_REC, "Breaking! {:08x} - Fix me ;)", inst.hex);
  std::exit(0);
}

void JitArm64::Cleanup()
{
}

void JitArm64::DoDownCount()
{
  LDR(IndexType::Unsigned, ARM64Reg::W0, PPC_REG, PPCSTATE_OFF(downcount));
  SUBSI2R(ARM64Reg::W0, ARM64Reg::W0, js.downcountAmount, ARM64Reg::W1);
  STR(IndexType::Unsigned, ARM64Reg::W0, PPC_REG, PPCSTATE_OFF(downcount));
}

void JitArm64::ResetStack()
{
  if (!m_enable_blr_optimization)
    return;

  LDR(IndexType::Unsigned, ARM64Reg::X0, PPC_REG, PPCSTATE_OFF(stored_stack_pointer));
  ADD(ARM64Reg::SP, ARM64Reg::X0, 0);
}

void JitArm64::EmitUpdateMembase()
{
  LDR(IndexType::Unsigned, MEM_REG, PPC_REG, PPCSTATE_OFF(mem_ptr));
}

void JitArm64::WriteExit(u32 destination, bool LK, u32 exit_address_after_return,
                         ARM64Reg exit_address_after_return_reg)
{
  Cleanup();
  DoDownCount();

  LK &= m_enable_blr_optimization;

  const u8* host_address_after_return = nullptr;
  if (LK)
  {
    // Push {ARM_PC (64-bit); PPC_PC (32-bit); feature_flags (32-bit)} on the stack
    ARM64Reg reg_to_push = ARM64Reg::X1;
    const u64 feature_flags = m_ppc_state.feature_flags;
    if (exit_address_after_return_reg == ARM64Reg::INVALID_REG)
    {
      MOVI2R(ARM64Reg::X1, feature_flags << 32 | exit_address_after_return);
    }
    else if (feature_flags == 0)
    {
      reg_to_push = EncodeRegTo64(exit_address_after_return_reg);
    }
    else
    {
      ORRI2R(ARM64Reg::X1, EncodeRegTo64(exit_address_after_return_reg), feature_flags << 32,
             ARM64Reg::X1);
    }
    constexpr s32 adr_offset = JitArm64BlockCache::BLOCK_LINK_SIZE + sizeof(u32) * 2;
    host_address_after_return = GetCodePtr() + adr_offset;
    ADR(ARM64Reg::X0, adr_offset);
    STP(IndexType::Pre, ARM64Reg::X0, reg_to_push, ARM64Reg::SP, -16);
  }

  constexpr size_t primary_farcode_size = 3 * sizeof(u32);
  const bool switch_to_far_code = !IsInFarCode();
  const u8* primary_farcode_addr;
  if (switch_to_far_code)
  {
    SwitchToFarCode();
    primary_farcode_addr = GetCodePtr();
    SwitchToNearCode();
  }
  else
  {
    primary_farcode_addr = GetCodePtr() + JitArm64BlockCache::BLOCK_LINK_SIZE +
                           (LK ? JitArm64BlockCache::BLOCK_LINK_SIZE : 0);
  }
  const u8* return_farcode_addr = primary_farcode_addr + primary_farcode_size;

  JitBlock* b = js.curBlock;
  JitBlock::LinkData linkData;
  linkData.exitAddress = destination;
  linkData.exitPtrs = GetWritableCodePtr();
  linkData.linkStatus = false;
  linkData.call = LK;
  linkData.exitFarcode = primary_farcode_addr;
  b->linkData.push_back(linkData);

  blocks.WriteLinkBlock(*this, linkData);

  if (LK)
  {
    DEBUG_ASSERT(GetCodePtr() == host_address_after_return || HasWriteFailed());

    // Write the regular exit node after the return.
    linkData.exitAddress = exit_address_after_return;
    linkData.exitPtrs = GetWritableCodePtr();
    linkData.linkStatus = false;
    linkData.call = false;
    linkData.exitFarcode = return_farcode_addr;
    b->linkData.push_back(linkData);

    blocks.WriteLinkBlock(*this, linkData);
  }

  if (switch_to_far_code)
    SwitchToFarCode();
  DEBUG_ASSERT(GetCodePtr() == primary_farcode_addr || HasWriteFailed());
  MOVI2R(DISPATCHER_PC, destination);
  if (LK)
    BL(GetAsmRoutines()->do_timing);
  else
    B(GetAsmRoutines()->do_timing);

  if (LK)
  {
    if (GetCodePtr() == return_farcode_addr - sizeof(u32))
      BRK(101);
    DEBUG_ASSERT(GetCodePtr() == return_farcode_addr || HasWriteFailed());
    MOVI2R(DISPATCHER_PC, exit_address_after_return);
    B(GetAsmRoutines()->do_timing);
  }

  if (switch_to_far_code)
    SwitchToNearCode();
}

void JitArm64::WriteExit(Arm64Gen::ARM64Reg dest, bool LK, u32 exit_address_after_return,
                         ARM64Reg exit_address_after_return_reg)
{
  if (dest != DISPATCHER_PC)
    MOV(DISPATCHER_PC, dest);

  Cleanup();
  DoDownCount();

  LK &= m_enable_blr_optimization;

  if (!LK)
  {
    B(dispatcher);
  }
  else
  {
    // Push {ARM_PC (64-bit); PPC_PC (32-bit); feature_flags (32-bit)} on the stack
    ARM64Reg reg_to_push = ARM64Reg::X1;
    const u64 feature_flags = m_ppc_state.feature_flags;
    if (exit_address_after_return_reg == ARM64Reg::INVALID_REG)
    {
      MOVI2R(ARM64Reg::X1, feature_flags << 32 | exit_address_after_return);
    }
    else if (feature_flags == 0)
    {
      reg_to_push = EncodeRegTo64(exit_address_after_return_reg);
    }
    else
    {
      ORRI2R(ARM64Reg::X1, EncodeRegTo64(exit_address_after_return_reg), feature_flags << 32,
             ARM64Reg::X1);
    }
    constexpr s32 adr_offset = sizeof(u32) * 3;
    const u8* host_address_after_return = GetCodePtr() + adr_offset;
    ADR(ARM64Reg::X0, adr_offset);
    STP(IndexType::Pre, ARM64Reg::X0, reg_to_push, ARM64Reg::SP, -16);

    BL(dispatcher);
    DEBUG_ASSERT(GetCodePtr() == host_address_after_return || HasWriteFailed());

    // Write the regular exit node after the return.
    JitBlock* b = js.curBlock;
    JitBlock::LinkData linkData;
    linkData.exitAddress = exit_address_after_return;
    linkData.exitPtrs = GetWritableCodePtr();
    linkData.linkStatus = false;
    linkData.call = false;
    const bool switch_to_far_code = !IsInFarCode();
    if (switch_to_far_code)
    {
      SwitchToFarCode();
      linkData.exitFarcode = GetCodePtr();
      SwitchToNearCode();
    }
    else
    {
      linkData.exitFarcode = GetCodePtr() + JitArm64BlockCache::BLOCK_LINK_SIZE;
    }
    b->linkData.push_back(linkData);

    blocks.WriteLinkBlock(*this, linkData);

    if (switch_to_far_code)
      SwitchToFarCode();
    MOVI2R(DISPATCHER_PC, exit_address_after_return);
    B(GetAsmRoutines()->do_timing);
    if (switch_to_far_code)
      SwitchToNearCode();
  }
}

void JitArm64::FakeLKExit(u32 exit_address_after_return, ARM64Reg exit_address_after_return_reg)
{
  if (!m_enable_blr_optimization)
    return;

  // We may need to fake the BLR stack on inlined CALL instructions.
  // Else we can't return to this location any more.
  if (exit_address_after_return_reg != ARM64Reg::W30)
  {
    // Do not lock W30 if it is the same as the exit address register, since
    // it's already locked. It'll only get clobbered at the BL (below) where
    // we do not need its value anymore.
    // NOTE: This means W30 won't contain the return address anymore after this
    // function has been called!
    gpr.Lock(ARM64Reg::W30);
  }

  const u8* host_address_after_return;
  {
    // Push {ARM_PC (64-bit); PPC_PC (32-bit); feature_flags (32-bit)} on the stack
    Arm64RegCache::ScopedARM64Reg after_reg;
    ARM64Reg reg_to_push;
    const u64 feature_flags = m_ppc_state.feature_flags;
    if (exit_address_after_return_reg == ARM64Reg::INVALID_REG)
    {
      after_reg = gpr.GetScopedReg();
      reg_to_push = EncodeRegTo64(after_reg);
      MOVI2R(reg_to_push, feature_flags << 32 | exit_address_after_return);
    }
    else if (feature_flags == 0)
    {
      reg_to_push = EncodeRegTo64(exit_address_after_return_reg);
    }
    else
    {
      after_reg = gpr.GetScopedReg();
      reg_to_push = EncodeRegTo64(after_reg);
      ORRI2R(reg_to_push, EncodeRegTo64(exit_address_after_return_reg), feature_flags << 32,
             reg_to_push);
    }

    auto code_reg = gpr.GetScopedReg();
    constexpr s32 adr_offset = sizeof(u32) * 3;
    host_address_after_return = GetCodePtr() + adr_offset;
    ADR(EncodeRegTo64(code_reg), adr_offset);
    STP(IndexType::Pre, EncodeRegTo64(code_reg), reg_to_push, ARM64Reg::SP, -16);
  }

  FixupBranch skip_exit = BL();
  DEBUG_ASSERT(GetCodePtr() == host_address_after_return || HasWriteFailed());
  if (exit_address_after_return_reg != ARM64Reg::W30)
  {
    gpr.Unlock(ARM64Reg::W30);
  }

  // Write the regular exit node after the return.
  JitBlock* b = js.curBlock;
  JitBlock::LinkData linkData;
  linkData.exitAddress = exit_address_after_return;
  linkData.exitPtrs = GetWritableCodePtr();
  linkData.linkStatus = false;
  linkData.call = false;
  const bool switch_to_far_code = !IsInFarCode();
  if (switch_to_far_code)
  {
    SwitchToFarCode();
    linkData.exitFarcode = GetCodePtr();
    SwitchToNearCode();
  }
  else
  {
    linkData.exitFarcode = GetCodePtr() + JitArm64BlockCache::BLOCK_LINK_SIZE;
  }
  b->linkData.push_back(linkData);

  blocks.WriteLinkBlock(*this, linkData);

  if (switch_to_far_code)
    SwitchToFarCode();
  MOVI2R(DISPATCHER_PC, exit_address_after_return);
  B(GetAsmRoutines()->do_timing);
  if (switch_to_far_code)
    SwitchToNearCode();

  SetJumpTarget(skip_exit);
}

// An exit to a pc that is only known at run time, with one slot of its own that remembers the last
// target: while the target stays the same the exit is a direct jump to its block, which the host's
// branch predictor sees as one branch per exit instead of one for all of them (dispatcher_no_check).
// Like a linked exit, a hit skips the poll for pending invalidations (plan section 3).
void JitArm64::WriteIndirectExit(Arm64Gen::ARM64Reg dest)
{
  if (dest != DISPATCHER_PC)
    MOV(DISPATCHER_PC, dest);

  Cleanup();
  DoDownCount();

  IndirectSlot* slot = blocks.AllocateIndirectSlot(*js.curBlock);
  const auto write_pointer = [this](const void* pointer) {
    Write32(static_cast<u32>(reinterpret_cast<uintptr_t>(pointer)));
    Write32(static_cast<u32>(reinterpret_cast<uintptr_t>(pointer) >> 32));
  };

  // The slot and the epoch are 64-bit pointers that are read from the words after the exit: one
  // load each instead of a MOVZ and two MOVKs. Each LDR (literal) below, written as a word because
  // the emitter's LDR(Rt, imm) rejects a small offset, is 11 instructions from its pointer.
  constexpr u32 LDR_LITERAL_X = 0x58000000 | 11 << 5;
  FixupBranch out_of_budget = B(CC_LE);
  slot->exit = GetWritableCodePtr();
  Write32(LDR_LITERAL_X | 1);
  LDP(IndexType::Signed, ARM64Reg::X2, ARM64Reg::X3, ARM64Reg::X1, 0);
  Write32(LDR_LITERAL_X | 4);
  LDR(IndexType::Unsigned, ARM64Reg::X4, ARM64Reg::X4, 0);
  ORR(ARM64Reg::X4, ARM64Reg::X4, EncodeRegTo64(DISPATCHER_PC));
  CMP(ARM64Reg::X2, ARM64Reg::X4);
  FixupBranch miss = B(CC_NEQ);
  // A hit ends the run of misses that the miss counts (IndirectSlot::changes)
  STR(IndexType::Unsigned, ARM64Reg::ZR, ARM64Reg::X1, offsetof(IndirectSlot, changes));
  BR(ARM64Reg::X3);

  SetJumpTarget(out_of_budget);
  B(dispatcher);
  SetJumpTarget(miss);
  B(GetAsmRoutines()->indirect_miss);
  write_pointer(slot);
  write_pointer(blocks.GetIndirectEpoch());
}

// Makes the exit that owns `slot` the dispatcher's, as it was without a cache: its first instruction
// becomes a branch over the compare to the exit's `B dispatcher`.
void JitArm64::SilenceIndirectExit(JitArm64& jit, IndirectSlot* slot)
{
  if (!slot->exit)
    return;
  const Common::ScopedJITPageWriteAndNoExecute enable_jit_page_writes;
  ARM64XEmitter emit(slot->exit, slot->exit + sizeof(u32));
  emit.B(slot->exit + 9 * sizeof(u32));
  emit.FlushIcache();
  jit.blocks.CountMegamorphicExit();
}

void JitArm64::WriteBLRExit(Arm64Gen::ARM64Reg dest)
{
  if (!m_enable_blr_optimization)
  {
    WriteIndirectExit(dest);
    return;
  }

  if (dest != DISPATCHER_PC)
    MOV(DISPATCHER_PC, dest);

  Cleanup();

  // Check if {PPC_PC, feature_flags} matches the current state, then RET to ARM_PC.
  LDP(IndexType::Post, ARM64Reg::X2, ARM64Reg::X1, ARM64Reg::SP, 16);
  const u64 feature_flags = m_ppc_state.feature_flags;
  if (feature_flags == 0)
  {
    CMP(ARM64Reg::X1, EncodeRegTo64(DISPATCHER_PC));
  }
  else
  {
    ORRI2R(ARM64Reg::X0, EncodeRegTo64(DISPATCHER_PC), feature_flags << 32, ARM64Reg::X0);
    CMP(ARM64Reg::X1, ARM64Reg::X0);
  }
  FixupBranch no_match = B(CC_NEQ);

  DoDownCount();  // overwrites X0 + X1

  RET(ARM64Reg::X2);

  SetJumpTarget(no_match);

  ResetStack();

  DoDownCount();

  B(dispatcher);
}

// Leaves the block with pc at the instruction that raised an exception. The host is called from
// do_timing, since it may run guest code or clear the cache, which a block must not be running in.
void JitArm64::WriteExceptionExit(u32 destination)
{
  MOVI2R(DISPATCHER_PC, destination);
  DoDownCount();
  B(GetAsmRoutines()->do_timing);
}

// For the end of an instruction that ran in C++, after its registers are flushed
void JitArm64::WriteExitIfExceptionPending()
{
  auto WA = gpr.GetScopedReg();
  LDR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF(Exceptions));
  FixupBranch no_exception = CBZ(WA);

  const bool switch_to_far_code = !IsInFarCode();
  if (switch_to_far_code)
  {
    FixupBranch handle_exception = B();
    SwitchToFarCode();
    SetJumpTarget(handle_exception);
  }

  WriteExceptionExit(js.compilerPC);

  if (switch_to_far_code)
    SwitchToNearCode();

  SetJumpTarget(no_exception);
}

void JitArm64::WriteConditionalExceptionExit(int exception, u64 increment_sp_on_exit)
{
  auto WA = gpr.GetScopedReg();
  WriteConditionalExceptionExit(exception, WA, Arm64Gen::ARM64Reg::INVALID_REG,
                                increment_sp_on_exit);
}

void JitArm64::WriteConditionalExceptionExit(int exception, ARM64Reg temp_gpr, ARM64Reg temp_fpr,
                                             u64 increment_sp_on_exit)
{
  LDR(IndexType::Unsigned, temp_gpr, PPC_REG, PPCSTATE_OFF(Exceptions));
  FixupBranch no_exception = TBZ(temp_gpr, MathUtil::IntLog2(exception));

  const bool switch_to_far_code = !IsInFarCode();

  if (switch_to_far_code)
  {
    FixupBranch handle_exception = B();
    SwitchToFarCode();
    SetJumpTarget(handle_exception);
  }

  if (increment_sp_on_exit != 0)
    ADDI2R(ARM64Reg::SP, ARM64Reg::SP, increment_sp_on_exit, temp_gpr);

  gpr.Flush(FlushMode::MaintainState, temp_gpr);
  fpr.Flush(FlushMode::MaintainState, temp_fpr);

  WriteExceptionExit(js.compilerPC);

  if (switch_to_far_code)
    SwitchToNearCode();

  SetJumpTarget(no_exception);
}

void JitArm64::DumpCode(const u8* start, const u8* end)
{
  std::string output;
  for (const u8* code = start; code < end; code += sizeof(u32))
    output += fmt::format("{:08x}", Common::swap32(code));
  WARN_LOG_FMT(DYNA_REC, "Code dump from {} to {}:\n{}", fmt::ptr(start), fmt::ptr(end), output);
}

void JitArm64::sc(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITBranchOff);

  gpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG);
  fpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG);

  {
    // The host reads the LEV field of the word (PPC SystemCall).
    auto WA = gpr.GetScopedReg();
    LDR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF(Exceptions));
    ORR(WA, WA, LogicalImm(EXCEPTION_SYSCALL, GPRSize::B32));
    STR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF(Exceptions));
    MOVI2R(WA, inst.hex);
    STR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF(syscall_inst));
  }

  WriteExceptionExit(js.compilerPC);
}

void JitArm64::Run()
{
  Run(m_context.GetHost());
}

PowerPC::RunEnd JitArm64::Run(PowerPC::Host& host, int max_instructions)
{
  // The routine that a nested run enters writes the stack pointer that its exit goes back to, and
  // the outer run's exit needs its own again.
  u8* const stored_stack_pointer = m_ppc_state.stored_stack_pointer;
  const PowerPC::RunEnd end =
      m_context.GetInterpreter().RunFrameLoop(&host, max_instructions, RunLoop, this);
  m_ppc_state.stored_stack_pointer = stored_stack_pointer;
  return end;
}

void JitArm64::RunLoop(JitBase* core, PowerPC::RunFrame& frame, bool after_fault)
{
  JitArm64& jit = *static_cast<JitArm64*>(core);
  // The routine's first poll hands out the budget. A host fault ends the instruction that made
  // it: the cycle that the block did not get to charge is taken here.
  jit.m_ppc_state.downcount = after_fault ? jit.m_ppc_state.downcount - 1 : 0;
  CompiledCode exec_addr = (CompiledCode)jit.enter_code;
  exec_addr();
  frame.in_block = false;
}

// What do_timing calls, with the registers in memory: the host for a pending exception, then the
// budget and the stop flag. Returns true when the run is over. It is the dispatcher, not a block:
// the host may run guest code or clear the cache.
bool JitArm64::Poll(JitArm64& jit)
{
  PowerPC::PowerPCState& ppc_state = jit.m_ppc_state;
  Interpreter& interpreter = jit.m_context.GetInterpreter();
  PowerPC::RunFrame& frame = interpreter.GetFrame();
  frame.in_block = false;
  if (ppc_state.Exceptions != 0)
  {
    // The SYSCALL rule and the host call, which says where to go on (npc)
    interpreter.CheckExceptions();
    ppc_state.pc = ppc_state.npc;
  }
  // A block boundary: the host may take an interrupt it asked for (and moves pc)
  if (!frame.stop && interpreter.InterruptRequested())
    interpreter.TakeInterrupt();
  if (!frame.stop && ppc_state.downcount <= 0)
    jit.RefillDowncount(frame);
  jit.PublishDispatchPointers();
  frame.in_block = true;
  return frame.stop;
}

void JitArm64::SingleStep()
{
  // One block: a budget of 1 is spent by any block
  Run(m_context.GetHost(), 1);
}

void JitArm64::Jit(u32 em_address)
{
  // The dispatcher calls this, and a full cache is cleared in it
  PowerPC::RunFrame& frame = m_context.GetInterpreter().GetFrame();
  const bool in_block = std::exchange(frame.in_block, false);
  Jit(em_address, true);
  frame.in_block = in_block;
}

void JitArm64::Jit(u32 em_address, bool clear_cache_and_retry_on_failure)
{
  CleanUpAfterStackFault();

  if (bJITNoBlockCache)
    ClearCache();
  FreeRanges();

  const Common::ScopedJITPageWriteAndNoExecute enable_jit_page_writes;

  // Analyze the block, collect all instructions it is made of (including inlining,
  // if that is enabled), reorder instructions for optimal performance, and join joinable
  // instructions.
  const u32 nextPC = analyzer.Analyze(em_address, &code_block, &m_code_buffer, code_buffer_size);

  if (code_block.m_memory_exception)
  {
    // The first instruction cannot be read. The dispatcher hands the ISI to the host, at pc, and
    // charges a cycle so that a host that retries cannot outrun the budget.
    m_ppc_state.Exceptions |= EXCEPTION_ISI;
    m_ppc_state.downcount -= 1;
    return;
  }

  if (std::optional<size_t> code_region_index = SetEmitterStateToFreeCodeRegion())
  {
    u8* near_start = GetWritableCodePtr();
    u8* far_start = m_far_code.GetWritableCodePtr();

    JitBlock* b = blocks.AllocateBlock(em_address);
    if (DoJit(em_address, b, nextPC))
    {
      // Code generation succeeded.

      // Mark the memory regions that this code block uses as used in the local rangesets.
      u8* near_end = GetWritableCodePtr();
      if (near_start != near_end)
      {
        (code_region_index == 0 ? m_free_ranges_near_0 : m_free_ranges_near_1)
            .erase(near_start, near_end);
      }
      u8* far_end = m_far_code.GetWritableCodePtr();
      if (far_start != far_end)
      {
        (code_region_index == 0 ? m_free_ranges_far_0 : m_free_ranges_far_1)
            .erase(far_start, far_end);
      }

      // Store the used memory regions in the block so we know what to mark as unused when the
      // block gets invalidated.
      b->near_begin = near_start;
      b->near_end = near_end;
      b->far_begin = far_start;
      b->far_end = far_end;

      if (!m_fault_to_handler_temp.empty())
      {
        // The copy from temp is intentional, to minimize allocations due to exceeded vector
        // capacity.
        m_fault_to_handler.emplace(near_start, m_fault_to_handler_temp);
      }

      blocks.FinalizeBlock(*b, jo.enableBlocklink, code_block);
      CountTranslatedBlock(*b);
      TrimCodeBuffer();
      return;
    }
  }

  if (clear_cache_and_retry_on_failure)
  {
    // Code generation failed due to not enough free space in either the near or far code regions.
    // Clear the entire JIT cache and retry.
    WARN_LOG_FMT(DYNA_REC, "flushing code caches, please report if this happens a lot");
    ClearCache();
    Jit(em_address, false);
    return;
  }

  PanicAlertFmtT("JIT failed to find code space after a cache clear. This should never happen. "
                 "Please report this incident on the bug tracker. Dolphin will now exit.");
  exit(-1);
}

void JitArm64::EraseSingleBlock(const JitBlock& block)
{
  blocks.EraseSingleBlock(block);
  FreeRanges();
}

std::vector<JitBase::MemoryStats> JitArm64::GetMemoryStats() const
{
  return {{"near_0", m_free_ranges_near_0.get_stats()},
          {"near_1", m_free_ranges_near_1.get_stats()},
          {"far_0", m_free_ranges_far_0.get_stats()},
          {"far_1", m_free_ranges_far_1.get_stats()}};
}

std::optional<size_t> JitArm64::SetEmitterStateToFreeCodeRegion()
{
  // Find some large free memory blocks and set code emitters to point at them. If we can't find
  // free blocks, return std::nullopt instead, which will trigger a JIT cache clear.
  const auto free_near_0 = m_free_ranges_near_0.by_size_begin();
  const auto free_near_1 = m_free_ranges_near_1.by_size_begin();
  const auto free_far_0 = m_free_ranges_far_0.by_size_begin();
  const auto free_far_1 = m_free_ranges_far_1.by_size_begin();

  // A region that a block filled exactly has no free range left
  const auto size_of = [](const auto& ranges, const auto& it) -> size_t {
    return it == ranges.by_size_end() ? 0 : it.to() - it.from();
  };

  const size_t free_near_1_size = size_of(m_free_ranges_near_1, free_near_1);
  const size_t free_far_1_size = size_of(m_free_ranges_far_1, free_far_1);
  const size_t free_1_smallest_size = std::min(free_near_1_size, free_far_1_size);

  if (free_1_smallest_size >= 1024 * 1024)
  {
    // Don't use region 0 unless region 1 is getting full. This improves cache friendliness.
    SetCodePtr(free_near_1.from(), free_near_1.to());
    m_far_code.SetCodePtr(free_far_1.from(), free_far_1.to());
    return std::make_optional(1);
  }

  const size_t free_near_0_size = size_of(m_free_ranges_near_0, free_near_0);
  const size_t free_far_0_size = size_of(m_free_ranges_far_0, free_far_0);
  const size_t free_0_smallest_size = std::min(free_near_0_size, free_far_0_size);

  if (free_0_smallest_size == 0 && free_1_smallest_size == 0)
  {
    if (free_near_0_size == 0 && free_near_1_size == 0)
      WARN_LOG_FMT(DYNA_REC, "Failed to find free memory region in near code regions.");
    else if (free_far_0_size == 0 && free_far_1_size == 0)
      WARN_LOG_FMT(DYNA_REC, "Failed to find free memory region in far code regions.");
    return std::nullopt;
  }

  if (free_0_smallest_size > free_1_smallest_size)
  {
    SetCodePtr(free_near_0.from(), free_near_0.to());
    m_far_code.SetCodePtr(free_far_0.from(), free_far_0.to());
    return std::make_optional(0);
  }
  else
  {
    SetCodePtr(free_near_1.from(), free_near_1.to());
    m_far_code.SetCodePtr(free_far_1.from(), free_far_1.to());
    return std::make_optional(1);
  }
}

void JitArm64::EmitVerifyBlock(JitBlock* b)
{
  constexpr size_t inline_verify_max_words = 16;
  if (!jo.fastmem || b->verified_words.size() > inline_verify_max_words)
  {
    ABI_CallFunction(&JitBase::VerifyBlock, this, b);
    // The return value is a bool: only the low bit is defined
    FixupBranch unchanged = TBNZ(ARM64Reg::W0, 0);
    MOVI2R(DISPATCHER_PC, js.blockStart);
    B(do_timing);
    SetJumpTarget(unchanged);
    return;
  }

  u8* verify_start = GetWritableCodePtr();
  std::vector<FixupBranch> mismatches;
  mismatches.reserve(b->verified_words.size());
  u32 base_addr = 0;
  bool have_base = false;
  const auto& words = b->verified_words;
  for (size_t i = 0; i < words.size();)
  {
    // Two contiguous words are one 64-bit load: the first is the low half of the little-endian
    // load and of the immediate. A pair across a page boundary faults like either word would.
    // The last word of the address space has no neighbour: its +4 wraps to 0.
    const bool pair = i + 1 < words.size() && words[i].address != 0xfffffffc &&
                      words[i + 1].address == words[i].address + 4;
    const u32 address = words[i].address;
    const u32 offset = address - base_addr;
    const bool scaled = (offset & (pair ? 7 : 3)) == 0 && offset <= (pair ? 32760u : 16380u);
    const bool unscaled = pair && address >= base_addr && offset <= 255;
    if (!have_base || address < base_addr || (!scaled && !unscaled))
    {
      base_addr = address;
      MOVI2R(ARM64Reg::W8, base_addr);
      ADD(ARM64Reg::X8, MEM_REG, ARM64Reg::X8);
      have_base = true;
    }
    const s32 disp = static_cast<s32>(address - base_addr);
    if (pair)
    {
      if (scaled)
        LDR(IndexType::Unsigned, ARM64Reg::X9, ARM64Reg::X8, disp);
      else
        LDUR(ARM64Reg::X9, ARM64Reg::X8, disp);
      MOVI2R(ARM64Reg::X10, u64(Common::swap32(words[i].hex)) |
                                u64(Common::swap32(words[i + 1].hex)) << 32);
      CMP(ARM64Reg::X9, ARM64Reg::X10);
      i += 2;
    }
    else
    {
      LDR(IndexType::Unsigned, ARM64Reg::W9, ARM64Reg::X8, disp);
      MOVI2R(ARM64Reg::W10, Common::swap32(words[i].hex));
      CMP(ARM64Reg::W9, ARM64Reg::W10);
      i += 1;
    }
    mismatches.push_back(B(CC_NEQ));
  }
  u8* verify_end = GetWritableCodePtr();
  FixupBranch verified = B();
  for (const FixupBranch& mismatch : mismatches)
    SetJumpTarget(mismatch);
  u8* stub_jump = GetWritableCodePtr();
  BRK(0);
  SetJumpTarget(verified);
  u8* after_verify = GetWritableCodePtr();

  SwitchToFarCode();
  const u8* verify_fail_stub = GetCodePtr();
  ABI_CallFunction(&JitBase::VerifyBlock, this, b);
  FixupBranch unchanged = TBNZ(ARM64Reg::W0, 0);
  MOVI2R(DISPATCHER_PC, js.blockStart);
  B(do_timing);
  SetJumpTarget(unchanged);
  B(after_verify);
  SwitchToNearCode();

  if (!HasWriteFailed() && !m_far_code.HasWriteFailed())
  {
    ARM64XEmitter patcher(stub_jump, stub_jump + sizeof(u32));
    patcher.B(verify_fail_stub);
    m_fault_to_handler_temp.push_back({verify_start, verify_end, verify_fail_stub, true});
  }
}

bool JitArm64::DoJit(u32 em_address, JitBlock* b, u32 nextPC)
{
  js.isLastInstruction = false;
  js.firstFPInstructionFound = false;
  js.blockStart = em_address;
  js.downcountAmount = 0;
  js.skipInstructions = 0;
  js.curBlock = b;
  js.carryFlag = CarryFlag::InPPCState;
  m_fault_to_handler_temp.clear();

  b->normalEntry = GetWritableCodePtr();

  // Linked blocks jump to normalEntry, so the check runs on every entry. If the code changed,
  // VerifyBlock erased this block and the dispatcher translates pc again from the words as they
  // are now.
  if (RecordVerifiedWords(*b))
    EmitVerifyBlock(b);

  gpr.Start(js.gpa);
  fpr.Start(js.fpa);

  m_constant_propagation.Clear();

  // Translate instructions
  for (u32 i = 0; i < code_block.m_num_instructions; i++)
  {
    PPCAnalyst::CodeOp& op = m_code_buffer[i];

    js.compilerPC = op.address;
    js.op = &op;
    js.fpr_is_store_safe = op.fprIsStoreSafeBeforeInst;
    js.instructionsLeft = (code_block.m_num_instructions - 1) - i;
    const GekkoOPInfo* opinfo = op.opinfo;
    // An illegal instruction costs 0 in PPCTables; every op costs at least the cycle that a
    // retrying host would otherwise get for free
    js.downcountAmount += std::max(1u, opinfo->num_cycles);
    js.isLastInstruction = i == (code_block.m_num_instructions - 1);

    // Skip calling UpdateLastUsed for lmw/stmw - it usually hurts more than it helps
    if (op.inst.OPCD != 46 && op.inst.OPCD != 47)
      gpr.UpdateLastUsed(op.regsIn | op.regsOut);

    BitSet32 fpr_used = op.fregsIn;
    if (op.fregOut >= 0)
      fpr_used[op.fregOut] = true;
    fpr.UpdateLastUsed(fpr_used);

    if (op.skip)
    {
    }
    else
    {
      if (bJITRegisterCacheOff)
      {
        FlushCarry();
        gpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG);
        fpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG);
        m_constant_propagation.Clear();

        CompileInstruction(op);
      }
      else
      {
        const JitCommon::ConstantPropagationResult constant_propagation_result =
            m_constant_propagation.EvaluateInstruction(op.inst, opinfo->flags);

        if (!constant_propagation_result.instruction_fully_executed)
          CompileInstruction(op);

        m_constant_propagation.Apply(constant_propagation_result);

        if (constant_propagation_result.gpr >= 0)
        {
          // Mark the GPR as dirty in the register cache
          gpr.SetImmediate(constant_propagation_result.gpr, constant_propagation_result.gpr_value);
        }

        if (constant_propagation_result.instruction_fully_executed)
        {
          if (constant_propagation_result.carry)
            ComputeCarry(*constant_propagation_result.carry);

          if (constant_propagation_result.overflow)
            GenerateConstantOverflow(*constant_propagation_result.overflow);

          if (constant_propagation_result.compute_rc)
            ComputeRC0(constant_propagation_result.gpr_value);
        }
      }

      js.fpr_is_store_safe = op.fprIsStoreSafeAfterInst;

      if (!CanMergeNextInstructions(1) || js.op[1].opinfo->type != ::OpType::Integer)
        FlushCarry();

      // If we have a register that will never be used again, discard or flush it.
      if (!bJITRegisterCacheOff)
      {
        gpr.DiscardRegisters(op.gprDiscardable);
        // FP conversions/arithmetic leave fD untouched on SNaN/enabled-exception when VE=1.
        gpr.DiscardCRRegisters(op.crDiscardable);
      }
      gpr.FlushRegisters(~(op.gprWillBeRead | op.gprWillBeWritten) & (op.regsIn | op.regsOut),
                         FlushMode::Full);
      fpr.FlushRegisters(~(op.fprWillBeRead | op.fprWillBeWritten) &
                             (op.fregsIn | op.GetFregsOut()),
                         FlushMode::Full);
      gpr.FlushCRRegisters(~(op.crWillBeRead | op.crWillBeWritten) & (op.crIn | op.crOut),
                           FlushMode::Full);
      gpr.FlushRegisters(~op.gprWillBeWritten & op.regsOut, FlushMode::Undirty);
      fpr.FlushRegisters(~op.fprWillBeWritten & op.GetFregsOut(), FlushMode::Undirty);
      gpr.FlushCRRegisters(~op.crWillBeWritten & op.crOut, FlushMode::Undirty);
    }

    i += js.skipInstructions;
    js.skipInstructions = 0;
  }

  if (code_block.m_broken)
  {
    gpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG);
    fpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG);
    WriteExit(nextPC);
  }

  if (HasWriteFailed() || m_far_code.HasWriteFailed())
  {
    if (HasWriteFailed())
      WARN_LOG_FMT(DYNA_REC, "JIT ran out of space in near code region during code generation.");
    if (m_far_code.HasWriteFailed())
      WARN_LOG_FMT(DYNA_REC, "JIT ran out of space in far code region during code generation.");

    return false;
  }

  FlushIcache();
  m_far_code.FlushIcache();

  return true;
}
