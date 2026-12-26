// Copyright 2008 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/Jit64/Jit.h"

#include <algorithm>
#include <map>
#include <string>
#include <utility>

#include <fmt/format.h>

// for the PROFILER stuff
#ifdef _WIN32
#include <windows.h>
#endif

#include "Common/CommonTypes.h"
#include "Common/Logging/Log.h"
#include "Common/Swap.h"
#include "Common/x64ABI.h"
#include "Core/MachineContext.h"
#include "Core/PowerPC/CPUContext.h"
#include "Core/PowerPC/Gekko.h"
#include "Core/PowerPC/Interpreter/Interpreter.h"
#include "Core/PowerPC/Jit64/JitAsm.h"
#include "Core/PowerPC/Jit64/RegCache/JitRegCache.h"
#include "Core/PowerPC/Jit64Common/FarCodeCache.h"
#include "Core/PowerPC/Jit64Common/Jit64Constants.h"
#include "Core/PowerPC/Jit64Common/Jit64PowerPCState.h"
#include "Core/PowerPC/Jit64Common/TrampolineCache.h"
#include "Core/PowerPC/JitCommon/ConstantPropagation.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PPCAnalyst.h"
#include "Core/PowerPC/PowerPC.h"
#include "Core/PowerPC/VectorOpcodes.h"

using namespace Gen;
using namespace PowerPC;

// Every guest thread has a context, so the regions are smaller than upstream's 128 MiB of near
// code, 64 MiB of far code and 8 MiB of trampolines. The context's code size is the near code's;
// the far code is half of it.
constexpr size_t TRAMPOLINE_SIZE = 1024 * 1024 * 4;

// Dolphin's PowerPC->x86_64 JIT dynamic recompiler
// Written mostly by ector (hrydgard)
// Features:
// * Basic block linking
// * Fast dispatcher

// Unfeatures:
// * Does not recompile all instructions - sometimes falls back to inserting a CALL to the
// corresponding Interpreter function.

// Open questions
// * Should there be any statically allocated registers? r3, r4, r5, r8, r0 come to mind.. maybe sp
// * Does it make sense to finish off the remaining non-jitted instructions? Seems we are hitting
// diminishing returns.

// Other considerations
//
// We support block linking. Reserve space at the exits of every block for a full 5-byte jmp. Save
// 16-bit offsets
// from the starts of each block, marking the exits so that they can be nicely patched at any time.
//
// Blocks do NOT use call/ret, they only jmp to each other and to the dispatcher when necessary.
//
// All blocks that can be precompiled will be precompiled. Code will be memory protected - any write
// will mark
// the region as non-compilable, and all links to the page will be torn out and replaced with
// dispatcher jmps.
//
// Alternatively, icbi instruction SHOULD mark where we can't compile
//
// Seldom-happening events is handled by adding a decrement of a counter to all blr instructions
// (which are
// expensive anyway since we need to return to dispatcher, except when they can be predicted).

// Idea - Accurate exception handling
// Compute register state at a certain instruction by running the JIT in "dry mode", and stopping at
// the right place.
// Not likely to be done :P

// Optimization Ideas -
/*
  * Assume all floating point loads and double precision loads+stores are to/from main ram
  * AMD only - use movaps instead of movapd when loading ps from memory?
  * ABI optimizations - drop F0-F13 on blr, for example. Watch out for context switching.
    CR2-CR4 are non-volatile, rest of CR is volatile -> dropped on blr.
  R5-R12 are volatile -> dropped on blr.
  * classic inlining across calls.
  * Track which registers a block clobbers without using, then take advantage of this knowledge
    when compiling a block that links to that block.
  * Track more dependencies between instructions, e.g. avoiding PPC_FP code, single/double
    conversion, movddup on non-paired singles, etc where possible.
  * Support loads/stores directly from xmm registers in jit_util and the backpatcher; this might
    help AMD a lot since gpr/xmm transfers are slower there.
  * Smarter register allocation in general; maybe learn to drop values once we know they won't be
    used again before being overwritten?
  * More flexible reordering; there's limits to how far we can go because of exception handling
    and such, but it's currently limited to integer ops only. This can definitely be made better.
*/

Jit64::Jit64(PowerPC::CPUContext& context, size_t code_size)
    : JitBase(context), EmuCodeBlock(*this), m_code_size(code_size)
{
}

Jit64::~Jit64() = default;

bool Jit64::HandleFault(uintptr_t access_address, SContext* ctx)
{
  // The guest's accesses are within its 4 GiB, or straddle its top into the guard page after it; a
  // fault anywhere else is the host's
  const uintptr_t memory_base = m_mmu.GetBase();
  if (access_address < memory_base ||
      access_address - memory_base >= (uintptr_t(1) << 32) + PowerPC::MMU::MAX_ACCESS)
    return false;

  if (HandleFastmemFault(ctx))
    return true;
  return BackPatch(ctx);
}

bool Jit64::HandleFastmemFault(SContext* ctx)
{
  const u8* pc = reinterpret_cast<const u8*>(ctx->CTX_PC);
  auto it = m_verify_fault_to_stub.lower_bound(pc);
  if (it == m_verify_fault_to_stub.end())
    return false;
  if (pc < it->second.start || pc >= it->second.end)
    return false;
  ctx->CTX_PC = reinterpret_cast<std::uintptr_t>(it->second.stub);
  return true;
}

bool Jit64::BackPatch(SContext* ctx)
{
  u8* codePtr = reinterpret_cast<u8*>(ctx->CTX_PC);

  if (!IsInSpace(codePtr))
    return false;  // this will become a regular crash real soon after this

  // Find the block
  auto block_it = m_back_patch_info.lower_bound(codePtr);
  if (block_it == m_back_patch_info.end())
  {
    PanicAlertFmt("BackPatch: no block returned for address {}", fmt::ptr(codePtr));
    return false;
  }
  // Then find the entry
  auto entry_it = std::ranges::find_if(block_it->second, [codePtr](auto& entry) {
    return codePtr < entry.start + entry.len && codePtr >= entry.start;
  });
  if (entry_it == block_it->second.end())
  {
    PanicAlertFmt("BackPatch: entry for address {} not found in block", fmt::ptr(codePtr));
    return false;
  }

  TrampolineInfo& entry = *entry_it;

  // In the trampoline code, we jump back into the block at the beginning
  // of the next instruction. The next instruction comes immediately
  // after the backpatched operation, or BACKPATCH_SIZE bytes after the start
  // of the backpatched operation, whichever comes last. (The JIT inserts NOPs
  // into the original code if necessary to ensure there is enough space
  // to insert the backpatch jump.)

  js.generatingTrampoline = true;
  js.trampolineExceptionHandler = entry.exception_handler_at_loc;
  js.compilerPC = entry.pc;

  // Generate the trampoline.
  const u8* trampoline = trampolines.GenerateTrampoline(entry);
  js.generatingTrampoline = false;
  js.trampolineExceptionHandler = nullptr;

  // Patch the original memory operation.
  XEmitter emitter(entry.start, entry.start + entry.len);
  emitter.JMP(trampoline);
  // NOPs become dead code
  const u8* end = entry.start + entry.len;
  for (const u8* i = emitter.GetCodePtr(); i < end; ++i)
    emitter.INT3();

  // Rewind time to just before the start of the write block. If we swapped memory
  // before faulting (eg: the store+swap was not an atomic op like MOVBE), let's
  // swap it back so that the swap can happen again (this double swap isn't ideal but
  // only happens the first time we fault).
  if (entry.nonAtomicSwapStoreSrc != Gen::INVALID_REG)
  {
    u64* ptr = ContextRN(ctx, entry.nonAtomicSwapStoreSrc);
    switch (entry.accessSize << 3)
    {
    case 8:
      // No need to swap a byte
      break;
    case 16:
      *ptr = Common::swap16(static_cast<u16>(*ptr));
      break;
    case 32:
      *ptr = Common::swap32(static_cast<u32>(*ptr));
      break;
    case 64:
      *ptr = Common::swap64(static_cast<u64>(*ptr));
      break;
    default:
      DEBUG_ASSERT(false);
      break;
    }
  }

  // This is special code to undo the LEA in SafeLoadToReg if it clobbered the address
  // register in the case where reg_value shared the same location as opAddress.
  if (entry.offsetAddedToAddress)
  {
    u64* ptr = ContextRN(ctx, entry.op_arg.GetSimpleReg());
    *ptr = static_cast<u32>(*ptr - entry.offset);
  }

  // Delete the entry
  block_it->second.erase(entry_it);
  if (block_it->second.empty())
    m_back_patch_info.erase(block_it);

  ctx->CTX_PC = reinterpret_cast<u64>(trampoline);

  return true;
}

bool Jit64::Init()
{
  InitFastmemArena();

  RefreshConfig();

  EnableBlockLink();

  jo.accurateSinglePrecision = true;
  js.fastmemLoadStore = false;
  js.compilerPC = 0;

  const size_t routines_size = asm_routines.CODE_SIZE;
  const size_t constpool_size = m_const_pool.CONST_POOL_SIZE;
  const size_t far_size = m_code_size / 2;
  AllocCodeSpace(m_code_size + routines_size + TRAMPOLINE_SIZE + far_size + constpool_size);
  AddChildCodeSpace(&asm_routines, routines_size);
  AddChildCodeSpace(&trampolines, TRAMPOLINE_SIZE);
  AddChildCodeSpace(&m_far_code, far_size);
  m_const_pool.Init(AllocChildCodeSpace(constpool_size), constpool_size);
  ResetCodePtr();

  InitBLROptimization();

  m_stack_guard = nullptr;

  if (!blocks.Init())
    return false;

  asm_routines.Init();

  // important: do this *after* generating the global asm routines, because we can't use farcode in
  // them.
  // it'll crash because the farcode functions get cleared on JIT clears.
  m_far_code.Init();
  Clear();

  code_block.m_stats = &js.st;
  code_block.m_gpa = &js.gpa;
  code_block.m_fpa = &js.fpa;
  EnableOptimization();

  ResetFreeMemoryRanges();

  return true;
}

void Jit64::ClearCache()
{
  AbortIfInBlock("ClearCache was called");
  CountCacheClear();
  m_verify_fault_to_stub.clear();
  blocks.Clear();
  blocks.ClearRangesToFree();
  trampolines.ClearCodeSpace();
  m_far_code.ClearCodeSpace();
  m_const_pool.Clear();
  ClearCodeSpace();
  Clear();
  RefreshConfig();
  ResetFreeMemoryRanges();
}

void Jit64::FreeRanges()
{
  // Check if any code blocks have been freed in the block cache and transfer this information to
  // the local rangesets to allow overwriting them with new code.
  for (const auto& [from, to] : blocks.GetRangesToFreeNear())
  {
    // This erase isn't just a matter of memory usage: because lookups first use lower_bound to get
    // the entries of the currently running block, a destroyed block could interfere if left here.
    m_back_patch_info.erase(from);
    m_verify_fault_to_stub.erase(from);
    m_free_ranges_near.insert(from, to);
  }
  for (const auto& [from, to] : blocks.GetRangesToFreeFar())
    m_free_ranges_far.insert(from, to);
  blocks.ClearRangesToFree();
}

void Jit64::ResetFreeMemoryRanges()
{
  // Set the entire near and far code regions as unused.
  m_free_ranges_near.clear();
  m_free_ranges_near.insert(region, region + region_size);
  m_free_ranges_far.clear();
  m_free_ranges_far.insert(m_far_code.GetWritableCodePtr(), m_far_code.GetWritableCodeEnd());
}

void Jit64::Shutdown()
{
  FreeCodeSpace();

  blocks.Shutdown();
  m_far_code.Shutdown();
  m_const_pool.Shutdown();
}

void Jit64::FallBackToInterpreter(UGeckoInstruction inst)
{
  LeaveVectorFloatMode();
  m_fell_back = true;
  if (PowerPC::DecodeVectorOp(inst) != nullptr)
    CountVectorFallback();
  FlushCarry();
  gpr.Flush(BitSet32(0xFFFFFFFF), RegCache::FlushMode::Full,
            RegCache::IgnoreDiscardedRegisters::Yes);
  fpr.Flush(BitSet32(0xFFFFFFFF), RegCache::FlushMode::Full,
            RegCache::IgnoreDiscardedRegisters::Yes);

  // What Interpreter::SingleStep sets before an instruction: pc is where an exception, or a host
  // fault of the access it makes, is reported.
  MOV(32, PPCSTATE(pc), Imm32(js.compilerPC));
  MOV(32, PPCSTATE(npc), Imm32(js.compilerPC + 4));

  Interpreter::Instruction instr = Interpreter::GetInterpreterOp(inst);
  ABI_PushRegistersAndAdjustStack({}, 0);
  ABI_CallFunctionPC(instr, &m_context.GetInterpreter(), inst.hex);
  ABI_PopRegistersAndAdjustStack({}, 0);

  // If the instruction wrote to any registers which were marked as discarded,
  // we must mark them as no longer discarded
  gpr.Reset(js.op->regsOut);
  fpr.Reset(js.op->GetFregsOut());

  // We must also update constant propagation
  m_constant_propagation.ClearGPRs(js.op->regsOut);

  // The registers are all in memory, so the exception exit needs no flush
  CMP(32, PPCSTATE(Exceptions), Imm32(0));
  FixupBranch exception = J_CC(CC_NZ, Jump::Near);

  SwitchToFarCode();
  SetJumpTarget(exception);
  MOV(32, PPCSTATE(pc), Imm32(js.compilerPC));
  WriteExceptionExit();
  SwitchToNearCode();

  if (js.op->canEndBlock)
  {
    MOV(32, R(RSCRATCH), PPCSTATE(npc));
    if (js.isLastInstruction)
    {
      WriteExitDestInRSCRATCH();
    }
    else
    {
      CMP(32, R(RSCRATCH), Imm32(js.compilerPC + 4));
      FixupBranch c = J_CC(CC_Z);
      WriteExitDestInRSCRATCH();
      SetJumpTarget(c);
    }
  }
}

// Interpreter::icbi only tells the host, so the blocks of the line are dropped here, from the
// registers in memory, before it runs.
void Jit64::icbi(UGeckoInstruction inst)
{
  FlushCarry();
  gpr.Flush(BitSet32(0xFFFFFFFF), RegCache::FlushMode::Full,
            RegCache::IgnoreDiscardedRegisters::Yes);
  // rA|0 + rB, read from the state like the interpreter does
  MOV(32, R(RSCRATCH), PPCSTATE_GPR(inst.RB));
  if (inst.RA != 0)
    ADD(32, R(RSCRATCH), PPCSTATE_GPR(inst.RA));
  ABI_PushRegistersAndAdjustStack({}, 0);
  ABI_CallFunctionPR(&JitBase::InvalidateICacheLineFromJIT, static_cast<JitBase*>(this), RSCRATCH);
  ABI_PopRegistersAndAdjustStack({}, 0);
  FallBackToInterpreter(inst);
}

void Jit64::DoNothing(UGeckoInstruction _inst)
{
  // Yup, just don't do anything.
}

void Jit64::FakeBLCall(u32 after)
{
  if (!m_enable_blr_optimization)
    return;

  // We may need to fake the BLR stack on inlined CALL instructions.
  // Else we can't return to this location any more.
  MOV(64, R(RSCRATCH2), Imm64(u64(m_ppc_state.feature_flags) << 32 | after));
  PUSH(RSCRATCH2);
  FixupBranch skip_exit = CALL();
  POP(RSCRATCH2);
  JustWriteExit(after, false, 0);
  SetJumpTarget(skip_exit);
}

void Jit64::EmitUpdateMembase()
{
  MOV(64, R(RMEM), PPCSTATE(mem_ptr));
}

void Jit64::WriteExit(u32 destination, bool bl, u32 after)
{
  if (!m_enable_blr_optimization)
    bl = false;

  if (bl)
  {
    MOV(64, R(RSCRATCH2), Imm64(u64(m_ppc_state.feature_flags) << 32 | after));
    PUSH(RSCRATCH2);
  }

  SUB(32, PPCSTATE(downcount), Imm32(js.downcountAmount));

  JustWriteExit(destination, bl, after);
}

void Jit64::JustWriteExit(u32 destination, bool bl, u32 after)
{
  // If nobody has taken care of this yet (this can be removed when all branches are done)
  JitBlock* b = js.curBlock;
  JitBlock::LinkData linkData;
  linkData.exitAddress = destination;
  linkData.linkStatus = false;
  linkData.call = bl;

  MOV(32, PPCSTATE(pc), Imm32(destination));

  // Perform downcount flag check, followed by the requested exit
  if (bl)
  {
    FixupBranch do_timing = J_CC(CC_LE, Jump::Near);
    SwitchToFarCode();
    SetJumpTarget(do_timing);
    CALL(asm_routines.do_timing);
    FixupBranch after_fixup = J(Jump::Near);
    SwitchToNearCode();

    linkData.exitPtrs = GetWritableCodePtr();
    CALL(asm_routines.dispatcher_no_timing_check);

    SetJumpTarget(after_fixup);
    POP(RSCRATCH);
    JustWriteExit(after, false, 0);
  }
  else
  {
    J_CC(CC_LE, asm_routines.do_timing);

    linkData.exitPtrs = GetWritableCodePtr();
    // Padding required for correctness, as the JMP length might differ between dispatcher and
    // linked block: if this wrote a Short JMP but then JitBlockCache::WriteLinkBlock wrote a Near
    // JMP, the latter would overwrite other instructions.
    JMP(asm_routines.dispatcher_no_timing_check, true);
  }

  b->linkData.push_back(linkData);
}

void Jit64::WriteExitDestInRSCRATCH(bool bl, u32 after)
{
  if (!m_enable_blr_optimization)
    bl = false;
  MOV(32, PPCSTATE(pc), R(RSCRATCH));

  if (bl)
  {
    MOV(64, R(RSCRATCH2), Imm64(u64(m_ppc_state.feature_flags) << 32 | after));
    PUSH(RSCRATCH2);
  }

  SUB(32, PPCSTATE(downcount), Imm32(js.downcountAmount));
  if (bl)
  {
    CALL(asm_routines.dispatcher);
    POP(RSCRATCH);
    JustWriteExit(after, false, 0);
  }
  else
  {
    JMP(asm_routines.dispatcher);
  }
}

// An exit to the pc in RSCRATCH, with one slot of its own that remembers the last target: while the
// target stays the same the exit is a direct jump to its block, which the host's branch predictor
// sees as one branch per exit instead of one for all of them (dispatcher_no_check). Like a linked
// exit, a hit skips the poll for pending invalidations (plan section 3).
void Jit64::WriteIndirectExit(bool bl, u32 after)
{
  if (bl && m_enable_blr_optimization)
  {
    WriteExitDestInRSCRATCH(bl, after);
    return;
  }

  MOV(32, PPCSTATE(pc), R(RSCRATCH));
  SUB(32, PPCSTATE(downcount), Imm32(js.downcountAmount));
  J_CC(CC_LE, asm_routines.do_timing);

  IndirectSlot* slot = blocks.AllocateIndirectSlot(*js.curBlock);
  slot->exit = GetWritableCodePtr();
  MOV(64, R(RSCRATCH2), ImmPtr(blocks.GetIndirectEpoch()));
  MOV(64, R(RSCRATCH2), MatR(RSCRATCH2));
  OR(64, R(RSCRATCH2), R(RSCRATCH));
  MOV(64, R(RSCRATCH), ImmPtr(slot));
  CMP(64, R(RSCRATCH2), MatR(RSCRATCH));
  FixupBranch miss = J_CC(CC_NE, Jump::Near);
  // A hit ends the run of misses that the miss counts (IndirectSlot::changes)
  MOV(64, MDisp(RSCRATCH, static_cast<s32>(offsetof(IndirectSlot, changes))), Imm32(0));
  JMPptr(MDisp(RSCRATCH, static_cast<s32>(offsetof(IndirectSlot, entry))));
  SetJumpTarget(miss);
  JMP(asm_routines.indirect_miss, true);
}

// Makes the exit that owns `slot` the dispatcher's, as it was without a cache: its first instruction
// becomes a jump to the dispatcher, whose budget check reads the flags that the exit's SUB left.
void Jit64::SilenceIndirectExit(Jit64& jit, IndirectSlot* slot)
{
  if (!slot->exit)
    return;
  Gen::XEmitter emit(slot->exit, slot->exit + Gen::XEmitter::NEAR_JMP_LEN);
  emit.JMP(jit.asm_routines.dispatcher, true);
  jit.blocks.CountMegamorphicExit();
}

void Jit64::WriteBLRExit()
{
  if (!m_enable_blr_optimization)
  {
    WriteIndirectExit();
    return;
  }
  MOV(32, PPCSTATE(pc), R(RSCRATCH));
  if (m_ppc_state.feature_flags != 0)
  {
    MOV(32, R(RSCRATCH2), Imm32(m_ppc_state.feature_flags));
    SHL(64, R(RSCRATCH2), Imm8(32));
    OR(64, R(RSCRATCH), R(RSCRATCH2));
  }
  MOV(32, R(RSCRATCH2), Imm32(js.downcountAmount));
  CMP(64, R(RSCRATCH), MDisp(RSP, 8));
  J_CC(CC_NE, asm_routines.dispatcher_mispredicted_blr);
  SUB(32, PPCSTATE(downcount), R(RSCRATCH2));
  RET();
}

void Jit64::sc(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITBranchOff);

  gpr.Flush();
  fpr.Flush();
  MOV(32, PPCSTATE(pc), Imm32(js.compilerPC));
  OR(32, PPCSTATE(Exceptions), Imm32(EXCEPTION_SYSCALL));
  // The host reads the LEV field of the word (PPC SystemCall).
  MOV(32, PPCSTATE(syscall_inst), Imm32(inst.hex));
  WriteExceptionExit();
}

void Jit64::isync(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITBranchOff);
  FlushCarry();

  // A linked exit skips dispatcher_no_check, so isync drains pending invalidations before
  // continuing (plan section 3).
  MOV(64, R(RSCRATCH), PPCSTATE(pending_invalidations));
  CMP(8, MatR(RSCRATCH), Imm8(0));
  FixupBranch pending = J_CC(CC_NE, Jump::Near);

  SwitchToFarCode();
  SetJumpTarget(pending);
  {
    RCForkGuard gpr_guard = gpr.Fork();
    RCForkGuard fpr_guard = fpr.Fork();
    gpr.Flush();
    fpr.Flush();
    MOV(32, R(RSCRATCH), Imm32(js.compilerPC + 4));
    WriteExitDestInRSCRATCH();
  }
  SwitchToNearCode();

  if (!analyzer.HasOption(PPCAnalyst::PPCAnalyzer::OPTION_CONDITIONAL_CONTINUE))
  {
    gpr.Flush();
    fpr.Flush();
    WriteExit(js.compilerPC + 4);
  }
}

// Leaves the block with pc at the instruction that raised an exception. The host is called from
// the dispatcher's do_timing, since it may run guest code or clear the cache, which a block must
// not be running in.
void Jit64::WriteExceptionExit()
{
  SUB(32, PPCSTATE(downcount), Imm32(js.downcountAmount));
  JMP(asm_routines.do_timing);
}

void Jit64::Run()
{
  Run(m_context.GetHost());
}

PowerPC::RunEnd Jit64::Run(PowerPC::Host& host, int max_instructions)
{
  // The routine that a nested run enters writes the stack pointer that its exit goes back to, and
  // the outer run's exit needs its own again.
  u8* const stored_stack_pointer = m_ppc_state.stored_stack_pointer;
  const PowerPC::RunEnd end =
      m_context.GetInterpreter().RunFrameLoop(&host, max_instructions, RunLoop, this);
  m_ppc_state.stored_stack_pointer = stored_stack_pointer;
  return end;
}

void Jit64::RunLoop(JitBase* core, PowerPC::RunFrame& frame, bool after_fault)
{
  Jit64& jit = *static_cast<Jit64*>(core);
  // The routine's first poll hands out the budget. A host fault ends the instruction that made
  // it: the cycle that the block did not get to charge is taken here.
  jit.m_ppc_state.downcount = after_fault ? jit.m_ppc_state.downcount - 1 : 0;
  ((CompiledCode)jit.asm_routines.enter_code)();
  frame.in_block = false;
}

// What do_timing calls, with the registers in memory: the host for a pending exception, then the
// budget and the stop flag. Returns true when the run is over. It is the dispatcher, not a block:
// the host may run guest code or clear the cache.
bool Jit64::Poll(Jit64& jit)
{
  PowerPC::PowerPCState& ppc_state = jit.m_ppc_state;
  Interpreter& interpreter = jit.m_context.GetInterpreter();
  PowerPC::RunFrame& frame = interpreter.GetFrame();
  frame.in_block = false;
  // Every access that faults for good adds a trampoline and leaves its block here, so a guest of
  // blocks that are all translated could fill the trampolines without a translation to check them
  if (jit.trampolines.IsAlmostFull())
  {
    WARN_LOG_FMT(DYNA_REC, "flushing trampoline code cache, please report if this happens a lot");
    jit.ClearCache();
  }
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

void Jit64::SingleStep()
{
  // One block: a budget of 1 is spent by any block
  Run(m_context.GetHost(), 1);
}

void Jit64::Jit(u32 em_address)
{
  // The dispatcher calls this, and a full cache is cleared in it
  PowerPC::RunFrame& frame = m_context.GetInterpreter().GetFrame();
  const bool in_block = std::exchange(frame.in_block, false);
  Jit(em_address, true);
  frame.in_block = in_block;
}

void Jit64::Jit(u32 em_address, bool clear_cache_and_retry_on_failure)
{
  CleanUpAfterStackFault();

  if (trampolines.IsAlmostFull() || bJITNoBlockCache)
  {
    if (!bJITNoBlockCache)
    {
      WARN_LOG_FMT(DYNA_REC, "flushing trampoline code cache, please report if this happens a lot");
    }
    ClearCache();
  }
  FreeRanges();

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

  if (SetEmitterStateToFreeCodeRegion())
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
        m_free_ranges_near.erase(near_start, near_end);
      u8* far_end = m_far_code.GetWritableCodePtr();
      if (far_start != far_end)
        m_free_ranges_far.erase(far_start, far_end);

      // Store the used memory regions in the block so we know what to mark as unused when the
      // block gets invalidated.
      b->near_begin = near_start;
      b->near_end = near_end;
      b->far_begin = far_start;
      b->far_end = far_end;

      if (!m_back_patch_info_temp.empty())
      {
        // The copy from temp is intentional, to minimize allocations due to exceeded vector
        // capacity.
        m_back_patch_info.emplace(near_start, m_back_patch_info_temp);
      }
      if (m_verify_fault_temp)
        m_verify_fault_to_stub.emplace(near_start, *m_verify_fault_temp);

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
  std::exit(-1);
}

bool Jit64::SetEmitterStateToFreeCodeRegion()
{
  // Find the largest free memory blocks and set code emitters to point at them.
  // If we can't find a free block return false instead, which will trigger a JIT cache clear.
  const auto free_near = m_free_ranges_near.by_size_begin();
  if (free_near == m_free_ranges_near.by_size_end())
  {
    WARN_LOG_FMT(DYNA_REC, "Failed to find free memory region in near code region.");
    return false;
  }
  SetCodePtr(free_near.from(), free_near.to());

  const auto free_far = m_free_ranges_far.by_size_begin();
  if (free_far == m_free_ranges_far.by_size_end())
  {
    WARN_LOG_FMT(DYNA_REC, "Failed to find free memory region in far code region.");
    return false;
  }
  m_far_code.SetCodePtr(free_far.from(), free_far.to());

  return true;
}

void Jit64::EmitVerifyBlock(JitBlock* b)
{
  constexpr size_t inline_verify_max_words = 16;
  if (!jo.fastmem || b->verified_words.size() > inline_verify_max_words)
  {
    ABI_PushRegistersAndAdjustStack({}, 0);
    ABI_CallFunctionPP(&JitBase::VerifyBlock, this, b);
    ABI_PopRegistersAndAdjustStack({}, 0);
    TEST(8, R(ABI_RETURN), R(ABI_RETURN));
    J_CC(CC_Z, asm_routines.do_timing);
    return;
  }

  const u8* verify_start = GetCodePtr();
  std::vector<FixupBranch> mismatches;
  mismatches.reserve(b->verified_words.size());
  const auto& words = b->verified_words;
  u32 base_addr = 0;
  bool have_base = false;
  for (size_t i = 0; i < words.size();)
  {
    // Two contiguous words are one 64-bit compare: the first is the low half of the little-endian
    // load and of the immediate. A pair across a page boundary faults like either word would.
    // The last word of the address space has no neighbour: its +4 wraps to 0.
    const bool pair = i + 1 < words.size() && words[i].address != 0xfffffffc &&
                      words[i + 1].address == words[i].address + 4;
    const u32 address = words[i].address;
    const s64 disp = s64(address) - s64(base_addr);
    if (!have_base || disp < INT32_MIN || disp > INT32_MAX)
    {
      base_addr = address;
      MOV(32, R(RSCRATCH), Imm32(base_addr));
      have_base = true;
    }
    const OpArg word_in_memory = MComplex(RMEM, RSCRATCH, SCALE_1, s32(address - base_addr));
    if (pair)
    {
      MOV(64, R(RSCRATCH2), Imm64(u64(Common::swap32(words[i].hex)) |
                                  u64(Common::swap32(words[i + 1].hex)) << 32));
      CMP(64, R(RSCRATCH2), word_in_memory);
      i += 2;
    }
    else
    {
      CMP(32, word_in_memory, Imm32(Common::swap32(words[i].hex)));
      i += 1;
    }
    mismatches.push_back(J_CC(CC_NE, Jump::Near));
  }
  const u8* verify_end = GetCodePtr();
  const u8* after_verify = verify_end;

  SwitchToFarCode();
  const u8* verify_fail_stub = GetCodePtr();
  for (const FixupBranch& mismatch : mismatches)
    SetJumpTarget(mismatch);
  ABI_PushRegistersAndAdjustStack({}, 0);
  ABI_CallFunctionPP(&JitBase::VerifyBlock, this, b);
  ABI_PopRegistersAndAdjustStack({}, 0);
  TEST(8, R(ABI_RETURN), R(ABI_RETURN));
  J_CC(CC_Z, asm_routines.do_timing);
  JMP(after_verify, true);
  SwitchToNearCode();

  if (!HasWriteFailed() && !m_far_code.HasWriteFailed())
    m_verify_fault_temp = {verify_start, verify_end, verify_fail_stub};
}

bool Jit64::DoJit(u32 em_address, JitBlock* b, u32 nextPC)
{
  js.firstFPInstructionFound = false;
  js.isLastInstruction = false;
  js.blockStart = em_address;
  js.curBlock = b;
  m_back_patch_info_temp.clear();
  m_verify_fault_temp.reset();
  m_vector_float_mode = false;

  // TODO: Test if this or AlignCode16 make a difference from GetCodePtr
  b->normalEntry = AlignCode4();

  // Linked blocks jump to normalEntry, so the check runs on every entry. If the code changed,
  // VerifyBlock erased this block and pc is still its start: the dispatcher translates it again
  // from the words as they are now.
  if (RecordVerifiedWords(*b))
    EmitVerifyBlock(b);

#if defined(_DEBUG) || defined(DEBUGFAST) || defined(NAN_CHECK)
  // should help logged stack-traces become more accurate
  MOV(32, PPCSTATE(pc), Imm32(js.blockStart));
#endif

  // Start up the register allocators
  // They use the information in gpa/fpa to preload commonly used registers.
  gpr.Start();
  fpr.Start();

  m_constant_propagation.Clear();

  js.downcountAmount = 0;
  js.skipInstructions = 0;
  js.carryFlag = CarryFlag::InPPCState;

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
    js.fastmemLoadStore = false;
    js.fixupExceptionHandler = false;
    const size_t backpatch_start_idx = m_back_patch_info_temp.size();

    if (i == (code_block.m_num_instructions - 1))
    {
      js.isLastInstruction = true;
    }

    if (!op.skip)
    {
      if (bJITRegisterCacheOff)
      {
        gpr.Flush();
        fpr.Flush();
        m_constant_propagation.Clear();

        CompileInstruction(op);
      }
      else
      {
        const JitCommon::ConstantPropagationResult constant_propagation_result =
            m_constant_propagation.EvaluateInstruction(op.inst, opinfo->flags);

        if (!constant_propagation_result.instruction_fully_executed)
        {
          if (!bJITRegisterCacheOff)
          {
            // If we have an input register that is going to be used again, load it pre-emptively,
            // even if the instruction doesn't strictly need it in a register, to avoid redundant
            // loads later. Of course, don't do this if we're already out of registers.
            // As a bit of a heuristic, make sure we have at least one register left over for the
            // output, which needs to be bound in the actual instruction compilation.
            // TODO: make this smarter in the case that we're actually register-starved, i.e.
            // prioritize the more important registers.
            gpr.PreloadRegisters(op.regsIn & (op.gprWillBeRead | op.gprWillBeWritten) &
                                 ~op.gprDiscardable);
            fpr.PreloadRegisters(op.fregsIn & op.fprInXmm & ~op.fprDiscardable);
          }

          CompileInstruction(op);
        }

        m_constant_propagation.Apply(constant_propagation_result);

        if (constant_propagation_result.gpr >= 0)
        {
          // Mark the GPR as dirty in the register cache
          gpr.SetImmediate32(constant_propagation_result.gpr,
                             constant_propagation_result.gpr_value);
        }

        if (constant_propagation_result.instruction_fully_executed)
        {
          // A previous op may have left CA in host flags for this op; flush before emitting
          // anything that touches flags or skipping CompileInstruction.
          FlushCarry();

          if (constant_propagation_result.overflow)
            GenerateConstantOverflow(*constant_propagation_result.overflow);

          if (constant_propagation_result.carry)
            FinalizeCarry(*constant_propagation_result.carry);

          // FinalizeImmediateRC is called last, because it may trigger branch merging
          if (constant_propagation_result.compute_rc)
            FinalizeImmediateRC(constant_propagation_result.gpr_value);
        }
      }

      js.fpr_is_store_safe = op.fprIsStoreSafeAfterInst;

      if (jo.memcheck && (opinfo->flags & FL_LOADSTORE))
      {
        // If we have a fastmem loadstore, we can omit the exception check and let fastmem handle
        // it.
        FixupBranch memException;
        ASSERT_MSG(DYNA_REC, !(js.fastmemLoadStore && js.fixupExceptionHandler),
                   "Fastmem loadstores shouldn't have exception handler fixups (PC={:x})!",
                   op.address);
        if (!js.fastmemLoadStore && !js.fixupExceptionHandler)
        {
          TEST(32, PPCSTATE(Exceptions), Imm32(EXCEPTION_DSI));
          memException = J_CC(CC_NZ, Jump::Near);
        }

        SwitchToFarCode();
        if (!js.fastmemLoadStore)
        {
          SetJumpTarget(js.fixupExceptionHandler ? js.exceptionHandler : memException);
        }
        else
        {
          for (size_t j = backpatch_start_idx; j < m_back_patch_info_temp.size(); j++)
            m_back_patch_info_temp[j].exception_handler_at_loc = GetWritableCodePtr();
        }

        RCForkGuard gpr_guard = gpr.Fork();
        RCForkGuard fpr_guard = fpr.Fork();

        BitSet32 gpr_revertable = gpr.RegistersRevertable();
        BitSet32 fpr_revertable = fpr.RegistersRevertable();
        gpr.Flush(~gpr_revertable);
        fpr.Flush(~fpr_revertable);

        MOV(32, PPCSTATE(pc), Imm32(op.address));
        WriteExceptionExit();
        SwitchToNearCode();
      }

      gpr.Commit();
      fpr.Commit();

      // If we have a register that will never be used again, discard or flush it.
      if (!bJITRegisterCacheOff)
      {
        gpr.Discard(op.gprDiscardable);
        // FP conversions/arithmetic leave fD untouched on SNaN/enabled-exception when VE=1.
      }
      gpr.Flush(~(op.gprWillBeRead | op.gprWillBeWritten), RegCache::FlushMode::Full);
      fpr.Flush(~(op.fprWillBeRead | op.fprWillBeWritten), RegCache::FlushMode::Full);
      gpr.Flush(~op.gprWillBeWritten, RegCache::FlushMode::Undirty);
      fpr.Flush(~op.fprWillBeWritten, RegCache::FlushMode::Undirty);
    }

    i += js.skipInstructions;
    js.skipInstructions = 0;
  }

  LeaveVectorFloatMode();

  if (code_block.m_broken)
  {
    gpr.Flush();
    fpr.Flush();
    WriteExit(nextPC);
  }

  // When linking to an entry point immediately following it in memory, a JIT block's furthest
  // exit can, as a micro-optimization, overwrite the JMP instruction with a multibyte NOP.
  // See: 'JitBlockCache::WriteLinkBlock'
  // In order to do this in a non-sketchy way, a JIT block must own the alignment padding bytes.
  AlignCode4();  // TODO: Test if this or AlignCode16 make a difference from GetCodePtr

  if (HasWriteFailed() || m_far_code.HasWriteFailed())
  {
    if (HasWriteFailed())
      WARN_LOG_FMT(DYNA_REC, "JIT ran out of space in near code region during code generation.");
    if (m_far_code.HasWriteFailed())
      WARN_LOG_FMT(DYNA_REC, "JIT ran out of space in far code region during code generation.");

    return false;
  }

  return true;
}

void Jit64::EraseSingleBlock(const JitBlock& block)
{
  blocks.EraseSingleBlock(block);
  FreeRanges();
}

std::vector<JitBase::MemoryStats> Jit64::GetMemoryStats() const
{
  return {{"near", m_free_ranges_near.get_stats()}, {"far", m_free_ranges_far.get_stats()}};
}

BitSet32 Jit64::CallerSavedRegistersInUse(BitSet32 additional_registers) const
{
  BitSet32 in_use = gpr.HostRegistersInUse().Cast<u32>() |
                    (fpr.HostRegistersInUse().Cast<u32>() << 16) | additional_registers;
  return in_use & ABI_ALL_CALLER_SAVED;
}

void Jit64::EnableBlockLink()
{
  jo.enableBlocklink = true;
}

void Jit64::EnableOptimization()
{
  analyzer.SetOption(PPCAnalyst::PPCAnalyzer::OPTION_CONDITIONAL_CONTINUE);
  analyzer.SetOption(PPCAnalyst::PPCAnalyzer::OPTION_BRANCH_MERGE);
  analyzer.SetOption(PPCAnalyst::PPCAnalyzer::OPTION_CROR_MERGE);
  analyzer.SetOption(PPCAnalyst::PPCAnalyzer::OPTION_CARRY_MERGE);
  analyzer.SetOption(PPCAnalyst::PPCAnalyzer::OPTION_BRANCH_FOLLOW);
}
