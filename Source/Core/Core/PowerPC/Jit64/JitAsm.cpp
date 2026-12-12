// Copyright 2008 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/Jit64/JitAsm.h"

#include <climits>
#include <utility>

#include "Common/CommonTypes.h"
#include "Common/x64ABI.h"
#include "Common/x64Emitter.h"
#include "Core/PowerPC/Jit64/Jit.h"
#include "Core/PowerPC/Jit64Common/Jit64PowerPCState.h"

using namespace Gen;

Jit64AsmRoutineManager::Jit64AsmRoutineManager(Jit64& jit) : CommonAsmRoutines(jit)
{
}

void Jit64AsmRoutineManager::Init()
{
  m_const_pool.Init(AllocChildCodeSpace(4096), 4096);
  Generate();
  WriteProtect(true);
}

// PLAN: no more block numbers - crazy opcodes just contain offset within
// dynarec buffer
// At this offset - 4, there is an int specifying the block number.

void Jit64AsmRoutineManager::Generate()
{
  enter_code = AlignCode16();
  // We need to own the beginning of RSP, so we do an extra stack adjustment
  // for the shadow region before calls in this function.  This call will
  // waste a bit of space for a second shadow, but whatever.
  ABI_PushRegistersAndAdjustStack(ABI_ALL_CALLEE_SAVED, 8, /*frame*/ 16);

  auto& ppc_state = m_jit.m_ppc_state;

  // Two statically allocated registers.
  // MOV(64, R(RMEM), Imm64((u64)Memory::physical_base));
  MOV(64, R(RPPCSTATE), Imm64((u64)&ppc_state + 0x80));

  MOV(64, PPCSTATE(stored_stack_pointer), R(RSP));

  // something that can't pass the BLR test
  MOV(64, MDisp(RSP, 8), Imm32((u32)-1));

  // do
  // {
  //   Poll();  // Checks for exceptions (changes pc), the budget and the stop flag
  //   do
  //   {
  // dispatcher_no_check:
  //     ExecuteBlock(JitBase::Dispatch());
  // dispatcher:
  //   } while (m_ppc_state.downcount > 0);
  // do_timing:
  //   npc = pc;
  // } while (!Poll());  // the run is not over
  const u8* outerLoop = GetCodePtr();
  ABI_PushRegistersAndAdjustStack({}, 0);
  ABI_CallFunctionP(Jit64::Poll, &m_jit);
  ABI_PopRegistersAndAdjustStack({}, 0);
  // Poll returns whether the run is over, in the low byte
  TEST(8, R(ABI_RETURN), R(ABI_RETURN));
  FixupBranch exit = J_CC(CC_NZ, Jump::Near);

  // When we've just entered the jit we need to update the membase
  // Poll may have run guest code, so it makes sense to do this here.
  MOV(64, R(RMEM), PPCSTATE(mem_ptr));

  // skip the sync and compare first time
  FixupBranch skipToRealDispatch = J(Jump::Short);

  dispatcher_mispredicted_blr = GetCodePtr();
  AND(32, PPCSTATE(pc), Imm32(0xFFFFFFFC));

  ResetStack(*this);

  SUB(32, PPCSTATE(downcount), R(RSCRATCH2));

  dispatcher = GetCodePtr();

  // Expected result of SUB(32, PPCSTATE(downcount), Imm32(block_cycles)) is in RFLAGS.
  // Branch if downcount is <= 0 (signed).
  FixupBranch bail = J_CC(CC_LE, Jump::Near);

  dispatcher_no_timing_check = GetCodePtr();

  SetJumpTarget(skipToRealDispatch);

  dispatcher_no_check = GetCodePtr();

  // The invalidations that other threads queued are applied between blocks (plan section 3)
  MOV(64, R(RSCRATCH), PPCSTATE(pending_invalidations));
  CMP(8, MatR(RSCRATCH), Imm8(0));
  FixupBranch drain = J_CC(CC_NE, Jump::Near);

  // The following is a translation of JitBaseBlockCache::Dispatch into assembly.
  {
    // Fast block number lookup.
    // ((PC >> 2) & mask) * sizeof(JitBlock*) = (PC & (mask << 2)) * 2
    MOV(32, R(RSCRATCH), PPCSTATE(pc));
    // Keep a copy for later.
    MOV(32, R(RSCRATCH_EXTRA), R(RSCRATCH));
    AND(32, R(RSCRATCH), Imm32(JitBaseBlockCache::FAST_BLOCK_MAP_FALLBACK_MASK << 2));
    MOV(64, R(RSCRATCH2), PPCSTATE(fast_block_map));
    MOV(64, R(RSCRATCH), MComplex(RSCRATCH2, RSCRATCH, SCALE_2, 0));

    // Check if we found a block.
    TEST(64, R(RSCRATCH), R(RSCRATCH));
    FixupBranch not_found = J_CC(CC_Z);

    // Check block.feature_flags.
    MOV(32, R(RSCRATCH2), PPCSTATE(feature_flags));
    // Also check the block.effectiveAddress. RSCRATCH_EXTRA still has the PC.
    SHL(64, R(RSCRATCH_EXTRA), Imm8(32));
    OR(64, R(RSCRATCH2), R(RSCRATCH_EXTRA));

    static_assert(offsetof(JitBlockData, feature_flags) + 4 ==
                  offsetof(JitBlockData, effectiveAddress));

    CMP(64, R(RSCRATCH2),
        MDisp(RSCRATCH, static_cast<s32>(offsetof(JitBlockData, feature_flags))));

    FixupBranch state_mismatch = J_CC(CC_NE);
    // Success; branch to the block we found.
    JMPptr(MDisp(RSCRATCH, static_cast<s32>(offsetof(JitBlockData, normalEntry))));

    SetJumpTarget(not_found);
    SetJumpTarget(state_mismatch);

    // Failure, fallback to the C++ dispatcher for calling the JIT.
  }

  // A miss in the fast map may still be a block: pcs that are equal modulo the map's size evict
  // each other, and Dispatch moves the block back in.
  ABI_PushRegistersAndAdjustStack({}, 0);
  MOV(64, R(ABI_PARAM1), Imm64(reinterpret_cast<u64>(&m_jit)));
  ABI_CallFunction(JitBase::Dispatch);
  ABI_PopRegistersAndAdjustStack({}, 0);

  TEST(64, R(ABI_RETURN), R(ABI_RETURN));
  FixupBranch no_block_available = J_CC(CC_Z);

  // Jump to the block
  JMPptr(R(ABI_RETURN));

  SetJumpTarget(no_block_available);

  // We reset the stack because Jit might clear the code cache.
  // Also if we are in the middle of disabling BLR optimization on windows
  // we need to reset the stack before _resetstkoflw() is called in Jit
  // otherwise we will generate a second stack overflow exception during DoJit()
  ResetStack(*this);

  ABI_PushRegistersAndAdjustStack({}, 0);
  MOV(64, R(ABI_PARAM1), Imm64(reinterpret_cast<u64>(&m_jit)));
  MOV(32, R(ABI_PARAM2), PPCSTATE(pc));
  ABI_CallFunction(JitTrampoline);
  ABI_PopRegistersAndAdjustStack({}, 0);

  // If the first instruction could not be read, or an interpreted start raised an exception, it is
  // pending for the host, at pc
  CMP(32, PPCSTATE(Exceptions), Imm32(0));
  FixupBranch exception_pending = J_CC(CC_NE, Jump::Near);

  // A start that ran on the interpreter spent cycles
  CMP(32, PPCSTATE(downcount), Imm8(0));
  JMP(dispatcher);

  SetJumpTarget(drain);
  ABI_PushRegistersAndAdjustStack({}, 0);
  ABI_CallFunctionP(JitBase::DrainInvalidations, &m_jit);
  ABI_PopRegistersAndAdjustStack({}, 0);
  JMP(dispatcher_no_check);

  SetJumpTarget(bail);
  SetJumpTarget(exception_pending);
  do_timing = GetCodePtr();

  // npc must contain the next pc for the host's exception handling
  MOV(32, R(RSCRATCH), PPCSTATE(pc));
  MOV(32, PPCSTATE(npc), R(RSCRATCH));
  JMP(outerLoop, true);

  // Landing pad for drec space
  dispatcher_exit = GetCodePtr();
  SetJumpTarget(exit);

  // Reset the stack pointer, since the BLR optimization may have pushed things onto the stack
  // without popping them.
  ResetStack(*this);

  ABI_PopRegistersAndAdjustStack(ABI_ALL_CALLEE_SAVED, 8, 16);
  RET();

  GenerateCommon();
}

void Jit64AsmRoutineManager::ResetStack(X64CodeBlock& emitter)
{
  emitter.MOV(64, R(RSP), PPCSTATE(stored_stack_pointer));
}

void Jit64AsmRoutineManager::GenerateCommon()
{
  // Jit64::WriteIndirectExit's miss: RSCRATCH is the exit's slot and pc the target. When the
  // target's block is in the fast block map, the slot remembers it and the jump is made; otherwise
  // this is dispatcher_no_check, which drains the invalidations that other threads queued and finds
  // or translates the block.
  indirect_miss = AlignCode4();
  {
    MOV(64, R(R8), R(RSCRATCH));
    MOV(64, R(RSCRATCH), PPCSTATE(pending_invalidations));
    CMP(8, MatR(RSCRATCH), Imm8(0));
    FixupBranch pending = J_CC(CC_NE, Jump::Near);

    MOV(32, R(RSCRATCH), PPCSTATE(pc));
    MOV(32, R(R9), R(RSCRATCH));
    MOV(32, R(RSCRATCH_EXTRA), R(RSCRATCH));
    AND(32, R(RSCRATCH), Imm32(JitBaseBlockCache::FAST_BLOCK_MAP_FALLBACK_MASK << 2));
    MOV(64, R(RSCRATCH2), PPCSTATE(fast_block_map));
    MOV(64, R(RSCRATCH), MComplex(RSCRATCH2, RSCRATCH, SCALE_2, 0));
    TEST(64, R(RSCRATCH), R(RSCRATCH));
    FixupBranch not_found = J_CC(CC_Z, Jump::Near);

    MOV(32, R(RSCRATCH2), PPCSTATE(feature_flags));
    SHL(64, R(RSCRATCH_EXTRA), Imm8(32));
    OR(64, R(RSCRATCH2), R(RSCRATCH_EXTRA));
    CMP(64, R(RSCRATCH2),
        MDisp(RSCRATCH, static_cast<s32>(offsetof(JitBlockData, feature_flags))));
    FixupBranch state_mismatch = J_CC(CC_NE, Jump::Near);

    MOV(64, R(RSCRATCH2), ImmPtr(m_jit.GetBlockCache()->GetIndirectEpoch()));
    MOV(64, R(RSCRATCH2), MatR(RSCRATCH2));

    // A slot that holds a target of this epoch and misses has seen the target change
    MOV(64, R(RSCRATCH_EXTRA), MatR(R8));
    XOR(64, R(RSCRATCH_EXTRA), R(RSCRATCH2));
    SHR(64, R(RSCRATCH_EXTRA), Imm8(32));
    FixupBranch not_counted = J_CC(CC_NZ, Jump::Near);
    ADD(64, MDisp(R8, static_cast<s32>(offsetof(IndirectSlot, changes))), Imm8(1));
    CMP(64, MDisp(R8, static_cast<s32>(offsetof(IndirectSlot, changes))),
        Imm8(static_cast<u8>(JitBaseBlockCache::INDIRECT_MEGAMORPHIC_CHANGES)));
    FixupBranch megamorphic = J_CC(CC_AE, Jump::Near);

    SetJumpTarget(not_counted);
    OR(64, R(RSCRATCH2), R(R9));
    MOV(64, R(RSCRATCH), MDisp(RSCRATCH, static_cast<s32>(offsetof(JitBlockData, normalEntry))));
    MOV(64, MatR(R8), R(RSCRATCH2));
    MOV(64, MDisp(R8, static_cast<s32>(offsetof(IndirectSlot, entry))), R(RSCRATCH));
    JMPptr(R(RSCRATCH));

    SetJumpTarget(megamorphic);
    MOV(64, R(ABI_PARAM2), R(R8));
    ABI_PushRegistersAndAdjustStack({}, 0);
    MOV(64, R(ABI_PARAM1), Imm64(reinterpret_cast<u64>(&m_jit)));
    ABI_CallFunction(Jit64::SilenceIndirectExit);
    ABI_PopRegistersAndAdjustStack({}, 0);
    JMP(dispatcher_no_check, true);

    SetJumpTarget(pending);
    SetJumpTarget(not_found);
    SetJumpTarget(state_mismatch);
    JMP(dispatcher_no_check, true);
  }

  frsqrte = AlignCode4();
  GenFrsqrte();
  fres = AlignCode4();
  GenFres();
  mfcr = AlignCode4();
  GenMfcr();
  cdts = AlignCode4();
  GenConvertDoubleToSingle();
  fmadds_eft = AlignCode4();
  GenerateFmaddsEft();
}
