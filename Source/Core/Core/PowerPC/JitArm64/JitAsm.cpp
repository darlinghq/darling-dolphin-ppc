// Copyright 2014 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/JitArm64/Jit.h"

#include <bit>
#include <limits>
#include <utility>

#include "Common/Arm64Emitter.h"
#include "Common/CPUDetect.h"
#include "Common/CommonTypes.h"
#include "Common/FloatUtils.h"
#include "Common/MathUtil.h"

#include "Core/PowerPC/Gekko.h"
#include "Core/PowerPC/JitCommon/JitAsmCommon.h"
#include "Core/PowerPC/JitCommon/JitCache.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"

using namespace Arm64Gen;

void JitArm64::GenerateAsm()
{
  const Common::ScopedJITPageWriteAndNoExecute enable_jit_page_writes;

  // This value is all of the callee saved registers that we are required to save.
  // According to the AACPS64 we need to save R19 ~ R30 and Q8 ~ Q15.
  const u32 ALL_CALLEE_SAVED = 0x7FF80000;
  const u32 ALL_CALLEE_SAVED_FPR = 0x0000FF00;
  BitSet32 regs_to_save(ALL_CALLEE_SAVED);
  BitSet32 regs_to_save_fpr(ALL_CALLEE_SAVED_FPR);
  enter_code = GetCodePtr();

  ABI_PushRegisters(regs_to_save);
  m_float_emit.ABI_PushRegisters(regs_to_save_fpr, ARM64Reg::X8);

  MOVP2R(PPC_REG, &m_ppc_state);

  // Store the stack pointer, so we can reset it if the BLR optimization fails.
  ADD(ARM64Reg::X8, ARM64Reg::SP, 0);
  STR(IndexType::Unsigned, ARM64Reg::X8, PPC_REG, PPCSTATE_OFF(stored_stack_pointer));

  // Push {nullptr; -1} as invalid destination on the stack.
  MOVI2R(ARM64Reg::X8, 0xFFFF'FFFF'FFFF'FFFF);
  STP(IndexType::Pre, ARM64Reg::ZR, ARM64Reg::X8, ARM64Reg::SP, -16);

  // The PC will be loaded into DISPATCHER_PC after the call to Poll(), which hands the pending
  // exception, if any, to the host, so we don't know what PC to use until afterwards.
  FixupBranch to_start_of_timing_slice = B();

  // If we align the dispatcher to a page then we can load its location with one ADRP instruction
  // do
  // {
  //   Poll();  // <-- Checks for exceptions (changes PC), the budget and the stop flag
  //   DISPATCHER_PC = PC;
  //   do
  //   {
  // dispatcher_no_check:
  //     ExecuteBlock(JitBase::Dispatch());
  // dispatcher:
  //   } while (m_ppc_state.downcount > 0);
  // do_timing:
  //   NPC = PC = DISPATCHER_PC;
  // } while (!Poll());  // the run is not over
  AlignCodePage();
  dispatcher = GetCodePtr();

  // Downcount Check
  // The result of slice decrementation should be in flags if somebody jumped here
  FixupBranch bail = B(CC_LE);

  dispatcher_no_timing_check = GetCodePtr();

  dispatcher_no_check = GetCodePtr();

  static_assert(PPCSTATE_OFF(pending_invalidations) <= 32760 &&
                    PPCSTATE_OFF(fast_block_map) <= 32760,
                "LDR(64bit) can't reach the dispatcher's pointers");
  // The invalidations that other threads queued are applied between blocks (plan section 3)
  LDR(IndexType::Unsigned, ARM64Reg::X8, PPC_REG, PPCSTATE_OFF(pending_invalidations));
  LDRB(IndexType::Unsigned, ARM64Reg::W8, ARM64Reg::X8, 0);
  FixupBranch drain = CBNZ(ARM64Reg::W8);

  bool assembly_dispatcher = true;

  if (assembly_dispatcher)
  {
    {
      ARM64Reg pc_masked = ARM64Reg::W8;
      ARM64Reg cache_base = ARM64Reg::X9;
      ARM64Reg block = ARM64Reg::X10;
      ARM64Reg pc = ARM64Reg::W11;
      ARM64Reg feature_flags = ARM64Reg::W12;
      ARM64Reg feature_flags_2 = ARM64Reg::W13;
      ARM64Reg entry = ARM64Reg::X14;

      // iCache[(address >> 2) & iCache_Mask];
      LDR(IndexType::Unsigned, cache_base, PPC_REG, PPCSTATE_OFF(fast_block_map));
      // The index is (pc >> 2) & FAST_BLOCK_MAP_FALLBACK_MASK, as in JitBaseBlockCache::Dispatch
      UBFX(pc_masked, DISPATCHER_PC, 2,
           MathUtil::IntLog2(JitBaseBlockCache::FAST_BLOCK_MAP_FALLBACK_ELEMENTS));
      LDR(block, cache_base, ArithOption(EncodeRegTo64(pc_masked), true));
      FixupBranch not_found = CBZ(block);

      // b.effectiveAddress != addr || b.feature_flags != feature_flags
      static_assert(offsetof(JitBlockData, feature_flags) + 4 ==
                    offsetof(JitBlockData, effectiveAddress));
      LDP(IndexType::Signed, feature_flags, pc, block, offsetof(JitBlockData, feature_flags));
      LDR(IndexType::Unsigned, feature_flags_2, PPC_REG, PPCSTATE_OFF(feature_flags));
      CMP(pc, DISPATCHER_PC);
      FixupBranch pc_mismatch = B(CC_NEQ);

      LDR(IndexType::Unsigned, entry, block, offsetof(JitBlockData, normalEntry));
      CMP(feature_flags, feature_flags_2);
      FixupBranch feature_flags_mismatch = B(CC_NEQ);

      // return blocks[block_num].normalEntry;
      BR(entry);

      SetJumpTarget(not_found);
      SetJumpTarget(pc_mismatch);
      SetJumpTarget(feature_flags_mismatch);
    }
  }

  STR(IndexType::Unsigned, DISPATCHER_PC, PPC_REG, PPCSTATE_OFF(pc));

  // A miss in the fast map may still be a block: pcs that are equal modulo the map's size evict
  // each other, and Dispatch moves the block back in.
  MOVP2R(ARM64Reg::X8, reinterpret_cast<void*>(&JitBase::Dispatch));
  MOVP2R(ARM64Reg::X0, this);
  BLR(ARM64Reg::X8);

  FixupBranch no_block_available = CBZ(ARM64Reg::X0);

  BR(ARM64Reg::X0);

  SetJumpTarget(no_block_available);

  // Call JIT
  ResetStack();
  ABI_CallFunction(&JitTrampoline, this, DISPATCHER_PC);

  // A start that ran on the interpreter moved pc and spent cycles. If the first instruction could
  // not be read, or an interpreted one raised an exception, it is pending for the host, at pc.
  LDR(IndexType::Unsigned, DISPATCHER_PC, PPC_REG, PPCSTATE_OFF(pc));
  LDR(IndexType::Unsigned, ARM64Reg::W8, PPC_REG, PPCSTATE_OFF(Exceptions));
  FixupBranch exception_pending = CBNZ(ARM64Reg::W8);

  LDR(IndexType::Unsigned, ARM64Reg::W8, PPC_REG, PPCSTATE_OFF(downcount));
  CMP(ARM64Reg::W8, 0);
  B(dispatcher);

  SetJumpTarget(drain);
  ABI_CallFunction(&JitBase::DrainInvalidations, static_cast<JitBase*>(this));
  B(dispatcher_no_check);

  SetJumpTarget(bail);
  SetJumpTarget(exception_pending);
  do_timing = GetCodePtr();
  // Write the current PC out to PPCSTATE
  static_assert(PPCSTATE_OFF(pc) <= 252);
  static_assert(PPCSTATE_OFF(pc) + 4 == PPCSTATE_OFF(npc));
  STP(IndexType::Signed, DISPATCHER_PC, DISPATCHER_PC, PPC_REG, PPCSTATE_OFF(pc));

  SetJumpTarget(to_start_of_timing_slice);
  ABI_CallFunction(&JitArm64::Poll, this);
  // Poll returns whether the run is over, in the low bit
  FixupBranch exit = TBNZ(ARM64Reg::W0, 0);

  // When we've just entered the jit we need to load the membase
  EmitUpdateMembase();

  // Load the PC back into DISPATCHER_PC (the host might have changed it)
  LDR(IndexType::Unsigned, DISPATCHER_PC, PPC_REG, PPCSTATE_OFF(pc));

  // We can safely assume that downcount >= 1
  B(dispatcher_no_check);

  dispatcher_exit = GetCodePtr();
  SetJumpTarget(exit);

  // Reset the stack pointer, since the BLR optimization may have pushed things onto the stack
  // without popping them.
  LDR(IndexType::Unsigned, ARM64Reg::X8, PPC_REG, PPCSTATE_OFF(stored_stack_pointer));
  ADD(ARM64Reg::SP, ARM64Reg::X8, 0);

  m_float_emit.ABI_PopRegisters(regs_to_save_fpr, ARM64Reg::X8);
  ABI_PopRegisters(regs_to_save);
  RET(ARM64Reg::X30);

  GenerateCommonAsm();

  FlushIcache();
  m_far_code.FlushIcache();
}

void JitArm64::GenerateCommonAsm()
{
  // WriteIndirectExit's miss: X1 is the exit's slot and DISPATCHER_PC the target. When the target's
  // block is in the fast block map, the slot remembers it and the jump is made; otherwise this is
  // dispatcher_no_check, which drains the invalidations that other threads queued and finds or
  // translates the block.
  GetAsmRoutines()->indirect_miss = GetCodePtr();
  {
    ARM64Reg pc_masked = ARM64Reg::W8;
    ARM64Reg cache_base = ARM64Reg::X9;
    ARM64Reg block = ARM64Reg::X10;
    ARM64Reg pc = ARM64Reg::W11;
    ARM64Reg feature_flags = ARM64Reg::W12;
    ARM64Reg feature_flags_2 = ARM64Reg::W13;
    ARM64Reg entry = ARM64Reg::X14;
    ARM64Reg key = ARM64Reg::X15;
    ARM64Reg changes = ARM64Reg::X16;

    LDR(IndexType::Unsigned, cache_base, PPC_REG, PPCSTATE_OFF(pending_invalidations));
    LDRB(IndexType::Unsigned, pc_masked, cache_base, 0);
    FixupBranch pending = CBNZ(pc_masked);

    LDR(IndexType::Unsigned, cache_base, PPC_REG, PPCSTATE_OFF(fast_block_map));
    UBFX(pc_masked, DISPATCHER_PC, 2,
         MathUtil::IntLog2(JitBaseBlockCache::FAST_BLOCK_MAP_FALLBACK_ELEMENTS));
    LDR(block, cache_base, ArithOption(EncodeRegTo64(pc_masked), true));
    FixupBranch not_found = CBZ(block);

    LDP(IndexType::Signed, feature_flags, pc, block, offsetof(JitBlockData, feature_flags));
    LDR(IndexType::Unsigned, feature_flags_2, PPC_REG, PPCSTATE_OFF(feature_flags));
    CMP(pc, DISPATCHER_PC);
    FixupBranch pc_mismatch = B(CC_NEQ);
    CMP(feature_flags, feature_flags_2);
    FixupBranch feature_flags_mismatch = B(CC_NEQ);

    LDR(IndexType::Unsigned, entry, block, offsetof(JitBlockData, normalEntry));
    MOVP2R(key, GetBlockCache()->GetIndirectEpoch());
    LDR(IndexType::Unsigned, key, key, 0);

    // A slot that holds a target of this epoch and misses has seen the target change
    LDR(IndexType::Unsigned, changes, ARM64Reg::X1, offsetof(IndirectSlot, key));
    EOR(changes, changes, key);
    LSR(changes, changes, 32);
    FixupBranch not_counted = CBNZ(changes);
    LDR(IndexType::Unsigned, changes, ARM64Reg::X1, offsetof(IndirectSlot, changes));
    ADD(changes, changes, 1);
    STR(IndexType::Unsigned, changes, ARM64Reg::X1, offsetof(IndirectSlot, changes));
    CMP(changes, JitBaseBlockCache::INDIRECT_MEGAMORPHIC_CHANGES);
    FixupBranch megamorphic = B(CC_HS);

    SetJumpTarget(not_counted);
    ORR(key, key, EncodeRegTo64(DISPATCHER_PC));
    STP(IndexType::Signed, key, entry, ARM64Reg::X1, 0);
    BR(entry);

    SetJumpTarget(megamorphic);
    ABI_CallFunction(&JitArm64::SilenceIndirectExit, this, ARM64Reg::X1);
    B(dispatcher_no_check);

    SetJumpTarget(pending);
    SetJumpTarget(not_found);
    SetJumpTarget(pc_mismatch);
    SetJumpTarget(feature_flags_mismatch);
    B(dispatcher_no_check);
  }

  GetAsmRoutines()->fres = GetCodePtr();
  GenerateFres();

  GetAsmRoutines()->frsqrte = GetCodePtr();
  GenerateFrsqrte();

  GetAsmRoutines()->cdts = GetCodePtr();
  GenerateConvertDoubleToSingle();

  GetAsmRoutines()->cstd = GetCodePtr();
  GenerateConvertSingleToDouble();

  GetAsmRoutines()->fprf_single = GetCodePtr();
  GenerateFPRF(true);
  GetAsmRoutines()->fprf_double = GetCodePtr();
  GenerateFPRF(false);
}

// Input: X1 contains input, and D0 contains result of running the input through AArch64 FRECPE.
// Output in X0 and memory (PPCState). Clobbers X0-X4 and flags.
void JitArm64::GenerateFres()
{
  // The idea behind this implementation: AArch64's frecpe instruction calculates the exponent and
  // sign the same way as PowerPC's fresx does. For the special inputs zero, NaN and infinity,
  // even the mantissa matches. But the mantissa does not match for most other inputs, so in the
  // normal case we calculate the mantissa using the table-based algorithm from the interpreter.

  UBFX(ARM64Reg::X2, ARM64Reg::X1, 52, 11);  // Grab the exponent
  m_float_emit.FMOV(ARM64Reg::X0, ARM64Reg::D0);
  AND(ARM64Reg::X3, ARM64Reg::X1, LogicalImm(Common::DOUBLE_SIGN, GPRSize::B64));
  CMP(ARM64Reg::X2, 895);
  FixupBranch small_exponent = B(CCFlags::CC_LO);

  CMP(ARM64Reg::X2, 1148);
  FixupBranch large_exponent = B(CCFlags::CC_HI);

  UBFX(ARM64Reg::X2, ARM64Reg::X1, 47, 5);  // Grab upper part of mantissa
  MOVP2R(ARM64Reg::X3, &Common::fres_expected);
  ADD(ARM64Reg::X2, ARM64Reg::X3, ARM64Reg::X2, ArithOption(ARM64Reg::X2, ShiftType::LSL, 3));
  UBFX(ARM64Reg::X1, ARM64Reg::X1, 37, 10);  // Grab lower part of mantissa
  LDP(IndexType::Signed, ARM64Reg::W2, ARM64Reg::W3, ARM64Reg::X2, 0);
  MOVI2R(ARM64Reg::W4, 1);
  MADD(ARM64Reg::W1, ARM64Reg::W3, ARM64Reg::W1, ARM64Reg::W4);
  SUB(ARM64Reg::W1, ARM64Reg::W2, ARM64Reg::W1, ArithOption(ARM64Reg::W1, ShiftType::LSR, 1));
  AND(ARM64Reg::X0, ARM64Reg::X0,
      LogicalImm(Common::DOUBLE_SIGN | Common::DOUBLE_EXP, GPRSize::B64));
  ORR(ARM64Reg::X0, ARM64Reg::X0, ARM64Reg::X1, ArithOption(ARM64Reg::X1, ShiftType::LSL, 29));
  RET();

  SetJumpTarget(small_exponent);
  TST(ARM64Reg::X1, LogicalImm(Common::DOUBLE_EXP | Common::DOUBLE_FRAC, GPRSize::B64));
  FixupBranch zero = B(CCFlags::CC_EQ);
  MOVI2R(ARM64Reg::X4, std::bit_cast<u64>(static_cast<double>(std::numeric_limits<float>::max())));
  ORR(ARM64Reg::X0, ARM64Reg::X3, ARM64Reg::X4);
  RET();

  SetJumpTarget(zero);
  LDR(IndexType::Unsigned, ARM64Reg::W4, PPC_REG, PPCSTATE_OFF(fpscr));
  FixupBranch skip_set_zx = TBNZ(ARM64Reg::W4, 26);
  ORRI2R(ARM64Reg::W4, ARM64Reg::W4, FPSCR_FX | FPSCR_ZX, ARM64Reg::W2);
  STR(IndexType::Unsigned, ARM64Reg::W4, PPC_REG, PPCSTATE_OFF(fpscr));
  SetJumpTarget(skip_set_zx);
  RET();

  SetJumpTarget(large_exponent);
  CMP(ARM64Reg::X2, 0x7FF);
  CSEL(ARM64Reg::X0, ARM64Reg::X0, ARM64Reg::X3, CCFlags::CC_EQ);
  RET();
}

// Input: X1 contains input, and D0 contains result of running the input through AArch64 FRSQRTE.
// Output in X0 and memory (PPCState). Clobbers X0-X3 and flags.
void JitArm64::GenerateFrsqrte()
{
  // The idea behind this implementation: AArch64's frsqrte instruction calculates the exponent and
  // sign the same way as PowerPC's frsqrtex does. For the special inputs zero, negative, NaN and
  // inf, even the mantissa matches. But the mantissa does not match for most other inputs, so in
  // the normal case we calculate the mantissa using the table-based algorithm from the interpreter.

  LSL(ARM64Reg::X2, ARM64Reg::X1, 1);
  m_float_emit.FMOV(ARM64Reg::X0, ARM64Reg::D0);
  CLS(ARM64Reg::X3, ARM64Reg::X2);
  TST(ARM64Reg::X1, LogicalImm(Common::DOUBLE_SIGN, GPRSize::B64));
  CCMP(ARM64Reg::X3, Common::DOUBLE_EXP_WIDTH - 1, 0b0010, CCFlags::CC_EQ);
  FixupBranch not_positive_normal = B(CCFlags::CC_HS);

  const u8* positive_normal = GetCodePtr();
  UBFX(ARM64Reg::X2, ARM64Reg::X1, 48, 5);
  MOVP2R(ARM64Reg::X3, &Common::frsqrte_expected);
  ADD(ARM64Reg::X2, ARM64Reg::X3, ARM64Reg::X2, ArithOption(ARM64Reg::X2, ShiftType::LSL, 3));
  LDP(IndexType::Signed, ARM64Reg::W3, ARM64Reg::W2, ARM64Reg::X2, 0);
  UBFX(ARM64Reg::X1, ARM64Reg::X1, 37, 11);
  AND(ARM64Reg::X0, ARM64Reg::X0,
      LogicalImm(Common::DOUBLE_SIGN | Common::DOUBLE_EXP, GPRSize::B64));
  MADD(ARM64Reg::W1, ARM64Reg::W1, ARM64Reg::W2, ARM64Reg::W3);
  ORR(ARM64Reg::X0, ARM64Reg::X0, ARM64Reg::X1, ArithOption(ARM64Reg::X1, ShiftType::LSL, 26));
  RET();

  SetJumpTarget(not_positive_normal);
  LDR(IndexType::Unsigned, ARM64Reg::W3, PPC_REG, PPCSTATE_OFF(fpscr));
  FixupBranch not_positive_normal_not_zero = CBNZ(ARM64Reg::X2);

  // Zero
  FixupBranch skip_set_zx = TBNZ(ARM64Reg::W3, 26);
  ORRI2R(ARM64Reg::W3, ARM64Reg::W3, FPSCR_FX | FPSCR_ZX, ARM64Reg::W2);
  const u8* store_fpscr = GetCodePtr();
  STR(IndexType::Unsigned, ARM64Reg::W3, PPC_REG, PPCSTATE_OFF(fpscr));
  SetJumpTarget(skip_set_zx);
  const u8* done = GetCodePtr();
  RET();

  SetJumpTarget(not_positive_normal_not_zero);
  FixupBranch nan_or_inf = TBNZ(ARM64Reg::X1, 62);
  FixupBranch negative = TBNZ(ARM64Reg::X1, 63);

  // "Normalize" denormal values.
  // The simplified calculation used here results in the upper 11 bits being incorrect,
  // but that's fine, because the code we jump to never reads those bits.
  CLZ(ARM64Reg::X3, ARM64Reg::X1);
  LSLV(ARM64Reg::X1, ARM64Reg::X1, ARM64Reg::X3);
  LSR(ARM64Reg::X1, ARM64Reg::X1, 11);
  BFI(ARM64Reg::X1, ARM64Reg::X3, 52, 12);
  B(positive_normal);

  SetJumpTarget(nan_or_inf);
  MOVI2R(ARM64Reg::X2, std::bit_cast<u64>(-std::numeric_limits<double>::infinity()));
  CMP(ARM64Reg::X1, ARM64Reg::X2);
  B(CCFlags::CC_NEQ, done);

  SetJumpTarget(negative);
  TBNZ(ARM64Reg::W3, 9, done);
  ORRI2R(ARM64Reg::W3, ARM64Reg::W3, FPSCR_FX | FPSCR_VXSQRT, ARM64Reg::W2);
  B(store_fpscr);
}

// Input in X0, output in W1, clobbers X0-X3 and flags.
void JitArm64::GenerateConvertDoubleToSingle()
{
  UBFX(ARM64Reg::X2, ARM64Reg::X0, 52, 11);
  LSR(ARM64Reg::X1, ARM64Reg::X0, 32);
  SUB(ARM64Reg::W3, ARM64Reg::W2, 874);
  CMP(ARM64Reg::W3, 896 - 874);
  FixupBranch denormal = B(CCFlags::CC_LS);

  BFXIL(ARM64Reg::X1, ARM64Reg::X0, 29, 30);
  RET();

  SetJumpTarget(denormal);
  LSR(ARM64Reg::X3, ARM64Reg::X0, 21);
  MOVZ(ARM64Reg::X0, 905);
  ORR(ARM64Reg::W3, ARM64Reg::W3, LogicalImm(0x80000000, GPRSize::B32));
  SUB(ARM64Reg::W2, ARM64Reg::W0, ARM64Reg::W2);
  LSRV(ARM64Reg::W2, ARM64Reg::W3, ARM64Reg::W2);
  AND(ARM64Reg::X3, ARM64Reg::X1, LogicalImm(0x80000000, GPRSize::B64));
  ORR(ARM64Reg::X1, ARM64Reg::X3, ARM64Reg::X2);
  RET();
}

// Input in W0, output in X1, clobbers X0-X4 and flags.
void JitArm64::GenerateConvertSingleToDouble()
{
  UBFX(ARM64Reg::W1, ARM64Reg::W0, 23, 8);
  FixupBranch normal_or_nan = CBNZ(ARM64Reg::W1);

  AND(ARM64Reg::W1, ARM64Reg::W0, LogicalImm(0x007fffff, GPRSize::B32));
  FixupBranch denormal = CBNZ(ARM64Reg::W1);

  // Zero
  LSL(ARM64Reg::X1, ARM64Reg::X0, 32);
  RET();

  SetJumpTarget(denormal);
  AND(ARM64Reg::W2, ARM64Reg::W0, LogicalImm(0x80000000, GPRSize::B32));
  CLZ(ARM64Reg::X3, ARM64Reg::X1);
  LSL(ARM64Reg::X2, ARM64Reg::X2, 32);
  ORR(ARM64Reg::X4, ARM64Reg::X3, LogicalImm(0xffffffffffffffc0, GPRSize::B64));
  SUB(ARM64Reg::X2, ARM64Reg::X2, ARM64Reg::X3, ArithOption(ARM64Reg::X3, ShiftType::LSL, 52));
  ADD(ARM64Reg::X3, ARM64Reg::X4, 23);
  LSLV(ARM64Reg::X1, ARM64Reg::X1, ARM64Reg::X3);
  BFI(ARM64Reg::X2, ARM64Reg::X1, 30, 22);
  MOVI2R(ARM64Reg::X1, 0x3a90000000000000);
  ADD(ARM64Reg::X1, ARM64Reg::X2, ARM64Reg::X1);
  RET();

  SetJumpTarget(normal_or_nan);
  AND(ARM64Reg::W2, ARM64Reg::W0, LogicalImm(0x40000000, GPRSize::B32));
  CMP(ARM64Reg::W1, 0xff);
  CSET(ARM64Reg::W4, CCFlags::CC_NEQ);
  AND(ARM64Reg::W3, ARM64Reg::W0, LogicalImm(0xc0000000, GPRSize::B32));
  EOR(ARM64Reg::W2, ARM64Reg::W4, ARM64Reg::W2, ArithOption(ARM64Reg::W2, ShiftType::LSR, 30));
  MOVI2R(ARM64Reg::X1, 0x3800000000000000);
  AND(ARM64Reg::W4, ARM64Reg::W0, LogicalImm(0x3fffffff, GPRSize::B32));
  LSL(ARM64Reg::X3, ARM64Reg::X3, 32);
  CMP(ARM64Reg::W2, 0);
  CSEL(ARM64Reg::X1, ARM64Reg::X1, ARM64Reg::ZR, CCFlags::CC_NEQ);
  BFI(ARM64Reg::X3, ARM64Reg::X4, 29, 30);
  ORR(ARM64Reg::X1, ARM64Reg::X3, ARM64Reg::X1);
  RET();
}

// Input in X0. Outputs to memory (PPCState). Clobbers X0-X4 and flags.
void JitArm64::GenerateFPRF(bool single)
{
  const auto reg_encoder = single ? EncodeRegTo32 : EncodeRegTo64;

  const ARM64Reg input_reg = reg_encoder(ARM64Reg::W0);
  const ARM64Reg cls_reg = reg_encoder(ARM64Reg::W2);

  constexpr ARM64Reg fprf_reg = ARM64Reg::W3;
  constexpr ARM64Reg fpscr_reg = ARM64Reg::W4;

  const int input_size = single ? 32 : 64;
  const int input_exp_size = single ? Common::FLOAT_EXP_WIDTH : Common::DOUBLE_EXP_WIDTH;
  const u64 input_frac_mask = single ? Common::FLOAT_FRAC : Common::DOUBLE_FRAC;
  constexpr u32 output_sign_mask = 0xC;

  // First of all, start the load of the old FPSCR value, in case it takes a while
  LDR(IndexType::Unsigned, fpscr_reg, PPC_REG, PPCSTATE_OFF(fpscr));

  CMP(input_reg, 0);  // Grab sign bit (conveniently the same bit for floats as for integers)
  LSL(cls_reg, input_reg, 1);
  FixupBranch not_zero = CBNZ(cls_reg);

  // exp == 0 && frac == 0
  MOVI2R(ARM64Reg::W3, Common::PPC_FPCLASS_PZ);
  MOVI2R(ARM64Reg::W1, Common::PPC_FPCLASS_NZ);
  CSEL(fprf_reg, ARM64Reg::W1, ARM64Reg::W3, CCFlags::CC_LT);

  const u8* write_fprf_and_ret = GetCodePtr();
  BFI(fpscr_reg, fprf_reg, FPRF_SHIFT, FPRF_WIDTH);
  STR(IndexType::Unsigned, fpscr_reg, PPC_REG, PPCSTATE_OFF(fpscr));
  RET();

  // exp != 0 || frac != 0
  SetJumpTarget(not_zero);
  CLS(cls_reg, cls_reg);

  // All branches except the zero branch handle the sign in the same way.
  // Perform that handling before branching further
  MOVI2R(ARM64Reg::W3, Common::PPC_FPCLASS_PN);
  MOVI2R(ARM64Reg::W1, Common::PPC_FPCLASS_NN);
  CSEL(fprf_reg, ARM64Reg::W1, ARM64Reg::W3, CCFlags::CC_LT);

  CMP(cls_reg, input_exp_size - 1);
  B(CCFlags::CC_LO, write_fprf_and_ret);  // Branch if input is normal

  // exp == EXP_MASK || (exp == 0 && frac != 0)
  FixupBranch nan_or_inf = TBNZ(input_reg, input_size - 2);

  // exp == 0 && frac != 0
  ORR(fprf_reg, fprf_reg, LogicalImm(Common::PPC_FPCLASS_PD & ~output_sign_mask, GPRSize::B32));
  B(write_fprf_and_ret);

  // exp == EXP_MASK
  SetJumpTarget(nan_or_inf);
  MOVI2R(ARM64Reg::W2, Common::PPC_FPCLASS_QNAN);
  ORR(ARM64Reg::W1, fprf_reg,
      LogicalImm(Common::PPC_FPCLASS_PINF & ~output_sign_mask, GPRSize::B32));
  TST(input_reg, LogicalImm(input_frac_mask, single ? GPRSize::B32 : GPRSize::B64));
  CSEL(fprf_reg, ARM64Reg::W1, ARM64Reg::W2, CCFlags::CC_EQ);
  B(write_fprf_and_ret);
}
