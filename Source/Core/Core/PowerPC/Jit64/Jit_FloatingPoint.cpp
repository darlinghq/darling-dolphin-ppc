// Copyright 2008 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/Jit64/Jit.h"

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <span>

#include "Common/Assert.h"
#include "Common/CPUDetect.h"
#include "Common/CommonTypes.h"
#include "Common/MsgHandler.h"
#include "Common/SmallVector.h"
#include "Common/x64Emitter.h"
#include "Core/PowerPC/CPUContext.h"
#include "Core/PowerPC/Interpreter/Interpreter.h"
#include "Core/PowerPC/Jit64/RegCache/JitRegCache.h"
#include "Core/PowerPC/Jit64Common/Jit64PowerPCState.h"
#include "Core/PowerPC/JitCommon/FPArithWindow.h"
#include "Core/PowerPC/PPCAnalyst.h"

using namespace Gen;

alignas(16) static const u64 psSignBits[2] = {0x8000000000000000ULL, 0x0000000000000000ULL};
alignas(16) static const u64 psSignBits2[2] = {0x8000000000000000ULL, 0x8000000000000000ULL};
alignas(16) static const u32 psSingleSignBit[4] = {0x80000000, 0, 0, 0};
alignas(16) static const u64 psAbsMask[2] = {0x7FFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
alignas(16) static const u64 psAbsMask2[2] = {0x7FFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL};

// We can avoid calculating FPRF if it's not needed; every float operation resets it, so
// if it's going to be clobbered in a future instruction before being read, we can just
// not calculate it.
void Jit64::SetFPRFIfNeeded(const OpArg& input, bool single)
{
  // As far as we know, the games that use this flag only need FPRF for fmul and fmadd, but
  // FPRF is fast enough in JIT that we might as well just enable it for every float instruction
  // if the FPRF flag is set.
  if (!m_fprf)
    return;

  std::optional<FixupBranch> skip;
  if (!js.op->wantsFPRF)
  {
    // A later FL_SET_FPRF op preserves FPRF when VE=1 or ZE=1 traps an exception.
    FlushCarry();
    TEST(32, PPCSTATE(fpscr), Imm32(FPSCR_VE | FPSCR_ZE));
    skip = J_CC(CC_Z, Jump::Near);
  }

  X64Reg xmm = XMM0;
  if (input.IsSimpleReg())
    xmm = input.GetSimpleReg();
  else
    MOVSD(xmm, input);

  SetFPRF(xmm, single);
  MOV(64, PPCSTATE(fprf_lazy), Imm32(0xFFFFFFFF));

  if (skip)
    SetJumpTarget(*skip);
}

// FPRF is the class of the double in `value`, which is zero or normal (PowerPCState::fprf_lazy)
void Jit64::SetFPRFLazy(X64Reg value)
{
  if (m_fprf)
    MOVSD(PPCSTATE(fprf_lazy), value);
}

// Before an instruction that reads FPRF or writes part of it. Clobbers RSCRATCH, XMM0 and flags.
void Jit64::EmitMaterializeFPRF()
{
  if (!m_fprf)
    return;
  FlushCarry();
  CMP(64, PPCSTATE(fprf_lazy), Imm8(0xFF));
  FixupBranch lazy = J_CC(CC_NE, Jump::Near);
  const u8* const back = GetCodePtr();
  SwitchToFarCode();
  SetJumpTarget(lazy);
  MOVSD(XMM0, PPCSTATE(fprf_lazy));
  SetFPRF(XMM0, false);
  MOV(64, PPCSTATE(fprf_lazy), Imm32(0xFFFFFFFF));
  JMP(back, true);
  SwitchToNearCode();
}

// FI and FR are nearly always clear already: FPSCR is written only when they are not
void Jit64::ClearFIFR()
{
  TEST(32, PPCSTATE(fpscr), Imm32(0x00060000u));
  FixupBranch set = J_CC(CC_NZ, Jump::Near);
  const u8* const back = GetCodePtr();
  SwitchToFarCode();
  SetJumpTarget(set);
  AND(32, PPCSTATE(fpscr), Imm32(~0x00060000u));
  JMP(back, true);
  SwitchToNearCode();
}

void Jit64::FinalizeDoubleResult(X64Reg output, const OpArg& input)
{
  if (!input.IsSimpleReg(output))
    MOVSD(output, input);

  SetFPRFLazy(output);
}

// After a double add, sub, mul or fused op, whose result is in XMM0. As the interpreter does
// (CheckOverUnderflow), the result alone says whether it can have overflowed or underflowed: one
// with an exponent field of 2 to 0x7FD cannot, and is no NaN or infinity, so no operand was either.
// Anything else goes to the cold path, except a zero that is exact.
void Jit64::EmitDoubleResultGuard(const u8* cold_entry, bool operands_cancel,
                                  std::span<const OpArg> zero_operands)
{
  MOVQ_xmm(R(RSCRATCH), XMM0);
  SHR(64, R(RSCRATCH), Imm8(32));
  // The high word shifted left by one: the exponent field is in bits 21 to 31
  LEA(32, RSCRATCH, MComplex(RSCRATCH, RSCRATCH, SCALE_1, -(2 << 21)));
  CMP(32, R(RSCRATCH), Imm32(0x7FCu << 21));
  FixupBranch unusual = J_CC(CC_AE, Jump::Near);
  const u8* const back = GetCodePtr();
  SwitchToFarCode();
  SetJumpTarget(unusual);
  MOVQ_xmm(R(RSCRATCH), XMM0);
  SHL(64, R(RSCRATCH), Imm8(1));
  J_CC(CC_NZ, cold_entry);
  EmitZeroResultGuard(cold_entry, operands_cancel, zero_operands);
  JMP(back, true);
  SwitchToNearCode();
}

void Jit64::EmitDoubleFiniteGuard(const OpArg& rx, bool nonzero,
                                  Common::SmallVector<FixupBranch, 4>& cold_fixups,
                                  bool load_threshold)
{
  if (load_threshold)
    MOV(64, R(RSCRATCH2), Imm64(0xFFE0000000000000ULL));

  if (rx.IsSimpleReg())
    MOVQ_xmm(R(RSCRATCH), rx.GetSimpleReg());
  else
    MOV(64, R(RSCRATCH), rx);

  SHL(64, R(RSCRATCH), Imm8(1));
  CMP(64, R(RSCRATCH), R(RSCRATCH2));
  cold_fixups.push_back(J_CC(CC_AE, Jump::Near));
  if (nonzero)
  {
    // A zero or denormal exponent: under FPSCR.NI=1 the host (DAZ) reads a denormal as zero too
    SHR(64, R(RSCRATCH), Imm8(53));
    cold_fixups.push_back(J_CC(CC_Z, Jump::Near));
  }
}

const u8* Jit64::EmitDoubleColdFallback(UGeckoInstruction inst,
                                        std::span<const FixupBranch> cold_fixups)
{
  SwitchToFarCode();
  const u8* entry = GetCodePtr();
  for (const FixupBranch& fixup : cold_fixups)
    SetJumpTarget(fixup);

  RCForkGuard gpr_guard = gpr.Fork();
  RCForkGuard fpr_guard = fpr.Fork();

  gpr.Flush(BitSet32(0xFFFFFFFF), RegCache::FlushMode::Full,
            RegCache::IgnoreDiscardedRegisters::Yes);
  fpr.Flush(BitSet32(0xFFFFFFFF), RegCache::FlushMode::Full,
            RegCache::IgnoreDiscardedRegisters::Yes);

  MOV(32, PPCSTATE(pc), Imm32(js.compilerPC));
  MOV(32, PPCSTATE(npc), Imm32(js.compilerPC + 4));

  Interpreter::Instruction instr = Interpreter::GetInterpreterOp(inst);
  ABI_PushRegistersAndAdjustStack({}, 0);
  ABI_CallFunctionPC(instr, &m_context.GetInterpreter(), inst.hex);
  ABI_PopRegistersAndAdjustStack({}, 0);

  CMP(32, PPCSTATE(Exceptions), Imm32(0));
  FixupBranch no_exception = J_CC(CC_Z);
  MOV(32, PPCSTATE(pc), Imm32(js.compilerPC));
  WriteExceptionExit();

  SetJumpTarget(no_exception);
  WriteExit(js.compilerPC + 4);

  SwitchToNearCode();
  return entry;
}

// Non-negative finite inputs pass, and so does -0.0; everything else goes to the cold path.
void Jit64::EmitSqrtInputGuard(const OpArg& rb, Common::SmallVector<FixupBranch, 4>& cold_fixups)
{
  if (rb.IsSimpleReg())
    MOVQ_xmm(R(RSCRATCH), rb.GetSimpleReg());
  else
    MOV(64, R(RSCRATCH), rb);
  MOV(64, R(RSCRATCH2), Imm64(0x7FF0000000000000ULL));
  CMP(64, R(RSCRATCH), R(RSCRATCH2));
  FixupBranch non_neg_finite = J_CC(CC_B);
  SHL(64, R(RSCRATCH), Imm8(1));
  cold_fixups.push_back(J_CC(CC_NZ, Jump::Near));
  SetJumpTarget(non_neg_finite);
}

// Falls back unless the operand is in the exponent window of FPArithWindow.h, or is zero when that
// is allowed (a zero operand makes the result exact).
void Jit64::EmitDoubleRangeGuard(const OpArg& rx, bool zero_ok, JitCommon::FPArithWindow window,
                                 Common::SmallVector<FixupBranch, 4>& cold_fixups)
{
  if (rx.IsSimpleReg())
    MOVQ_xmm(R(RSCRATCH), rx.GetSimpleReg());
  else
    MOV(64, R(RSCRATCH), rx);
  SHL(64, R(RSCRATCH), Imm8(1));
  std::optional<FixupBranch> zero;
  if (zero_ok)
    zero = J_CC(CC_Z, Jump::Near);
  SHR(64, R(RSCRATCH), Imm8(53));
  SUB(32, R(RSCRATCH), Imm32(window.lo));
  CMP(32, R(RSCRATCH), Imm32(window.hi - window.lo + 1));
  cold_fixups.push_back(J_CC(CC_AE, Jump::Near));
  if (zero)
    SetJumpTarget(*zero);
}

// Falls back unless the zero result is exact: operands that cancel (add, sub; any other zero sum is
// an NI flush) or one of the operands is zero (mul, div, fma).
void Jit64::EmitZeroResultGuard(const u8* cold_entry, bool operands_cancel,
                                std::span<const OpArg> zero_operands)
{
  Common::SmallVector<FixupBranch, 3> exact;
  const auto load_shifted = [&](X64Reg reg, const OpArg& operand) {
    if (operand.IsSimpleReg())
      MOVQ_xmm(R(reg), operand.GetSimpleReg());
    else
      MOV(64, R(reg), operand);
    SHL(64, R(reg), Imm8(1));
  };
  if (operands_cancel)
  {
    load_shifted(RSCRATCH, zero_operands[0]);
    load_shifted(RSCRATCH2, zero_operands[1]);
    CMP(64, R(RSCRATCH), R(RSCRATCH2));
    exact.push_back(J_CC(CC_E, Jump::Near));
  }
  else
  {
    for (const OpArg& operand : zero_operands)
    {
      load_shifted(RSCRATCH, operand);
      exact.push_back(J_CC(CC_Z, Jump::Near));
    }
  }
  JMP(cold_entry, true);
  for (const FixupBranch& fixup : exact)
    SetJumpTarget(fixup);
}

// fadd, fsub, fmul and fdiv. The interpreter, which sets OX and UX, runs those whose result may
// have overflowed or underflowed: for fdiv, operands outside the exponent window of
// FPArithWindow.h.
void Jit64::fp_arith_double(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITFloatingPointOff);
  FALLBACK_IF(inst.Rc);
  FALLBACK_IF(jo.fp_exceptions || (jo.div_by_zero_exceptions && inst.SUBOP5 == 18));

  const u32 op5 = inst.SUBOP5;
  const int a = inst.FA;
  const int d = inst.FD;
  const int arg2 = op5 == 25 ? inst.FC : inst.FB;

  FlushCarry();
  Common::SmallVector<FixupBranch, 4> cold_fixups;
  {
    RCOpArg Ra_guard = fpr.Use(a, RCMode::Read);
    RCOpArg Rarg2_guard = fpr.Use(arg2, RCMode::Read);
    RegCache::Realize(Ra_guard, Rarg2_guard);
    if (op5 == 18)
    {
      const JitCommon::FPArithWindow window = JitCommon::GetFPArithWindow(op5);
      // A zero divisor is for the interpreter, as is a denormal one (zero under NI=1)
      EmitDoubleRangeGuard(Ra_guard, true, window, cold_fixups);
      EmitDoubleRangeGuard(Rarg2_guard, false, window, cold_fixups);
    }
  }
  const u8* const cold_entry = EmitDoubleColdFallback(inst, cold_fixups);

  {
    RCOpArg Ra = fpr.Use(a, RCMode::Read);
    RCOpArg Rarg2 = fpr.Use(arg2, RCMode::Read);
    RegCache::Realize(Ra, Rarg2);

    if (Ra.IsSimpleReg())
      MOVAPD(XMM0, Ra);
    else
      MOVSD(XMM0, Ra);
    switch (op5)
    {
    case 18:
      DIVSD(XMM0, Rarg2);
      break;
    case 20:
      SUBSD(XMM0, Rarg2);
      break;
    case 21:
      ADDSD(XMM0, Rarg2);
      break;
    default:
      MULSD(XMM0, Rarg2);
      break;
    }
    if (op5 != 18)
    {
      const std::array<OpArg, 2> zero_operands{Ra, Rarg2};
      EmitDoubleResultGuard(cold_entry, op5 == 20 || op5 == 21, zero_operands);
    }
  }

  RCX64Reg Rd = fpr.Bind(d, RCMode::ReadWrite);
  RegCache::Realize(Rd);

  // Interpreter::fmulx clears FI and FR
  if (op5 == 25)
    ClearFIFR();
  FinalizeDoubleResult(Rd, R(XMM0));
}

// fmadd, fmsub, fnmadd and fnmsub, checked as fp_arith_double does.
void Jit64::fmadd_double(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITFloatingPointOff);
  FALLBACK_IF(inst.Rc);
  FALLBACK_IF(jo.fp_exceptions);
  FALLBACK_IF(!cpu_info.bFMA);

  const int a = inst.FA;
  const int b = inst.FB;
  const int c = inst.FC;
  const int d = inst.FD;
  const bool subtract = inst.SUBOP5 == 28 || inst.SUBOP5 == 30;  // msub, nmsub
  const bool negate = inst.SUBOP5 == 30 || inst.SUBOP5 == 31;    // nmsub, nmadd

  FlushCarry();
  const u8* const cold_entry = EmitDoubleColdFallback(inst, {});

  {
    RCOpArg Ra = fpr.Use(a, RCMode::Read);
    RCOpArg Rb = fpr.Use(b, RCMode::Read);
    RCOpArg Rc = fpr.Use(c, RCMode::Read);
    RegCache::Realize(Ra, Rb, Rc);

    if (Rc.IsSimpleReg())
      MOVAPD(XMM0, Rc);
    else
      MOVSD(XMM0, Rc);
    if (Ra.IsSimpleReg())
      MOVAPD(XMM1, Ra);
    else
      MOVSD(XMM1, Ra);
    if (subtract)
      VFMSUB213SD(XMM0, XMM1, Rb);
    else
      VFMADD213SD(XMM0, XMM1, Rb);
    // The result is rounded before the negation, which cannot change its exponent
    if (negate)
      XORPD(XMM0, MConst(psSignBits));
    const std::array<OpArg, 2> zero_operands{Ra, Rc};
    EmitDoubleResultGuard(cold_entry, false, zero_operands);
  }

  RCX64Reg Rd = fpr.Bind(d, RCMode::ReadWrite);
  RegCache::Realize(Rd);
  FinalizeDoubleResult(Rd, R(XMM0));
}

void Jit64::fsqrtx(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITFloatingPointOff);
  FALLBACK_IF(inst.Rc);
  FALLBACK_IF(jo.fp_exceptions);

  const int b = inst.FB;
  const int d = inst.FD;

  FlushCarry();
  Common::SmallVector<FixupBranch, 4> cold_fixups;
  {
    RCOpArg Rb_guard = fpr.Use(b, RCMode::Read);
    RegCache::Realize(Rb_guard);
    EmitSqrtInputGuard(Rb_guard, cold_fixups);
  }
  EmitDoubleColdFallback(inst, cold_fixups);

  RCX64Reg Rd = fpr.Bind(d, RCMode::ReadWrite);
  RCOpArg Rb = fpr.Use(b, RCMode::Read);
  RegCache::Realize(Rd, Rb);

  if (cpu_info.bAVX)
    VSQRTSD(Rd, Rd, Rb);
  else
    SQRTSD(Rd, Rb);
  FinalizeDoubleResult(Rd, Rd);
}

// Single-precision arithmetic computes in double and rounds once to single, as the interpreter
// does. The cold path takes inputs that are not finite (checked before the result where they could
// give a finite one: a divisor, a square root's operand and frC), results that are not zero or
// comfortably inside the normal single range (overflow, underflow, NI flushing, NaN, hence also x/0
// and 0/0), and fused results on a double-rounding tie, which the interpreter corrects with an
// error-free transformation.
void Jit64::fp_arith_single(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITFloatingPointOff);
  FALLBACK_IF(inst.Rc);
  FALLBACK_IF(jo.fp_exceptions || (jo.div_by_zero_exceptions && inst.SUBOP5 == 18));

  const u32 op5 = inst.SUBOP5;
  const bool is_sqrt = op5 == 22;
  const bool use_a = !is_sqrt;
  const bool use_b = op5 != 25;
  const bool use_c = op5 >= 25;
  const bool fma = op5 >= 28;
  FALLBACK_IF(fma && !cpu_info.bFMA);

  const int a = inst.FA;
  const int b = inst.FB;
  const int c = inst.FC;
  const int d = inst.FD;

  FlushCarry();
  Common::SmallVector<FixupBranch, 4> cold_fixups;
  {
    RCOpArg Ra_guard = use_a ? fpr.Use(a, RCMode::Read) : RCOpArg();
    RCOpArg Rb_guard = use_b ? fpr.Use(b, RCMode::Read) : RCOpArg();
    RCOpArg Rc_guard = use_c ? fpr.Use(c, RCMode::Read) : RCOpArg();
    RegCache::Realize(Ra_guard, Rb_guard, Rc_guard);
    if (is_sqrt)
    {
      EmitSqrtInputGuard(Rb_guard, cold_fixups);
    }
    else if (op5 == 18)
    {
      // A zero or denormal dividend or divisor (zero under NI=1) is for the interpreter
      EmitDoubleFiniteGuard(Ra_guard, true, cold_fixups, true);
      if (b != a)
        EmitDoubleFiniteGuard(Rb_guard, true, cold_fixups, false);
    }
    // Any other NaN or infinity gives a NaN or infinity, which the check of the result finds (for
    // frC, see below)
    if (use_c)
    {
      // The interpreter rounds a denormal frC to 25 bits differently from the host sequence.
      if (Rc_guard.IsSimpleReg())
        MOVQ_xmm(R(RSCRATCH), Rc_guard.GetSimpleReg());
      else
        MOV(64, R(RSCRATCH), Rc_guard);
      LEA(64, RSCRATCH2, MComplex(RSCRATCH, RSCRATCH, SCALE_1, -1));
      SHR(64, R(RSCRATCH2), Imm8(53));
      cold_fixups.push_back(J_CC(CC_Z, Jump::Near));
    }
  }
  const u8* cold_entry = EmitDoubleColdFallback(inst, cold_fixups);

  {
    RCOpArg Ra = use_a ? fpr.Use(a, RCMode::Read) : RCOpArg();
    RCOpArg Rb = use_b ? fpr.Use(b, RCMode::Read) : RCOpArg();
    RCOpArg Rc = use_c ? fpr.Use(c, RCMode::Read) : RCOpArg();
    RegCache::Realize(Ra, Rb, Rc);

    const auto load_xmm1_a = [&] {
      if (Ra.IsSimpleReg())
        MOVAPD(XMM1, Ra);
      else
        MOVSD(XMM1, Ra);
    };

    if (use_c)
    {
      // frC is nearly always a single already, which rounding to 25 bits leaves as it is
      if (Rc.IsSimpleReg())
        MOVAPD(XMM0, Rc);
      else
        MOVSD(XMM0, Rc);
      MOVQ_xmm(R(RSCRATCH), XMM0);
      TEST(32, R(RSCRATCH), Imm32(0x0FFFFFFF));
      FixupBranch not_single = J_CC(CC_NZ, Jump::Near);
      const u8* const back = GetCodePtr();
      SwitchToFarCode();
      SetJumpTarget(not_single);
      // Rounding a NaN to 25 bits can carry out of it and make a number: a frC that is not finite
      // is for the interpreter. One that rounding changes comes this way.
      SHR(64, R(RSCRATCH), Imm8(32));
      ADD(32, R(RSCRATCH), R(RSCRATCH));
      CMP(32, R(RSCRATCH), Imm32(0xFFE00000u));
      J_CC(CC_AE, cold_entry);
      Force25BitPrecision(XMM0, R(XMM0), XMM1);
      JMP(back, true);
      SwitchToNearCode();
    }
    else if (!is_sqrt)
    {
      if (Ra.IsSimpleReg())
        MOVAPD(XMM0, Ra);
      else
        MOVSD(XMM0, Ra);
    }

    switch (op5)
    {
    case 18:
      DIVSD(XMM0, Rb);
      break;
    case 20:
      SUBSD(XMM0, Rb);
      break;
    case 21:
      ADDSD(XMM0, Rb);
      break;
    case 22:
      SQRTSD(XMM0, Rb);
      break;
    case 25:
      MULSD(XMM0, Ra);
      break;
    case 28:
    case 30:
      load_xmm1_a();
      VFMSUB213SD(XMM0, XMM1, Rb);
      break;
    default:
      load_xmm1_a();
      VFMADD213SD(XMM0, XMM1, Rb);
      break;
    }

    MOVQ_xmm(R(RSCRATCH), XMM0);
    if (fma)
    {
      MOV(32, R(RSCRATCH2), R(RSCRATCH));
      AND(32, R(RSCRATCH2), Imm32(0x1FFFFFFF));
      CMP(32, R(RSCRATCH2), Imm32(0x10000000));
      J_CC(CC_E, cold_entry);
    }
    // Native results are zero, and exact, or at least 2^-125 and below 2^127: 2^-126 itself can
    // be a tiny result that rounded up (UX). The high word shifted left by one has the exponent
    // field in bits 21 to 31; the few results from 2^-126 to 2^-125 run in the interpreter as well.
    SHR(64, R(RSCRATCH), Imm8(32));
    LEA(32, RSCRATCH, MComplex(RSCRATCH, RSCRATCH, SCALE_1, -((1023 - 125) << 21)));
    CMP(32, R(RSCRATCH), Imm32(252u << 21));
    FixupBranch unusual = J_CC(CC_AE, Jump::Near);
    const u8* const back = GetCodePtr();
    SwitchToFarCode();
    SetJumpTarget(unusual);
    MOVQ_xmm(R(RSCRATCH), XMM0);
    SHL(64, R(RSCRATCH), Imm8(1));
    J_CC(CC_NZ, cold_entry);
    if (!is_sqrt)
    {
      const std::array<OpArg, 2> zero_operands{Ra, use_c ? Rc : Rb};
      EmitZeroResultGuard(cold_entry, op5 == 20 || op5 == 21,
                          std::span(zero_operands).first(op5 == 18 ? 1 : 2));
    }
    JMP(back, true);
    SwitchToNearCode();
  }

  // Bind after the last jump to cold_entry: Bind can evict a dirty register, and the cold path
  // stores the FPR state forked before it.
  RCX64Reg Rd = fpr.Bind(d, RCMode::Write);
  RegCache::Realize(Rd);

  // Interpreter::fmulsx clears FI and FR; fmaddsx also sets FI when rounding to single changed
  // the value.
  if (op5 == 25 || op5 == 29)
    ClearFIFR();

  CVTSD2SS(Rd, R(XMM0));
  if (op5 == 29)
  {
    CVTSS2SD(XMM1, R(Rd));
    UCOMISD(XMM0, R(XMM1));
    FixupBranch exact = J_CC(CC_E);
    OR(32, PPCSTATE(fpscr), Imm32(0x00020000));
    SetJumpTarget(exact);
  }
  if (op5 >= 30)
    XORPS(Rd, MConst(psSingleSignBit));
  CVTSS2SD(Rd, R(Rd));
  MOVDDUP(Rd, R(Rd));
  // A zero or normal single is a double of the same class
  SetFPRFLazy(Rd);
}

void Jit64::fsign(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITFloatingPointOff);
  FALLBACK_IF(inst.Rc);

  int d = inst.FD;
  int b = inst.FB;
  bool packed = inst.OPCD == 4;

  RCOpArg src = fpr.Use(b, RCMode::Read);
  RCX64Reg Rd = fpr.Bind(d, RCMode::Write);
  RegCache::Realize(src, Rd);

  switch (inst.SUBOP10)
  {
  case 40:  // neg
    avx_op(&XEmitter::VXORPD, &XEmitter::XORPD, Rd, src, MConst(packed ? psSignBits2 : psSignBits),
           packed);
    break;
  case 136:  // nabs
    avx_op(&XEmitter::VORPD, &XEmitter::ORPD, Rd, src, MConst(packed ? psSignBits2 : psSignBits),
           packed);
    break;
  case 264:  // abs
    avx_op(&XEmitter::VANDPD, &XEmitter::ANDPD, Rd, src, MConst(packed ? psAbsMask2 : psAbsMask),
           packed);
    break;
  default:
    PanicAlertFmt("fsign bleh");
    break;
  }
}

void Jit64::fselx(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITFloatingPointOff);
  FALLBACK_IF(inst.Rc);

  int d = inst.FD;
  int a = inst.FA;
  int b = inst.FB;
  int c = inst.FC;

  bool packed = inst.OPCD == 4;  // ps_sel

  RCOpArg Ra = fpr.Use(a, RCMode::Read);
  RCOpArg Rb = fpr.Use(b, RCMode::Read);
  RCOpArg Rc = fpr.Use(c, RCMode::Read);
  RCX64Reg Rd = fpr.Bind(d, packed ? RCMode::Write : RCMode::ReadWrite);
  RegCache::Realize(Ra, Rb, Rc, Rd);

  XORPD(XMM0, R(XMM0));
  // This condition is very tricky; there's only one right way to handle both the case of
  // negative/positive zero and NaN properly.
  // (a >= -0.0 ? c : b) transforms into (0 > a ? b : c), hence the NLE.
  if (packed)
    CMPPD(XMM0, Ra, CMP_NLE);
  else
    CMPSD(XMM0, Ra, CMP_NLE);

  if (cpu_info.bAVX)
  {
    // Prefer BLENDVPD over VBLENDVPD if the latter doesn't save any
    // instructions.
    //
    // VBLENDVPD allows separate source and destination registers, which can
    // eliminate a MOVAPD/MOVSD. However, on Intel since Skylake, VBLENDVPD
    // takes additional uops to execute compared to BLENDVPD (according to
    // https://uops.info). On AMD and older Intel microarchitectures there is no
    // difference.
    if (d == c)
    {
      BLENDVPD(Rd, Rb);
      return;
    }

    X64Reg src1 = XMM1;
    if (Rc.IsSimpleReg())
    {
      src1 = Rc.GetSimpleReg();
    }
    else
    {
      MOVAPD(XMM1, Rc);
    }

    if (packed)
    {
      VBLENDVPD(Rd, src1, Rb, XMM0);
      return;
    }

    VBLENDVPD(XMM1, src1, Rb, XMM0);
  }
  else if (cpu_info.bSSE4_1)
  {
    if (d == c)
    {
      BLENDVPD(Rd, Rb);
      return;
    }

    MOVAPD(XMM1, Rc);
    BLENDVPD(XMM1, Rb);
  }
  else
  {
    MOVAPD(XMM1, R(XMM0));
    ANDPD(XMM0, Rb);
    ANDNPD(XMM1, Rc);
    ORPD(XMM1, R(XMM0));
  }

  if (packed)
    MOVAPD(Rd, R(XMM1));
  else
    MOVSD(Rd, R(XMM1));
}

void Jit64::fmrx(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITFloatingPointOff);
  FALLBACK_IF(inst.Rc);

  int d = inst.FD;
  int b = inst.FB;

  if (d == b)
    return;

  RCOpArg Rd = fpr.Use(d, RCMode::Write);
  RegCache::Realize(Rd);
  if (Rd.IsSimpleReg())
  {
    RCOpArg Rb = fpr.Use(b, RCMode::Read);
    RegCache::Realize(Rb);
    // We have to use MOVLPD if b isn't loaded because "MOVSD reg, mem" sets the upper bits (64+)
    // to zero and we don't want that.
    if (!Rb.IsSimpleReg())
      MOVLPD(Rd.GetSimpleReg(), Rb);
    else
      MOVSD(Rd, Rb.GetSimpleReg());
  }
  else
  {
    RCOpArg Rb = fpr.Bind(b, RCMode::Read);
    RegCache::Realize(Rb);
    MOVSD(Rd, Rb.GetSimpleReg());
  }
}

// Guarded fast path for fcmpu and fcmpo: a NaN operand (which sets VXSNAN or VXVC in the
// interpreter) leaves through the interpreter before CR or FPSCR is touched. Without a NaN neither
// instruction raises anything, so the result is only the CR field and FPSCR.FPCC.
void Jit64::FloatCompare(UGeckoInstruction inst)
{
  int a = inst.FA;
  int b = inst.FB;
  u32 crf = inst.CRFD;
  int output[4] = {PowerPC::CR_SO, PowerPC::CR_EQ, PowerPC::CR_GT, PowerPC::CR_LT};

  // Merge neighboring fcmp and cror (the primary use of cror). The interpreter fallback then runs
  // only the fcmp and resumes at the cror.
  UGeckoInstruction next = js.op[1].inst;
  if (analyzer.HasOption(PPCAnalyst::PPCAnalyzer::OPTION_CROR_MERGE) &&
      CanMergeNextInstructions(1) && next.OPCD == 19 && next.SUBOP10 == 449 &&
      static_cast<u32>(next.CRBA >> 2) == crf && static_cast<u32>(next.CRBB >> 2) == crf &&
      static_cast<u32>(next.CRBD >> 2) == crf)
  {
    js.skipInstructions = 1;
    js.downcountAmount++;
    int dst = 3 - (next.CRBD & 3);
    output[3 - (next.CRBD & 3)] &= ~(1 << dst);
    output[3 - (next.CRBA & 3)] |= 1 << dst;
    output[3 - (next.CRBB & 3)] |= 1 << dst;
  }

  FlushCarry();

  Common::SmallVector<FixupBranch, 4> cold_fixups;
  FixupBranch pLesser, pGreater;
  {
    RCOpArg Ra = fpr.Use(a, RCMode::Read);
    RCX64Reg Rb = fpr.Bind(b, RCMode::Read);
    RegCache::Realize(Ra, Rb);

    UCOMISD(Rb, Ra);
    cold_fixups.push_back(J_CC(CC_P, Jump::Near));
    if (a != b)
    {
      // if B > A, goto Lesser's jump target
      pLesser = J_CC(CC_A);
      // if B < A, goto Greater's jump target
      pGreater = J_CC(CC_B);
    }
  }
  EmitDoubleColdFallback(inst, cold_fixups);

  const auto set_result = [&](int cr_bit, int cr_flag) {
    MOV(64, R(RSCRATCH),
        Imm64(PowerPC::ConditionRegister::PPCToInternal(output[cr_bit])));
    MOV(32, R(RSCRATCH2), Imm32(cr_flag << FPRF_SHIFT));
  };

  set_result(PowerPC::CR_EQ_BIT, PowerPC::CR_EQ);
  if (a != b)
  {
    FixupBranch continue1 = J();

    SetJumpTarget(pGreater);
    set_result(PowerPC::CR_GT_BIT, PowerPC::CR_GT);
    FixupBranch continue2 = J();

    SetJumpTarget(pLesser);
    set_result(PowerPC::CR_LT_BIT, PowerPC::CR_LT);

    SetJumpTarget(continue1);
    SetJumpTarget(continue2);
  }

  MOV(64, PPCSTATE_CR(crf), R(RSCRATCH));

  if (!m_fprf)
    return;

  std::optional<FixupBranch> skip_fprf;
  if (!js.op->wantsFPRF)
  {
    // A later FL_SET_FPRF op preserves FPRF when VE=1 or ZE=1 suppresses its write.
    TEST(32, PPCSTATE(fpscr), Imm32(FPSCR_VE | FPSCR_ZE));
    skip_fprf = J_CC(CC_Z, Jump::Near);
  }
  // The compare keeps FPRF's class bit
  EmitMaterializeFPRF();
  AND(32, PPCSTATE(fpscr), Imm32(~FPCC_MASK));
  OR(32, PPCSTATE(fpscr), R(RSCRATCH2));
  if (skip_fprf)
    SetJumpTarget(*skip_fprf);
}

void Jit64::fcmpX(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITFloatingPointOff);
  FALLBACK_IF(jo.fp_exceptions);

  FloatCompare(inst);
}

// Falls back, before any state changes, unless the double in rx is zero or has an exponent field of
// at least first_exponent and a magnitude (bits << 1) below exclusive_limit. NaN, Inf, denormal and
// out-of-range operands raise or flush things the native paths do not model.
void Jit64::EmitConversionGuard(const OpArg& rx, u64 first_exponent, u64 exclusive_limit,
                                Common::SmallVector<FixupBranch, 4>& cold_fixups)
{
  if (rx.IsSimpleReg())
    MOVQ_xmm(R(RSCRATCH), rx.GetSimpleReg());
  else
    MOV(64, R(RSCRATCH), rx);

  ADD(64, R(RSCRATCH), R(RSCRATCH));
  FixupBranch zero = J_CC(CC_Z);
  MOV(64, R(RSCRATCH2), Imm64(first_exponent << 53));
  SUB(64, R(RSCRATCH), R(RSCRATCH2));
  MOV(64, R(RSCRATCH2), Imm64(exclusive_limit - (first_exponent << 53)));
  CMP(64, R(RSCRATCH), R(RSCRATCH2));
  cold_fixups.push_back(J_CC(CC_AE, Jump::Near));
  SetJumpTarget(zero);
}

// Sets FPSCR.FI/FR for a conversion whose result's magnitude is x_result (bits << 1, sign dropped)
// against the input's x_in, as the interpreter does: clear both if exact, otherwise FI=1,
// FR=|result| > |input|, XX=1, FX=1 if XX was clear, and recompute VX and FEX. MSR.FE0/FE1 are
// never set in user mode, so no program exception can follow. Clobbers all three registers.
void Jit64::EmitUpdateFIFR(X64Reg x_result, X64Reg x_in, X64Reg fpscr)
{
  constexpr u32 fpscr_fi = 1U << 17;
  constexpr u32 fpscr_fr = 1U << 18;

  MOV(32, R(fpscr), PPCSTATE(fpscr));
  AND(32, R(fpscr), Imm32(~(fpscr_fi | fpscr_fr)));
  CMP(64, R(x_result), R(x_in));
  FixupBranch exact = J_CC(CC_E, Jump::Near);

  SETcc(CC_A, R(x_result));
  MOVZX(32, 8, x_result, R(x_result));
  SHL(32, R(x_result), Imm8(18));
  OR(32, R(fpscr), R(x_result));
  OR(32, R(fpscr), Imm32(fpscr_fi));
  BTS(32, R(fpscr), Imm8(31 - 6));
  FixupBranch xx_was_set = J_CC(CC_C, Jump::Near);
  OR(32, R(fpscr), Imm32(FPSCR_FX));
  SetJumpTarget(xx_was_set);
  UpdateFPExceptionSummary(fpscr, x_result, x_in);

  SetJumpTarget(exact);
  MOV(32, PPCSTATE(fpscr), R(fpscr));
}

// Guarded fast path for fctiw and fctiwz: zero and normal doubles of magnitude below 2^31 - 1, where
// the result is in range whatever the rounding mode. NaN, Inf, denormals and larger values fall back.
void Jit64::fctiwx(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITFloatingPointOff);
  FALLBACK_IF(inst.Rc);
  FALLBACK_IF(jo.fp_exceptions);

  int d = inst.FD;
  int b = inst.FB;

  FlushCarry();

  Common::SmallVector<FixupBranch, 4> cold_fixups;
  {
    RCOpArg Rb = fpr.Use(b, RCMode::Read);
    RegCache::Realize(Rb);
    EmitConversionGuard(Rb, 1, 0x41dfffffffc00000ULL << 1, cold_fixups);
  }
  EmitDoubleColdFallback(inst, cold_fixups);

  RCX64Reg scratch = gpr.Scratch();
  RCOpArg Rb = fpr.Use(b, RCMode::Read);
  RCX64Reg Rd = fpr.Bind(d, RCMode::ReadWrite);
  RegCache::Realize(scratch, Rb, Rd);
  const X64Reg value = scratch;

  // CVTSD2SI rounds in the host's mode, which tracks FPSCR.RN
  if (inst.SUBOP10 == 15)
    CVTTSD2SI(value, Rb);
  else
    CVTSD2SI(value, Rb);
  CVTSI2SD(XMM0, R(value));

  // The upper word is 0xfff80000, or 0xfff80001 when the integer is 0 and the input's sign is set
  if (Rb.IsSimpleReg())
    MOVQ_xmm(R(RSCRATCH), Rb.GetSimpleReg());
  else
    MOV(64, R(RSCRATCH), Rb);
  SHR(64, R(RSCRATCH), Imm8(63));
  XOR(32, R(RSCRATCH2), R(RSCRATCH2));
  TEST(32, R(value), R(value));
  SETcc(CC_Z, R(RSCRATCH2));
  AND(32, R(RSCRATCH2), R(RSCRATCH));
  SHL(64, R(RSCRATCH2), Imm8(32));
  OR(64, R(RSCRATCH2), R(value));
  MOV(64, R(RSCRATCH), Imm64(0xFFF8000000000000ULL));
  OR(64, R(RSCRATCH2), R(RSCRATCH));
  MOVQ_xmm(XMM1, R(RSCRATCH2));

  MOVQ_xmm(R(RSCRATCH), XMM0);
  ADD(64, R(RSCRATCH), R(RSCRATCH));
  if (Rb.IsSimpleReg())
    MOVQ_xmm(R(RSCRATCH2), Rb.GetSimpleReg());
  else
    MOV(64, R(RSCRATCH2), Rb);
  ADD(64, R(RSCRATCH2), R(RSCRATCH2));

  MOVSD(Rd, R(XMM1));
  EmitUpdateFIFR(RSCRATCH, RSCRATCH2, value);
}

// Guarded fast path for frsp: zero and finite doubles whose magnitude is from the smallest single
// normal up to below 2^127, so neither OX nor UX can be raised. A NaN, Inf, an operand below the
// smallest single normal (which NI=1 flushes, and which can raise UX) or one that can overflow
// (OX) falls back.
void Jit64::frspx(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITFloatingPointOff);
  FALLBACK_IF(inst.Rc);
  FALLBACK_IF(jo.fp_exceptions);
  int b = inst.FB;
  int d = inst.FD;

  FlushCarry();

  Common::SmallVector<FixupBranch, 4> cold_fixups;
  {
    RCOpArg Rb = fpr.Use(b, RCMode::Read);
    RegCache::Realize(Rb);
    EmitConversionGuard(Rb, 0x381, 0x47eULL << 53, cold_fixups);
  }
  EmitDoubleColdFallback(inst, cold_fixups);

  RCX64Reg scratch = gpr.Scratch();
  RCOpArg Rb = fpr.Use(b, RCMode::Read);
  RCX64Reg Rd = fpr.Bind(d, RCMode::Write);
  RegCache::Realize(scratch, Rb, Rd);

  CVTSD2SS(XMM0, Rb);
  CVTSS2SD(XMM1, R(XMM0));

  MOVQ_xmm(R(RSCRATCH), XMM1);
  ADD(64, R(RSCRATCH), R(RSCRATCH));
  if (Rb.IsSimpleReg())
    MOVQ_xmm(R(RSCRATCH2), Rb.GetSimpleReg());
  else
    MOV(64, R(RSCRATCH2), Rb);
  ADD(64, R(RSCRATCH2), R(RSCRATCH2));

  MOVDDUP(Rd, R(XMM1));
  EmitUpdateFIFR(RSCRATCH, RSCRATCH2, scratch);

  // The guard lets through zero and what rounds to a normal single
  SetFPRFLazy(XMM1);
}

void Jit64::frsqrtex(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITFloatingPointOff);
  FALLBACK_IF(inst.Rc);
  FALLBACK_IF(jo.fp_exceptions || jo.div_by_zero_exceptions);
  int b = inst.FB;
  int d = inst.FD;

  RCX64Reg scratch_guard = gpr.Scratch(RSCRATCH_EXTRA);
  RCOpArg Rb = fpr.Use(b, RCMode::Read);
  RCX64Reg Rd = fpr.Bind(d, RCMode::Write);
  RegCache::Realize(scratch_guard, Rb, Rd);

  MOVAPD(XMM0, Rb);
  CALL(asm_routines.frsqrte);
  MOVSD(Rd, R(XMM0));
  SetFPRFIfNeeded(R(XMM0), false);
}

void Jit64::fresx(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITFloatingPointOff);
  FALLBACK_IF(inst.Rc);
  FALLBACK_IF(jo.fp_exceptions || jo.div_by_zero_exceptions);
  int b = inst.FB;
  int d = inst.FD;

  RCX64Reg scratch_guard = gpr.Scratch(RSCRATCH_EXTRA);
  RCOpArg Rb = fpr.Use(b, RCMode::Read);
  RCX64Reg Rd = fpr.Bind(d, RCMode::Write);
  RegCache::Realize(scratch_guard, Rb, Rd);

  MOVAPD(XMM0, Rb);
  CALL(asm_routines.fres);
  MOVDDUP(Rd, R(XMM0));
  SetFPRFIfNeeded(R(XMM0), true);
}
