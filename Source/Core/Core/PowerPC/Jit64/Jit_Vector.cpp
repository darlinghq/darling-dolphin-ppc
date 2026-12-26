// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/Jit64/Jit.h"

#include <array>

#include "Common/CPUDetect.h"
#include "Common/x64Emitter.h"
#include "Core/PowerPC/Jit64Common/Jit64PowerPCState.h"
#include "Core/PowerPC/ConditionRegister.h"
#include "Core/PowerPC/VectorOpcodes.h"

using namespace Gen;

#define PPCSTATE_VR(i) MDisp(RPPCSTATE, PPCSTATE_OFF_ARRAY(vr, i))

namespace
{
alignas(16) constexpr std::array<u8, 16> s_low_nibble = {0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f,
                                                         0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f,
                                                         0x0f, 0x0f, 0x0f, 0x0f};
alignas(16) constexpr std::array<u8, 16> s_bit4 = {0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
                                                   0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
                                                   0x10, 0x10, 0x10, 0x10};
alignas(16) constexpr std::array<u8, 16> s_high_bit = {0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
                                                       0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
                                                       0x80, 0x80, 0x80, 0x80};
alignas(16) constexpr std::array<u16, 8> s_high_half = {0x8000, 0x8000, 0x8000, 0x8000,
                                                        0x8000, 0x8000, 0x8000, 0x8000};
alignas(16) constexpr std::array<u32, 4> s_high_word = {0x80000000, 0x80000000, 0x80000000,
                                                        0x80000000};
alignas(16) constexpr std::array<u32, 4> s_second_word_bit = {0x40000000, 0x40000000,
                                                              0x40000000, 0x40000000};
// All exceptions masked, round-to-nearest.  The second entry additionally enables DAZ and FTZ for
// VSCR[NJ].  Vector operations must not inherit either setting from the scalar FPSCR.
alignas(16) constexpr std::array<u32, 2> s_vector_mxcsr = {0x1f80, 0x9fc0};
consteval std::array<std::array<u8, 16>, 16> MakeLoadShiftTable(bool right)
{
  std::array<std::array<u8, 16>, 16> table{};
  for (size_t shift = 0; shift < 16; ++shift)
    for (size_t host_byte = 0; host_byte < 16; ++host_byte)
      table[shift][host_byte] =
          static_cast<u8>((right ? 31 - shift : shift + 15) - host_byte);
  return table;
}
alignas(16) constexpr auto s_lvsl = MakeLoadShiftTable(false);
alignas(16) constexpr auto s_lvsr = MakeLoadShiftTable(true);
}  // namespace

void Jit64::vector_op(UGeckoInstruction inst)
{
  INSTRUCTION_START;
  FALLBACK_IF(!m_ppc_state.has_altivec || !m_ppc_state.msr.VEC);

  const PowerPC::VectorOpInfo* const info = PowerPC::DecodeVectorOp(inst);
  FALLBACK_IF(info == nullptr);

  const u32 op = inst.hex & 0x7ff;
  const u32 d = inst.RD;
  const u32 a = inst.RA;
  const u32 b = inst.RB;

  if (info->form == PowerPC::VectorForm::X && (inst.SUBOP10 == 6 || inst.SUBOP10 == 38))
  {
    RCOpArg ra = a == 0 ? RCOpArg::Imm32(0) : gpr.Use(a, RCMode::Read);
    RCOpArg rb = gpr.Use(b, RCMode::Read);
    RegCache::Realize(ra, rb);
    MOV_sum(32, RSCRATCH, ra, rb);
    AND(32, R(RSCRATCH), Imm32(15));
    SHL(32, R(RSCRATCH), Imm8(4));
    MOV(64, R(RSCRATCH2), ImmPtr(inst.SUBOP10 == 6 ? s_lvsl.data() : s_lvsr.data()));
    MOVDQU(XMM0, MComplex(RSCRATCH2, RSCRATCH, SCALE_1, 0));
    MOVDQU(PPCSTATE_VR(d), XMM0);
    MOV(8, PPCSTATE(vector_used), Imm8(1));
    return;
  }

  if (info->form == PowerPC::VectorForm::X &&
      (inst.SUBOP10 == 103 || inst.SUBOP10 == 359 || inst.SUBOP10 == 231 ||
       inst.SUBOP10 == 487))
  {
    RCOpArg ra = a == 0 ? RCOpArg::Imm32(0) : gpr.Use(a, RCMode::Read);
    RCOpArg rb = gpr.Use(b, RCMode::Read);
    RegCache::Realize(ra, rb);
    MOV_sum(32, RSCRATCH2, ra, rb);
    AND(32, R(RSCRATCH2), Imm32(~15u));
    BitSet32 in_use = CallerSavedRegistersInUse();
    in_use[RSCRATCH2] = true;
    if (inst.SUBOP10 == 103 || inst.SUBOP10 == 359)
    {
      SafeLoadToReg(RSCRATCH, R(RSCRATCH2), 64, 0, in_use, false);
      MOVQ_xmm(XMM0, R(RSCRATCH));
      SafeLoadToReg(RSCRATCH, R(RSCRATCH2), 64, 8, in_use, false);
      MOVQ_xmm(XMM1, R(RSCRATCH));
      PUNPCKLQDQ(XMM1, R(XMM0));
      MOVDQU(PPCSTATE_VR(d), XMM1);
      MOV(8, PPCSTATE(vector_used), Imm8(1));
    }
    else
    {
      MOVDQU(XMM0, PPCSTATE_VR(d));
      MOVHLPS(XMM1, XMM0);
      MOVQ_xmm(R(RSCRATCH), XMM1);
      SafeWriteRegToReg(RSCRATCH, RSCRATCH2, 64, 0, in_use,
                        SAFE_LOADSTORE_CLOBBER_RSCRATCH_INSTEAD_OF_ADDR);
      MOVQ_xmm(R(RSCRATCH), XMM0);
      SafeWriteRegToReg(RSCRATCH, RSCRATCH2, 64, 8, in_use,
                        SAFE_LOADSTORE_CLOBBER_RSCRATCH_INSTEAD_OF_ADDR);
    }
    return;
  }

  RCX64Reg xmm2_guard;
  RCX64Reg xmm3_guard;
  RCX64Reg xmm4_guard;
  if (info->form == PowerPC::VectorForm::VA)
  {
    const u32 va_op = op & 0x3f;
    if (va_op == 42 || va_op == 43)
      xmm2_guard = fpr.Scratch(XMM2);
    if (va_op == 43)
    {
      xmm3_guard = fpr.Scratch(XMM3);
      xmm4_guard = fpr.Scratch(XMM4);
    }
  }

  // Vector registers intentionally remain memory-backed in this first implementation.  Loading
  // both inputs before storing the result also makes all source/destination aliases safe.
  MOVDQU(XMM0, PPCSTATE_VR(a));
  MOVDQU(XMM1, PPCSTATE_VR(b));

  if (info->form == PowerPC::VectorForm::VA)
  {
    const u32 va_op = op & 0x3f;
    if (va_op == 42)  // vsel
    {
      const u32 c = (inst.hex >> 6) & 31;
      MOVDQU(XMM2, PPCSTATE_VR(c));
      PAND(XMM1, R(XMM2));
      PANDN(XMM2, R(XMM0));
      POR(XMM1, R(XMM2));
      MOVDQA(XMM0, R(XMM1));
    }
    else if (va_op == 44)  // vsldoi
    {
      const u8 shift = static_cast<u8>((inst.hex >> 6) & 15);
      if (shift != 0)
      {
        PSLLDQ(XMM0, shift);
        PSRLDQ(XMM1, 16 - shift);
        POR(XMM0, R(XMM1));
      }
    }
    else if (va_op == 43 && cpu_info.bSSSE3)  // vperm
    {
      const u32 c = (inst.hex >> 6) & 31;
      MOVDQU(XMM2, PPCSTATE_VR(c));
      MOVDQA(XMM3, R(XMM2));
      PAND(XMM2, MConst(s_low_nibble));
      PXOR(XMM2, MConst(s_low_nibble));
      PAND(XMM3, MConst(s_bit4));
      PSLLW(XMM3, 3);

      MOVDQA(XMM4, R(XMM2));
      POR(XMM2, R(XMM3));
      PXOR(XMM3, MConst(s_high_bit));
      POR(XMM4, R(XMM3));
      PSHUFB(XMM0, R(XMM2));
      PSHUFB(XMM1, R(XMM4));
      POR(XMM0, R(XMM1));
    }
    else
    {
      FallBackToInterpreter(inst);
      return;
    }
    MOVDQU(PPCSTATE_VR(d), XMM0);
    MOV(8, PPCSTATE(vector_used), Imm8(1));
    return;
  }

  const bool record = info->form == PowerPC::VectorForm::VXR && (op & 0x400) != 0;
  const u32 decoded_op = record ? op & ~0x400u : op;
  bool comparison = false;
  bool bounds_comparison = false;
  const bool float_comparison =
      decoded_op == 198 || decoded_op == 454 || decoded_op == 710 || decoded_op == 966;
  if (float_comparison)
  {
    MOV(32, R(RSCRATCH), PPCSTATE(vscr));
    SHR(32, R(RSCRATCH), Imm8(16));
    AND(32, R(RSCRATCH), Imm8(1));
    MOV(64, R(RSCRATCH2), ImmPtr(s_vector_mxcsr.data()));
    LDMXCSR(MComplex(RSCRATCH2, RSCRATCH, SCALE_4, 0));
  }
  switch (decoded_op)
  {
  case 0: PADDB(XMM0, R(XMM1)); break;       // vaddubm
  case 64: PADDW(XMM0, R(XMM1)); break;      // vadduhm
  case 128: PADDD(XMM0, R(XMM1)); break;     // vadduwm
  case 1024: PSUBB(XMM0, R(XMM1)); break;    // vsububm
  case 1088: PSUBW(XMM0, R(XMM1)); break;    // vsubuhm
  case 1152: PSUBD(XMM0, R(XMM1)); break;    // vsubuwm

  case 1028: PAND(XMM0, R(XMM1)); break;     // vand
  case 1092:                                  // vandc
    PANDN(XMM1, R(XMM0));
    MOVDQA(XMM0, R(XMM1));
    break;
  case 1156: POR(XMM0, R(XMM1)); break;      // vor
  case 1220: PXOR(XMM0, R(XMM1)); break;     // vxor
  case 1284:                                  // vnor
    POR(XMM0, R(XMM1));
    PCMPEQD(XMM1, R(XMM1));
    PXOR(XMM0, R(XMM1));
    break;

  case 6:                                     // vcmpequb
    PCMPEQB(XMM0, R(XMM1));
    comparison = true;
    break;
  case 70:                                    // vcmpequh
    PCMPEQW(XMM0, R(XMM1));
    comparison = true;
    break;
  case 134:                                   // vcmpequw
    PCMPEQD(XMM0, R(XMM1));
    comparison = true;
    break;
  case 518:                                   // vcmpgtub
  case 582:                                   // vcmpgtuh
  case 646:                                   // vcmpgtuw
  {
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    if (decoded_op == 518)
      MOVDQA(XMM2, MConst(s_high_bit));
    else if (decoded_op == 582)
      MOVDQA(XMM2, MConst(s_high_half));
    else
      MOVDQA(XMM2, MConst(s_high_word));
    PXOR(XMM0, R(XMM2));
    PXOR(XMM1, R(XMM2));
    if (decoded_op == 518)
      PCMPGTB(XMM0, R(XMM1));
    else if (decoded_op == 582)
      PCMPGTW(XMM0, R(XMM1));
    else
      PCMPGTD(XMM0, R(XMM1));
    comparison = true;
    break;
  }
  case 774:                                   // vcmpgtsb
    PCMPGTB(XMM0, R(XMM1));
    comparison = true;
    break;
  case 838:                                   // vcmpgtsh
    PCMPGTW(XMM0, R(XMM1));
    comparison = true;
    break;
  case 902:                                   // vcmpgtsw
    PCMPGTD(XMM0, R(XMM1));
    comparison = true;
    break;

  case 198:                                   // vcmpeqfp
    CMPPS(XMM0, R(XMM1), CMP_EQ);
    comparison = true;
    break;
  case 454:                                   // vcmpgefp
    CMPPS(XMM1, R(XMM0), CMP_LE);
    MOVDQA(XMM0, R(XMM1));
    comparison = true;
    break;
  case 710:                                   // vcmpgtfp
    CMPPS(XMM1, R(XMM0), CMP_LT);
    MOVDQA(XMM0, R(XMM1));
    comparison = true;
    break;
  case 966:                                   // vcmpbfp
  {
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    RCX64Reg xmm3_guard = fpr.Scratch(XMM3);
    MOVDQA(XMM2, R(XMM0));
    CMPPS(XMM2, R(XMM1), CMP_NLE);
    PAND(XMM2, MConst(s_high_word));
    MOVDQA(XMM3, R(XMM1));
    PXOR(XMM3, MConst(s_high_word));
    CMPPS(XMM3, R(XMM0), CMP_NLE);
    PAND(XMM3, MConst(s_second_word_bit));
    POR(XMM2, R(XMM3));
    MOVDQA(XMM0, R(XMM2));
    comparison = true;
    bounds_comparison = true;
    break;
  }

  case 524:                                   // vspltb
  {
    const u8 index = static_cast<u8>(a & 15);
    MOVDQA(XMM0, R(XMM1));
    PSRLDQ(XMM0, 15 - index);
    PUNPCKLBW(XMM0, R(XMM0));
    PUNPCKLWD(XMM0, R(XMM0));
    PSHUFD(XMM0, R(XMM0), 0);
    break;
  }
  case 588:                                   // vsplth
  {
    const u8 index = static_cast<u8>(a & 7);
    MOVDQA(XMM0, R(XMM1));
    PSRLDQ(XMM0, 14 - 2 * index);
    PSHUFLW(XMM0, R(XMM0), 0);
    PSHUFD(XMM0, R(XMM0), 0);
    break;
  }
  case 652:                                   // vspltw
  {
    const u8 lane = static_cast<u8>(3 - (a & 3));
    PSHUFD(XMM0, R(XMM1), static_cast<u8>(lane * 0x55));
    break;
  }
  case 780:                                   // vspltisb
  case 844:                                   // vspltish
  case 908:                                   // vspltisw
  {
    const s32 immediate = (a & 16) != 0 ? static_cast<s32>(a | ~31u) : static_cast<s32>(a);
    u32 repeated = static_cast<u32>(immediate);
    if (decoded_op == 780)
      repeated = static_cast<u8>(immediate) * 0x01010101u;
    else if (decoded_op == 844)
      repeated = static_cast<u16>(immediate) * 0x00010001u;
    MOV(32, R(RSCRATCH), Imm32(repeated));
    MOVD_xmm(XMM0, R(RSCRATCH));
    PSHUFD(XMM0, R(XMM0), 0);
    break;
  }

  case 12:                                    // vmrghb
  case 76:                                    // vmrghh
  case 140:                                   // vmrghw
    PSHUFD(XMM0, R(XMM0), 0x4e);
    PSHUFD(XMM1, R(XMM1), 0x4e);
    [[fallthrough]];
  case 268:                                   // vmrglb
  case 332:                                   // vmrglh
  case 396:                                   // vmrglw
  {
    // Architectural element order is the reverse of the host SIMD byte order, so B precedes A.
    if (op == 12 || op == 268)
      PUNPCKLBW(XMM1, R(XMM0));
    else if (op == 76 || op == 332)
      PUNPCKLWD(XMM1, R(XMM0));
    else
      PUNPCKLDQ(XMM1, R(XMM0));
    MOVDQA(XMM0, R(XMM1));
    break;
  }

  default:
    if (float_comparison)
      UpdateMXCSR();
    FallBackToInterpreter(inst);
    return;
  }

  if (float_comparison)
    UpdateMXCSR();

  if (record && comparison)
  {
    if (bounds_comparison)
    {
      PXOR(XMM1, R(XMM1));
      PCMPEQD(XMM1, R(XMM0));
      PMOVMSKB(RSCRATCH, R(XMM1));
      CMP(32, R(RSCRATCH), Imm32(0xffff));
      FixupBranch out_of_bounds = J_CC(CC_NE, Jump::Near);
      MOV(64, R(RSCRATCH2), Imm64(PowerPC::ConditionRegister::PPCToInternal(2)));
      MOV(64, PPCSTATE_CR(6), R(RSCRATCH2));
      FixupBranch done = J(Jump::Near);
      SetJumpTarget(out_of_bounds);
      MOV(64, R(RSCRATCH2), Imm64(PowerPC::ConditionRegister::PPCToInternal(0)));
      MOV(64, PPCSTATE_CR(6), R(RSCRATCH2));
      SetJumpTarget(done);
    }
    else
    {
      PMOVMSKB(RSCRATCH, R(XMM0));
      CMP(32, R(RSCRATCH), Imm32(0xffff));
      FixupBranch not_all = J_CC(CC_NE, Jump::Near);
      MOV(64, R(RSCRATCH2), Imm64(PowerPC::ConditionRegister::PPCToInternal(8)));
      MOV(64, PPCSTATE_CR(6), R(RSCRATCH2));
      FixupBranch done_all = J(Jump::Near);
      SetJumpTarget(not_all);
      TEST(32, R(RSCRATCH), R(RSCRATCH));
      FixupBranch mixed = J_CC(CC_NE, Jump::Near);
      MOV(64, R(RSCRATCH2), Imm64(PowerPC::ConditionRegister::PPCToInternal(2)));
      MOV(64, PPCSTATE_CR(6), R(RSCRATCH2));
      FixupBranch done_none = J(Jump::Near);
      SetJumpTarget(mixed);
      MOV(64, R(RSCRATCH2), Imm64(PowerPC::ConditionRegister::PPCToInternal(0)));
      MOV(64, PPCSTATE_CR(6), R(RSCRATCH2));
      SetJumpTarget(done_none);
      SetJumpTarget(done_all);
    }
  }

  MOVDQU(PPCSTATE_VR(d), XMM0);
  MOV(8, PPCSTATE(vector_used), Imm8(1));
}

#undef PPCSTATE_VR
