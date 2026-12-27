// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/Jit64/Jit.h"

#include <array>
#include <cmath>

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
alignas(16) constexpr std::array<u16, 8> s_low_byte_in_half = {0x00ff, 0x00ff, 0x00ff, 0x00ff,
                                                               0x00ff, 0x00ff, 0x00ff, 0x00ff};
alignas(16) constexpr std::array<u32, 4> s_high_word = {0x80000000, 0x80000000, 0x80000000,
                                                        0x80000000};
alignas(16) constexpr std::array<u32, 4> s_second_word_bit = {0x40000000, 0x40000000,
                                                              0x40000000, 0x40000000};
alignas(16) constexpr std::array<u16, 8> s_u8_max_half = {255, 255, 255, 255, 255, 255, 255, 255};
alignas(16) constexpr std::array<u16, 8> s_s8_min_half = {0xff80, 0xff80, 0xff80, 0xff80,
                                                          0xff80, 0xff80, 0xff80, 0xff80};
alignas(16) constexpr std::array<u16, 8> s_s8_max_half = {127, 127, 127, 127, 127, 127, 127, 127};
alignas(16) constexpr std::array<u32, 4> s_u16_max_word = {65535, 65535, 65535, 65535};
alignas(16) constexpr std::array<u32, 4> s_s16_min_word = {0xffff8000, 0xffff8000, 0xffff8000,
                                                           0xffff8000};
alignas(16) constexpr std::array<u32, 4> s_s16_max_word = {32767, 32767, 32767, 32767};
alignas(16) constexpr std::array<u32, 4> s_zero_words = {0, 0, 0, 0};
alignas(16) constexpr std::array<u32, 4> s_quiet_nan_bit = {0x00400000, 0x00400000,
                                                            0x00400000, 0x00400000};
alignas(16) constexpr std::array<u32, 4> s_canonical_nan = {0x7fc00000, 0x7fc00000,
                                                            0x7fc00000, 0x7fc00000};
alignas(16) constexpr std::array<u32, 4> s_float_one = {0x3f800000, 0x3f800000, 0x3f800000,
                                                        0x3f800000};
alignas(16) constexpr std::array<u32, 4> s_float_two31 = {0x4f000000, 0x4f000000, 0x4f000000,
                                                          0x4f000000};
alignas(16) constexpr std::array<u32, 4> s_float_neg_two31 = {0xcf000000, 0xcf000000,
                                                              0xcf000000, 0xcf000000};
alignas(16) constexpr std::array<u32, 4> s_float_two32 = {0x4f800000, 0x4f800000, 0x4f800000,
                                                          0x4f800000};
alignas(16) constexpr std::array<u32, 4> s_float_negative_one = {0xbf800000, 0xbf800000,
                                                                 0xbf800000, 0xbf800000};
alignas(16) constexpr std::array<u32, 4> s_signed_max_word = {0x7fffffff, 0x7fffffff,
                                                              0x7fffffff, 0x7fffffff};
alignas(16) constexpr std::array<u32, 4> s_all_words = {0xffffffff, 0xffffffff, 0xffffffff,
                                                        0xffffffff};
alignas(16) constexpr std::array<u8, 16> s_reverse_bytes = {15, 14, 13, 12, 11, 10, 9, 8,
                                                            7,  6,  5,  4,  3,  2, 1, 0};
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
consteval std::array<std::array<u8, 16>, 16> MakeQuadByteShiftTable(bool right)
{
  std::array<std::array<u8, 16>, 16> table{};
  for (size_t shift = 0; shift < 16; ++shift)
    for (size_t output = 0; output < 16; ++output)
    {
      const int source = right ? int(output + shift) : int(output - shift);
      table[shift][output] = source >= 0 && source < 16 ? static_cast<u8>(source) : 0x80;
    }
  return table;
}
alignas(16) constexpr auto s_quad_left = MakeQuadByteShiftTable(false);
alignas(16) constexpr auto s_quad_right = MakeQuadByteShiftTable(true);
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

  if (info->flags & PowerPC::VECTOR_HINT)
    return;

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
      (inst.SUBOP10 == 7 || inst.SUBOP10 == 39 || inst.SUBOP10 == 71 ||
       inst.SUBOP10 == 135 || inst.SUBOP10 == 167 || inst.SUBOP10 == 199))
  {
    const bool store = inst.SUBOP10 >= 135;
    const int access_size =
        inst.SUBOP10 == 7 || inst.SUBOP10 == 135 ? 8 :
        inst.SUBOP10 == 39 || inst.SUBOP10 == 167 ? 16 : 32;
    RCOpArg ra = a == 0 ? RCOpArg::Imm32(0) : gpr.Use(a, RCMode::Read);
    RCOpArg rb = gpr.Use(b, RCMode::Read);
    RCX64Reg lane = gpr.Scratch();
    RegCache::Realize(ra, rb, lane);
    const X64Reg lane_reg = lane;
    MOV_sum(32, RSCRATCH2, ra, rb);
    if (access_size != 8)
      AND(32, R(RSCRATCH2), Imm32(~u32(access_size / 8 - 1)));
    MOV(32, lane, R(RSCRATCH2));
    AND(32, lane, Imm32(15));
    NEG(32, lane);
    ADD(32, lane, Imm32(16 - access_size / 8));
    BitSet32 in_use = CallerSavedRegistersInUse();
    in_use[RSCRATCH2] = true;
    in_use[lane_reg] = true;
    if (store)
    {
      if (access_size == 8)
        MOVZX(32, 8, RSCRATCH,
              MComplex(RPPCSTATE, lane_reg, SCALE_1, PPCSTATE_OFF_ARRAY(vr, d)));
      else if (access_size == 16)
        MOVZX(32, 16, RSCRATCH,
              MComplex(RPPCSTATE, lane_reg, SCALE_1, PPCSTATE_OFF_ARRAY(vr, d)));
      else
        MOV(32, R(RSCRATCH),
            MComplex(RPPCSTATE, lane_reg, SCALE_1, PPCSTATE_OFF_ARRAY(vr, d)));
      SafeWriteRegToReg(RSCRATCH, RSCRATCH2, access_size, 0, in_use,
                        SAFE_LOADSTORE_CLOBBER_RSCRATCH_INSTEAD_OF_ADDR);
    }
    else
    {
      SafeLoadToReg(RSCRATCH, R(RSCRATCH2), access_size, 0, in_use, false);
      if (access_size == 8)
        MOV(8, MComplex(RPPCSTATE, lane_reg, SCALE_1, PPCSTATE_OFF_ARRAY(vr, d)),
            R(RSCRATCH));
      else if (access_size == 16)
        MOV(16, MComplex(RPPCSTATE, lane_reg, SCALE_1, PPCSTATE_OFF_ARRAY(vr, d)),
            R(RSCRATCH));
      else
        MOV(32, MComplex(RPPCSTATE, lane_reg, SCALE_1, PPCSTATE_OFF_ARRAY(vr, d)),
            R(RSCRATCH));
      MOV(8, PPCSTATE(vector_used), Imm8(1));
    }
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
      u8* const start = GetWritableCodePtr();
      MOVDQU(XMM0, MComplex(RMEM, RSCRATCH2, SCALE_1, 0));
      PSHUFB(XMM0, MConst(s_reverse_bytes));
      MOVDQU(PPCSTATE_VR(d), XMM0);
      TrampolineInfo& trampoline = m_back_patch_info_temp.emplace_back();
      trampoline.start = start;
      trampoline.len = static_cast<u16>(GetCodePtr() - start);
      trampoline.read = true;
      trampoline.pc = js.compilerPC;
      trampoline.registersInUse = in_use;
      trampoline.op_reg = RSCRATCH2;
      trampoline.vectorAccess = true;
      trampoline.vectorReg = static_cast<u8>(d);
      js.fastmemLoadStore = true;
      MOV(8, PPCSTATE(vector_used), Imm8(1));
    }
    else
    {
      MOVDQU(XMM0, PPCSTATE_VR(d));
      PSHUFB(XMM0, MConst(s_reverse_bytes));
      u8* const start = GetWritableCodePtr();
      MOVDQU(MComplex(RMEM, RSCRATCH2, SCALE_1, 0), XMM0);
      TrampolineInfo& trampoline = m_back_patch_info_temp.emplace_back();
      trampoline.start = start;
      trampoline.len = static_cast<u16>(GetCodePtr() - start);
      trampoline.read = false;
      trampoline.pc = js.compilerPC;
      trampoline.registersInUse = in_use;
      trampoline.op_reg = RSCRATCH2;
      trampoline.vectorAccess = true;
      trampoline.vectorReg = static_cast<u8>(d);
      js.fastmemLoadStore = true;
    }
    return;
  }

  RCX64Reg xmm2_guard;
  RCX64Reg xmm3_guard;
  RCX64Reg xmm4_guard;
  const bool va_float = info->form == PowerPC::VectorForm::VA &&
                        ((op & 0x3f) == 46 || (op & 0x3f) == 47);
  if (info->form == PowerPC::VectorForm::VA)
  {
    const u32 va_op = op & 0x3f;
    if (va_float)
    {
      FALLBACK_IF(!cpu_info.bFMA);
      EnterVectorFloatMode();
    }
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
    else if (va_op == 34)  // vmladduhm
    {
      const u32 c = (inst.hex >> 6) & 31;
      PMULLW(XMM0, R(XMM1));
      PADDW(XMM0, PPCSTATE_VR(c));
    }
    else if (va_op == 40)  // vmsumshm
    {
      const u32 c = (inst.hex >> 6) & 31;
      PMADDWD(XMM0, R(XMM1));
      PADDD(XMM0, PPCSTATE_VR(c));
    }
    else if (va_op == 32 || va_op == 33)  // vmhaddshs/vmhraddshs
    {
      FALLBACK_IF(!cpu_info.bSSE4_1);
      const u32 c = (inst.hex >> 6) & 31;
      RCX64Reg scratch_guard = gpr.Scratch(RSCRATCH_EXTRA);
      RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
      RCX64Reg xmm3_guard = fpr.Scratch(XMM3);
      MOVDQU(XMM2, PPCSTATE_VR(c));
      PXOR(XMM3, R(XMM3));
      for (u8 lane = 0; lane < 8; ++lane)
      {
        PEXTRW(RSCRATCH, R(XMM0), lane);
        PEXTRW(RSCRATCH_EXTRA, R(XMM1), lane);
        MOVSX(64, 16, RSCRATCH, R(RSCRATCH));
        MOVSX(64, 16, RSCRATCH_EXTRA, R(RSCRATCH_EXTRA));
        IMUL(64, RSCRATCH, R(RSCRATCH_EXTRA));
        if (va_op == 33)
          ADD(64, R(RSCRATCH), Imm32(0x4000));
        SAR(64, R(RSCRATCH), Imm8(15));
        PEXTRW(RSCRATCH_EXTRA, R(XMM2), lane);
        MOVSX(64, 16, RSCRATCH_EXTRA, R(RSCRATCH_EXTRA));
        ADD(64, R(RSCRATCH), R(RSCRATCH_EXTRA));
        CMP(64, R(RSCRATCH), Imm32(INT16_MAX));
        FixupBranch not_high = J_CC(CC_LE, Jump::Near);
        MOV(32, R(RSCRATCH), Imm32(INT16_MAX));
        OR(32, PPCSTATE(vscr), Imm8(1));
        FixupBranch clipped = J(Jump::Near);
        SetJumpTarget(not_high);
        CMP(64, R(RSCRATCH), Imm32(INT16_MIN));
        FixupBranch not_low = J_CC(CC_GE, Jump::Near);
        MOV(32, R(RSCRATCH), Imm32(static_cast<u32>(INT16_MIN)));
        OR(32, PPCSTATE(vscr), Imm8(1));
        SetJumpTarget(not_low);
        SetJumpTarget(clipped);
        PINSRW(XMM3, R(RSCRATCH), lane);
      }
      MOVDQA(XMM0, R(XMM3));
    }
    else if (va_op == 36 || va_op == 37 || va_op == 38 || va_op == 39 || va_op == 41)
    {
      FALLBACK_IF(!cpu_info.bSSE4_1);
      const u32 c = (inst.hex >> 6) & 31;
      RCX64Reg scratch_guard = gpr.Scratch(RSCRATCH_EXTRA);
      RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
      RCX64Reg xmm3_guard = fpr.Scratch(XMM3);
      MOVDQU(XMM2, PPCSTATE_VR(c));
      PXOR(XMM3, R(XMM3));
      for (u8 lane = 0; lane < 4; ++lane)
      {
        PEXTRD(RSCRATCH, R(XMM2), lane);
        if (va_op == 36 || va_op == 37 || va_op == 38 || va_op == 39)
          MOVZX(64, 32, RSCRATCH, R(RSCRATCH));
        else
          MOVSX(64, 32, RSCRATCH, R(RSCRATCH));
        const u8 products = va_op == 36 || va_op == 37 ? 4 : 2;
        for (u8 product = 0; product < products; ++product)
        {
          const u8 element = lane * products + product;
          if (products == 4)
          {
            PEXTRB(RSCRATCH2, R(XMM0), element);
            PEXTRB(RSCRATCH_EXTRA, R(XMM1), element);
            if (va_op == 37)
              MOVSX(64, 8, RSCRATCH2, R(RSCRATCH2));
            else
              MOVZX(64, 8, RSCRATCH2, R(RSCRATCH2));
            MOVZX(64, 8, RSCRATCH_EXTRA, R(RSCRATCH_EXTRA));
          }
          else
          {
            PEXTRW(RSCRATCH2, R(XMM0), element);
            PEXTRW(RSCRATCH_EXTRA, R(XMM1), element);
            if (va_op == 41)
            {
              MOVSX(64, 16, RSCRATCH2, R(RSCRATCH2));
              MOVSX(64, 16, RSCRATCH_EXTRA, R(RSCRATCH_EXTRA));
            }
            else
            {
              MOVZX(64, 16, RSCRATCH2, R(RSCRATCH2));
              MOVZX(64, 16, RSCRATCH_EXTRA, R(RSCRATCH_EXTRA));
            }
          }
          IMUL(64, RSCRATCH2, R(RSCRATCH_EXTRA));
          ADD(64, R(RSCRATCH), R(RSCRATCH2));
        }
        if (va_op == 39)
        {
          MOV(64, R(RSCRATCH2), Imm64(UINT32_MAX));
          CMP(64, R(RSCRATCH), R(RSCRATCH2));
          FixupBranch in_range = J_CC(CC_BE, Jump::Near);
          MOV(32, R(RSCRATCH), Imm32(UINT32_MAX));
          OR(32, PPCSTATE(vscr), Imm8(1));
          SetJumpTarget(in_range);
        }
        else if (va_op == 41)
        {
          CMP(64, R(RSCRATCH), Imm32(INT32_MAX));
          FixupBranch not_high = J_CC(CC_LE, Jump::Near);
          MOV(32, R(RSCRATCH), Imm32(INT32_MAX));
          OR(32, PPCSTATE(vscr), Imm8(1));
          FixupBranch clipped = J(Jump::Near);
          SetJumpTarget(not_high);
          CMP(64, R(RSCRATCH), Imm32(INT32_MIN));
          FixupBranch not_low = J_CC(CC_GE, Jump::Near);
          MOV(32, R(RSCRATCH), Imm32(static_cast<u32>(INT32_MIN)));
          OR(32, PPCSTATE(vscr), Imm8(1));
          SetJumpTarget(not_low);
          SetJumpTarget(clipped);
        }
        PINSRD(XMM3, R(RSCRATCH), lane);
      }
      MOVDQA(XMM0, R(XMM3));
    }
    else if (va_float)  // vmaddfp/vnmsubfp
    {
      const u32 c = (inst.hex >> 6) & 31;
      RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
      RCX64Reg xmm3_guard = fpr.Scratch(XMM3);
      RCX64Reg xmm4_guard = fpr.Scratch(XMM4);
      RCX64Reg xmm5_guard = fpr.Scratch(XMM5);
      MOVDQU(XMM2, PPCSTATE_VR(c));
      MOVDQA(XMM3, R(XMM0));
      if (va_op == 46)
        VFMADD213PS(XMM0, XMM2, R(XMM1));
      else
      {
        // Architecturally this is -fma(A, C, -B), not merely B-A*C: the former also defines
        // the sign of an exact zero.  Negating B and the fused result keeps one rounding.
        PXOR(XMM1, MConst(s_high_word));
        VFMADD213PS(XMM0, XMM2, R(XMM1));
        PXOR(XMM0, MConst(s_high_word));
        PXOR(XMM1, MConst(s_high_word));
      }

      // Start with a canonical NaN for invalid arithmetic, then apply operand NaNs in reverse
      // priority so A wins over B, and B wins over C.
      MOVDQA(XMM4, R(XMM0));
      CMPPS(XMM4, R(XMM4), CMP_UNORD);
      MOVDQA(XMM5, MConst(s_canonical_nan));
      PAND(XMM5, R(XMM4));
      PANDN(XMM4, R(XMM0));
      POR(XMM5, R(XMM4));
      MOVDQA(XMM0, R(XMM5));

      MOVDQA(XMM4, R(XMM2));
      CMPPS(XMM4, R(XMM4), CMP_UNORD);
      POR(XMM2, MConst(s_quiet_nan_bit));
      PAND(XMM2, R(XMM4));
      PANDN(XMM4, R(XMM0));
      POR(XMM2, R(XMM4));
      MOVDQA(XMM0, R(XMM2));

      MOVDQA(XMM4, R(XMM1));
      CMPPS(XMM4, R(XMM4), CMP_UNORD);
      POR(XMM1, MConst(s_quiet_nan_bit));
      PAND(XMM1, R(XMM4));
      PANDN(XMM4, R(XMM0));
      POR(XMM1, R(XMM4));
      MOVDQA(XMM0, R(XMM1));

      MOVDQA(XMM4, R(XMM3));
      CMPPS(XMM4, R(XMM4), CMP_UNORD);
      POR(XMM3, MConst(s_quiet_nan_bit));
      PAND(XMM3, R(XMM4));
      PANDN(XMM4, R(XMM0));
      POR(XMM3, R(XMM4));
      MOVDQA(XMM0, R(XMM3));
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
  const bool float_operation =
      decoded_op == 10 || decoded_op == 74 || decoded_op == 1034 || decoded_op == 1098 ||
      decoded_op == 198 || decoded_op == 454 || decoded_op == 710 || decoded_op == 966 ||
      decoded_op == 522 || decoded_op == 586 || decoded_op == 650 || decoded_op == 714 ||
      decoded_op == 778 || decoded_op == 842 || decoded_op == 906 || decoded_op == 970;
  if (float_operation)
    EnterVectorFloatMode();
  switch (decoded_op)
  {
  case 0: PADDB(XMM0, R(XMM1)); break;       // vaddubm
  case 64: PADDW(XMM0, R(XMM1)); break;      // vadduhm
  case 128: PADDD(XMM0, R(XMM1)); break;     // vadduwm
  case 1024: PSUBB(XMM0, R(XMM1)); break;    // vsububm
  case 1088: PSUBW(XMM0, R(XMM1)); break;    // vsubuhm
  case 1152: PSUBD(XMM0, R(XMM1)); break;    // vsubuwm

  case 384:                                   // vaddcuw
  {
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    MOVDQA(XMM2, R(XMM0));
    PADDD(XMM0, R(XMM1));
    PXOR(XMM2, MConst(s_high_word));
    MOVDQA(XMM1, R(XMM0));
    PXOR(XMM1, MConst(s_high_word));
    PCMPGTD(XMM2, R(XMM1));
    PSRLD(XMM2, 31);
    MOVDQA(XMM0, R(XMM2));
    break;
  }
  case 1408:                                  // vsubcuw
  {
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    PXOR(XMM0, MConst(s_high_word));
    PXOR(XMM1, MConst(s_high_word));
    MOVDQA(XMM2, R(XMM1));
    PCMPGTD(XMM2, R(XMM0));
    PCMPEQD(XMM1, R(XMM1));
    PXOR(XMM2, R(XMM1));
    PSRLD(XMM2, 31);
    MOVDQA(XMM0, R(XMM2));
    break;
  }

  case 512: case 576: case 768: case 832:      // saturating add byte/halfword
  case 1536: case 1600: case 1792: case 1856:  // saturating subtract byte/halfword
  {
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    MOVDQA(XMM2, R(XMM0));
    const bool subtract = decoded_op >= 1536;
    const bool halfword = decoded_op == 576 || decoded_op == 832 || decoded_op == 1600 ||
                          decoded_op == 1856;
    const bool is_signed = decoded_op == 768 || decoded_op == 832 || decoded_op == 1792 ||
                           decoded_op == 1856;
    if (subtract)
    {
      if (halfword)
        PSUBW(XMM2, R(XMM1));
      else
        PSUBB(XMM2, R(XMM1));
      if (is_signed)
      {
        if (halfword) PSUBSW(XMM0, R(XMM1)); else PSUBSB(XMM0, R(XMM1));
      }
      else
      {
        if (halfword) PSUBUSW(XMM0, R(XMM1)); else PSUBUSB(XMM0, R(XMM1));
      }
    }
    else
    {
      if (halfword)
        PADDW(XMM2, R(XMM1));
      else
        PADDB(XMM2, R(XMM1));
      if (is_signed)
      {
        if (halfword) PADDSW(XMM0, R(XMM1)); else PADDSB(XMM0, R(XMM1));
      }
      else
      {
        if (halfword) PADDUSW(XMM0, R(XMM1)); else PADDUSB(XMM0, R(XMM1));
      }
    }
    if (halfword) PCMPEQW(XMM2, R(XMM0)); else PCMPEQB(XMM2, R(XMM0));
    PMOVMSKB(RSCRATCH, R(XMM2));
    CMP(32, R(RSCRATCH), Imm32(0xffff));
    FixupBranch no_saturation = J_CC(CC_E, Jump::Near);
    OR(32, PPCSTATE(vscr), Imm8(1));
    SetJumpTarget(no_saturation);
    break;
  }
  case 640: case 896: case 1664: case 1920:    // saturating word add/subtract
  {
    FALLBACK_IF(!cpu_info.bSSE4_1);
    RCX64Reg scratch_guard = gpr.Scratch(RSCRATCH_EXTRA);
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    PXOR(XMM2, R(XMM2));
    const bool subtract = decoded_op == 1664 || decoded_op == 1920;
    const bool is_signed = decoded_op == 896 || decoded_op == 1920;
    for (u8 lane = 0; lane < 4; ++lane)
    {
      PEXTRD(RSCRATCH, R(XMM0), lane);
      PEXTRD(RSCRATCH_EXTRA, R(XMM1), lane);
      if (is_signed)
      {
        MOVSX(64, 32, RSCRATCH, R(RSCRATCH));
        MOVSX(64, 32, RSCRATCH_EXTRA, R(RSCRATCH_EXTRA));
      }
      else
      {
        MOVZX(64, 32, RSCRATCH, R(RSCRATCH));
        MOVZX(64, 32, RSCRATCH_EXTRA, R(RSCRATCH_EXTRA));
      }
      if (subtract)
        SUB(64, R(RSCRATCH), R(RSCRATCH_EXTRA));
      else
        ADD(64, R(RSCRATCH), R(RSCRATCH_EXTRA));
      if (is_signed)
      {
        CMP(64, R(RSCRATCH), Imm32(INT32_MAX));
        FixupBranch not_high = J_CC(CC_LE, Jump::Near);
        MOV(32, R(RSCRATCH), Imm32(INT32_MAX));
        OR(32, PPCSTATE(vscr), Imm8(1));
        FixupBranch clipped = J(Jump::Near);
        SetJumpTarget(not_high);
        CMP(64, R(RSCRATCH), Imm32(INT32_MIN));
        FixupBranch not_low = J_CC(CC_GE, Jump::Near);
        MOV(32, R(RSCRATCH), Imm32(static_cast<u32>(INT32_MIN)));
        OR(32, PPCSTATE(vscr), Imm8(1));
        SetJumpTarget(not_low);
        SetJumpTarget(clipped);
      }
      else if (subtract)
      {
        CMP(64, R(RSCRATCH), Imm32(0));
        FixupBranch not_low = J_CC(CC_GE, Jump::Near);
        XOR(32, R(RSCRATCH), R(RSCRATCH));
        OR(32, PPCSTATE(vscr), Imm8(1));
        SetJumpTarget(not_low);
      }
      else
      {
        MOV(64, R(RSCRATCH2), Imm64(UINT32_MAX));
        CMP(64, R(RSCRATCH), R(RSCRATCH2));
        FixupBranch not_high = J_CC(CC_BE, Jump::Near);
        MOV(32, R(RSCRATCH), Imm32(UINT32_MAX));
        OR(32, PPCSTATE(vscr), Imm8(1));
        SetJumpTarget(not_high);
      }
      PINSRD(XMM2, R(RSCRATCH), lane);
    }
    MOVDQA(XMM0, R(XMM2));
    break;
  }

  case 1026: case 1090:                       // unsigned byte/halfword averages
    if (decoded_op == 1026) PAVGB(XMM0, R(XMM1)); else PAVGW(XMM0, R(XMM1));
    break;
  case 1282: case 1346:                       // signed byte/halfword averages
    if (decoded_op == 1282)
    {
      PXOR(XMM0, MConst(s_high_bit));
      PXOR(XMM1, MConst(s_high_bit));
      PAVGB(XMM0, R(XMM1));
      PXOR(XMM0, MConst(s_high_bit));
    }
    else
    {
      PXOR(XMM0, MConst(s_high_half));
      PXOR(XMM1, MConst(s_high_half));
      PAVGW(XMM0, R(XMM1));
      PXOR(XMM0, MConst(s_high_half));
    }
    break;
  case 1154: case 1410:                       // unsigned/signed word averages
  {
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    const bool is_signed = decoded_op == 1410;
    if (is_signed)
    {
      PXOR(XMM0, MConst(s_high_word));
      PXOR(XMM1, MConst(s_high_word));
    }
    MOVDQA(XMM2, R(XMM0));
    PXOR(XMM2, R(XMM1));
    PSRLD(XMM2, 1);
    POR(XMM0, R(XMM1));
    PSUBD(XMM0, R(XMM2));
    if (is_signed)
      PXOR(XMM0, MConst(s_high_word));
    break;
  }

  case 8: case 264: case 520: case 776:       // byte multiply odd/even
  {
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    const bool signed_values = decoded_op == 264 || decoded_op == 776;
    const bool host_high_byte = decoded_op == 520 || decoded_op == 776;
    MOVDQA(XMM2, R(XMM1));
    if (signed_values)
    {
      if (host_high_byte)
      {
        PSRAW(XMM0, 8);
        PSRAW(XMM2, 8);
      }
      else
      {
        PSLLW(XMM0, 8);
        PSRAW(XMM0, 8);
        PSLLW(XMM2, 8);
        PSRAW(XMM2, 8);
      }
    }
    else
    {
      if (host_high_byte)
      {
        PSRLW(XMM0, 8);
        PSRLW(XMM2, 8);
      }
      else
      {
        PAND(XMM0, MConst(s_low_byte_in_half));
        PAND(XMM2, MConst(s_low_byte_in_half));
      }
    }
    PMULLW(XMM0, R(XMM2));
    break;
  }

  case 4: case 68: case 132:                  // element rotates
  case 260: case 324: case 388:               // element shifts left
  case 516: case 580: case 644:               // element shifts right
  case 772: case 836: case 900:               // element arithmetic shifts right
  {
    FALLBACK_IF(!cpu_info.bSSE4_1);
    RCX64Reg count_guard = gpr.Scratch(RSCRATCH_EXTRA);
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    PXOR(XMM2, R(XMM2));
    const int width = decoded_op == 4 || decoded_op == 260 || decoded_op == 516 ||
                              decoded_op == 772 ? 8 :
                      decoded_op == 68 || decoded_op == 324 || decoded_op == 580 ||
                              decoded_op == 836 ? 16 : 32;
    const size_t lanes = 128 / width;
    for (size_t lane = 0; lane < lanes; ++lane)
    {
      if (width == 8)
      {
        PEXTRB(RSCRATCH, R(XMM0), static_cast<u8>(lane));
        PEXTRB(RSCRATCH_EXTRA, R(XMM1), static_cast<u8>(lane));
      }
      else if (width == 16)
      {
        PEXTRW(RSCRATCH, R(XMM0), static_cast<u8>(lane));
        PEXTRW(RSCRATCH_EXTRA, R(XMM1), static_cast<u8>(lane));
      }
      else
      {
        PEXTRD(RSCRATCH, R(XMM0), static_cast<u8>(lane));
        PEXTRD(RSCRATCH_EXTRA, R(XMM1), static_cast<u8>(lane));
      }
      AND(32, R(RSCRATCH_EXTRA), Imm8(static_cast<u8>(width - 1)));
      if (decoded_op == 4 || decoded_op == 68 || decoded_op == 132)
        ROL(width, R(RSCRATCH), R(RSCRATCH_EXTRA));
      else if (decoded_op == 260 || decoded_op == 324 || decoded_op == 388)
        SHL(width, R(RSCRATCH), R(RSCRATCH_EXTRA));
      else if (decoded_op == 516 || decoded_op == 580 || decoded_op == 644)
        SHR(width, R(RSCRATCH), R(RSCRATCH_EXTRA));
      else
        SAR(width, R(RSCRATCH), R(RSCRATCH_EXTRA));
      if (width == 8)
        PINSRB(XMM2, R(RSCRATCH), static_cast<u8>(lane));
      else if (width == 16)
        PINSRW(XMM2, R(RSCRATCH), static_cast<u8>(lane));
      else
        PINSRD(XMM2, R(RSCRATCH), static_cast<u8>(lane));
    }
    MOVDQA(XMM0, R(XMM2));
    break;
  }
  case 452: case 708:                         // whole-quadword bit shifts
  {
    FALLBACK_IF(!cpu_info.bSSE4_1);
    RCX64Reg count_guard = gpr.Scratch(RSCRATCH_EXTRA);
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    RCX64Reg xmm3_guard = fpr.Scratch(XMM3);
    PEXTRB(RSCRATCH_EXTRA, R(XMM1), 0);
    AND(32, R(RSCRATCH_EXTRA), Imm8(7));
    MOVDQA(XMM2, R(XMM0));
    MOVD_xmm(XMM3, R(RSCRATCH_EXTRA));
    if (decoded_op == 452)
      PSLLQ(XMM0, R(XMM3));
    else
      PSRLQ(XMM0, R(XMM3));
    NEG(32, R(RSCRATCH_EXTRA));
    ADD(32, R(RSCRATCH_EXTRA), Imm8(64));
    MOVD_xmm(XMM3, R(RSCRATCH_EXTRA));
    if (decoded_op == 452)
    {
      PSRLQ(XMM2, R(XMM3));
      PSLLDQ(XMM2, 8);
    }
    else
    {
      PSLLQ(XMM2, R(XMM3));
      PSRLDQ(XMM2, 8);
    }
    POR(XMM0, R(XMM2));
    break;
  }
  case 1036: case 1100:                      // whole-quadword byte shifts
  {
    FALLBACK_IF(!cpu_info.bSSSE3 || !cpu_info.bSSE4_1);
    RCX64Reg count_guard = gpr.Scratch(RSCRATCH_EXTRA);
    PEXTRB(RSCRATCH_EXTRA, R(XMM1), 0);
    SHR(32, R(RSCRATCH_EXTRA), Imm8(3));
    AND(32, R(RSCRATCH_EXTRA), Imm8(15));
    SHL(32, R(RSCRATCH_EXTRA), Imm8(4));
    MOV(64, R(RSCRATCH2),
        ImmPtr(decoded_op == 1036 ? s_quad_left.data() : s_quad_right.data()));
    PSHUFB(XMM0, MComplex(RSCRATCH2, RSCRATCH_EXTRA, SCALE_1, 0));
    break;
  }
  case 72: case 328: case 584: case 840:      // halfword multiply odd/even
  {
    FALLBACK_IF(!cpu_info.bSSE4_1);
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    const bool signed_values = decoded_op == 328 || decoded_op == 840;
    const bool host_high_half = decoded_op == 584 || decoded_op == 840;
    if (host_high_half)
    {
      if (signed_values)
      {
        PSRAD(XMM0, 16);
        PSRAD(XMM1, 16);
      }
      else
      {
        PSRLD(XMM0, 16);
        PSRLD(XMM1, 16);
      }
    }
    else
    {
      PSLLD(XMM0, 16);
      PSLLD(XMM1, 16);
      if (signed_values)
      {
        PSRAD(XMM0, 16);
        PSRAD(XMM1, 16);
      }
      else
      {
        PSRLD(XMM0, 16);
        PSRLD(XMM1, 16);
      }
    }
    PMULLD(XMM0, R(XMM1));
    break;
  }

  case 2: case 66: case 130: case 258: case 322: case 386:
  case 514: case 578: case 642: case 770: case 834: case 898:
  {
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    RCX64Reg xmm3_guard = fpr.Scratch(XMM3);
    const bool minimum = decoded_op >= 514;
    const bool is_unsigned = decoded_op == 2 || decoded_op == 66 || decoded_op == 130 ||
                             decoded_op == 514 || decoded_op == 578 || decoded_op == 642;
    const int width = decoded_op == 2 || decoded_op == 258 || decoded_op == 514 ||
                              decoded_op == 770 ? 8 :
                      decoded_op == 66 || decoded_op == 322 || decoded_op == 578 ||
                              decoded_op == 834 ? 16 : 32;
    MOVDQA(XMM2, R(XMM0));
    MOVDQA(XMM3, R(XMM1));
    if (is_unsigned)
    {
      if (width == 8)
      {
        PXOR(XMM2, MConst(s_high_bit));
        PXOR(XMM3, MConst(s_high_bit));
      }
      else if (width == 16)
      {
        PXOR(XMM2, MConst(s_high_half));
        PXOR(XMM3, MConst(s_high_half));
      }
      else
      {
        PXOR(XMM2, MConst(s_high_word));
        PXOR(XMM3, MConst(s_high_word));
      }
    }
    if (width == 8) PCMPGTB(XMM2, R(XMM3));
    else if (width == 16) PCMPGTW(XMM2, R(XMM3));
    else PCMPGTD(XMM2, R(XMM3));
    if (minimum)
    {
      PAND(XMM1, R(XMM2));
      PANDN(XMM2, R(XMM0));
      POR(XMM1, R(XMM2));
      MOVDQA(XMM0, R(XMM1));
    }
    else
    {
      PAND(XMM0, R(XMM2));
      PANDN(XMM2, R(XMM1));
      POR(XMM0, R(XMM2));
    }
    break;
  }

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

  case 10: case 74:                           // vaddfp/vsubfp
  {
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    RCX64Reg xmm3_guard = fpr.Scratch(XMM3);
    RCX64Reg xmm4_guard = fpr.Scratch(XMM4);
    MOVDQA(XMM2, R(XMM0));
    if (decoded_op == 10) ADDPS(XMM0, R(XMM1)); else SUBPS(XMM0, R(XMM1));

    MOVDQA(XMM3, R(XMM0));
    CMPPS(XMM3, R(XMM3), CMP_UNORD);
    MOVDQA(XMM4, MConst(s_canonical_nan));
    PAND(XMM4, R(XMM3));
    PANDN(XMM3, R(XMM0));
    POR(XMM4, R(XMM3));
    MOVDQA(XMM0, R(XMM4));

    MOVDQA(XMM3, R(XMM1));
    CMPPS(XMM3, R(XMM3), CMP_UNORD);
    POR(XMM1, MConst(s_quiet_nan_bit));
    PAND(XMM1, R(XMM3));
    PANDN(XMM3, R(XMM0));
    POR(XMM1, R(XMM3));
    MOVDQA(XMM0, R(XMM1));

    MOVDQA(XMM3, R(XMM2));
    CMPPS(XMM3, R(XMM3), CMP_UNORD);
    POR(XMM2, MConst(s_quiet_nan_bit));
    PAND(XMM2, R(XMM3));
    PANDN(XMM3, R(XMM0));
    POR(XMM2, R(XMM3));
    MOVDQA(XMM0, R(XMM2));
    break;
  }
  case 1034: case 1098:                       // vmaxfp/vminfp
  {
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    RCX64Reg xmm3_guard = fpr.Scratch(XMM3);
    RCX64Reg xmm4_guard = fpr.Scratch(XMM4);
    // Multiplication by one applies DAZ to the operands when VSCR[NJ] is set, which is also
    // needed for the signed-zero tie rule below.
    MULPS(XMM0, MConst(s_float_one));
    MULPS(XMM1, MConst(s_float_one));
    MOVDQA(XMM2, R(XMM0));
    MOVDQA(XMM3, R(XMM1));
    if (decoded_op == 1034) MAXPS(XMM0, R(XMM1)); else MINPS(XMM0, R(XMM1));
    MOVDQU(XMM2, PPCSTATE_VR(a));
    MULPS(XMM2, MConst(s_float_one));
    MOVDQA(XMM4, R(XMM2));
    CMPPS(XMM4, R(XMM3), CMP_EQ);
    if (decoded_op == 1034) PAND(XMM2, R(XMM3)); else POR(XMM2, R(XMM3));
    PAND(XMM2, R(XMM4));
    PANDN(XMM4, R(XMM0));
    POR(XMM2, R(XMM4));
    MOVDQA(XMM0, R(XMM2));

    MOVDQA(XMM4, R(XMM3));
    CMPPS(XMM4, R(XMM4), CMP_UNORD);
    POR(XMM3, MConst(s_quiet_nan_bit));
    PAND(XMM3, R(XMM4));
    PANDN(XMM4, R(XMM0));
    POR(XMM3, R(XMM4));
    MOVDQA(XMM0, R(XMM3));

    MOVDQU(XMM2, PPCSTATE_VR(a));
    MULPS(XMM2, MConst(s_float_one));
    MOVDQA(XMM4, R(XMM2));
    CMPPS(XMM4, R(XMM4), CMP_UNORD);
    POR(XMM2, MConst(s_quiet_nan_bit));
    PAND(XMM2, R(XMM4));
    PANDN(XMM4, R(XMM0));
    POR(XMM2, R(XMM4));
    MOVDQA(XMM0, R(XMM2));
    break;
  }
  case 522: case 586: case 650: case 714:     // vrfin/vrfiz/vrfip/vrfim
  {
    FALLBACK_IF(!cpu_info.bSSE4_1);
    const u8 mode = decoded_op == 522 ? 0 : decoded_op == 586 ? 3 :
                    decoded_op == 650 ? 2 : 1;
    ROUNDPS(XMM0, R(XMM1), static_cast<u8>(mode | 8));
    break;
  }
  case 778: case 842:                         // vcfux/vcfsx
  {
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    const std::array<float, 4> scale = {std::ldexp(1.0f, -static_cast<int>(a)),
                                       std::ldexp(1.0f, -static_cast<int>(a)),
                                       std::ldexp(1.0f, -static_cast<int>(a)),
                                       std::ldexp(1.0f, -static_cast<int>(a))};
    if (decoded_op == 778)
    {
      PXOR(XMM0, R(XMM0));
      for (u8 lane = 0; lane < 4; ++lane)
      {
        PEXTRD(RSCRATCH, R(XMM1), lane);
        MOVZX(64, 32, RSCRATCH, R(RSCRATCH));
        CVTSI2SS64(XMM2, R(RSCRATCH));
        MOVD_xmm(R(RSCRATCH), XMM2);
        PINSRD(XMM0, R(RSCRATCH), lane);
      }
    }
    else
    {
      CVTDQ2PS(XMM0, R(XMM1));
    }
    MULPS(XMM0, MConst(scale));
    break;
  }
  case 906: case 970:                         // vctuxs/vctsxs
  {
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    RCX64Reg xmm3_guard = fpr.Scratch(XMM3);
    RCX64Reg xmm4_guard = fpr.Scratch(XMM4);
    RCX64Reg xmm5_guard = fpr.Scratch(XMM5);
    RCX64Reg xmm6_guard = fpr.Scratch(XMM6);
    const std::array<float, 4> scale = {std::ldexp(1.0f, static_cast<int>(a)),
                                       std::ldexp(1.0f, static_cast<int>(a)),
                                       std::ldexp(1.0f, static_cast<int>(a)),
                                       std::ldexp(1.0f, static_cast<int>(a))};
    MOVDQA(XMM0, R(XMM1));
    MULPS(XMM0, MConst(scale));
    MOVDQA(XMM2, R(XMM0));
    CMPPS(XMM2, R(XMM2), CMP_UNORD);  // NaN, which converts to zero without SAT
    if (decoded_op == 970)
    {
      MOVDQA(XMM3, MConst(s_float_two31));
      CMPPS(XMM3, R(XMM0), CMP_LE);   // x >= 2^31
      MOVDQA(XMM4, R(XMM0));
      CMPPS(XMM4, MConst(s_float_neg_two31), CMP_LT);
      MOVDQA(XMM6, R(XMM3));
      POR(XMM6, R(XMM4));
      PMOVMSKB(RSCRATCH, R(XMM6));
      TEST(32, R(RSCRATCH), R(RSCRATCH));
      FixupBranch no_saturation = J_CC(CC_Z, Jump::Near);
      OR(32, PPCSTATE(vscr), Imm8(1));
      SetJumpTarget(no_saturation);

      CVTTPS2DQ(XMM0, R(XMM0));
      MOVDQA(XMM5, MConst(s_signed_max_word));
      PAND(XMM5, R(XMM3));
      PANDN(XMM3, R(XMM0));
      POR(XMM5, R(XMM3));
      MOVDQA(XMM0, R(XMM5));
      PANDN(XMM2, R(XMM0));
      MOVDQA(XMM0, R(XMM2));
    }
    else
    {
      MOVDQA(XMM3, MConst(s_float_two31));
      CMPPS(XMM3, R(XMM0), CMP_LE);   // x >= 2^31
      MOVDQA(XMM4, R(XMM0));
      CMPPS(XMM4, MConst(s_float_negative_one), CMP_LE);
      MOVDQA(XMM5, MConst(s_float_two32));
      CMPPS(XMM5, R(XMM0), CMP_LE);   // x >= 2^32
      MOVDQA(XMM6, R(XMM4));
      POR(XMM6, R(XMM5));
      PMOVMSKB(RSCRATCH, R(XMM6));
      TEST(32, R(RSCRATCH), R(RSCRATCH));
      FixupBranch no_saturation = J_CC(CC_Z, Jump::Near);
      OR(32, PPCSTATE(vscr), Imm8(1));
      SetJumpTarget(no_saturation);

      MOVDQA(XMM6, MConst(s_float_two31));
      PAND(XMM6, R(XMM3));
      SUBPS(XMM0, R(XMM6));
      CVTTPS2DQ(XMM0, R(XMM0));
      PAND(XMM3, MConst(s_high_word));
      PXOR(XMM0, R(XMM3));

      MOVDQA(XMM6, R(XMM5));
      PAND(XMM6, MConst(s_all_words));
      PANDN(XMM5, R(XMM0));
      POR(XMM6, R(XMM5));
      MOVDQA(XMM0, R(XMM6));
      PANDN(XMM4, R(XMM0));
      MOVDQA(XMM0, R(XMM4));
      PANDN(XMM2, R(XMM0));
      MOVDQA(XMM0, R(XMM2));
    }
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

  case 526: case 590: case 654: case 718:     // signed unpack byte/halfword
    FALLBACK_IF(!cpu_info.bSSE4_1);
    MOVDQA(XMM0, R(XMM1));
    if (decoded_op == 526 || decoded_op == 590)
      PSRLDQ(XMM0, 8);
    if (decoded_op == 526 || decoded_op == 654)
      PMOVSXBW(XMM0, R(XMM0));
    else
      PMOVSXWD(XMM0, R(XMM0));
    break;

  case 14: case 78: case 142: case 206:       // unsigned packs
  case 270: case 334: case 398: case 462:     // signed-source saturating packs
  {
    FALLBACK_IF(!cpu_info.bSSE4_1);
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    RCX64Reg xmm3_guard = fpr.Scratch(XMM3);
    const bool word_to_half = decoded_op == 78 || decoded_op == 206 || decoded_op == 334 ||
                              decoded_op == 462;
    const bool saturating = decoded_op != 14 && decoded_op != 78;
    MOVDQA(XMM2, R(XMM0));
    MOVDQA(XMM3, R(XMM1));
    if (!saturating)
    {
      if (word_to_half)
      {
        PAND(XMM0, MConst(s_u16_max_word));
        PAND(XMM1, MConst(s_u16_max_word));
      }
      else
      {
        PAND(XMM0, MConst(s_u8_max_half));
        PAND(XMM1, MConst(s_u8_max_half));
      }
    }
    else if (decoded_op == 142)
    {
      PMINUW(XMM0, MConst(s_u8_max_half));
      PMINUW(XMM1, MConst(s_u8_max_half));
    }
    else if (decoded_op == 206)
    {
      PMINUD(XMM0, MConst(s_u16_max_word));
      PMINUD(XMM1, MConst(s_u16_max_word));
    }
    else if (decoded_op == 270)
    {
      PMAXSW(XMM0, MConst(s_zero_words));
      PMAXSW(XMM1, MConst(s_zero_words));
      PMINSW(XMM0, MConst(s_u8_max_half));
      PMINSW(XMM1, MConst(s_u8_max_half));
    }
    else if (decoded_op == 334)
    {
      PMAXSD(XMM0, MConst(s_zero_words));
      PMAXSD(XMM1, MConst(s_zero_words));
      PMINSD(XMM0, MConst(s_u16_max_word));
      PMINSD(XMM1, MConst(s_u16_max_word));
    }
    else if (decoded_op == 398)
    {
      PMAXSW(XMM0, MConst(s_s8_min_half));
      PMAXSW(XMM1, MConst(s_s8_min_half));
      PMINSW(XMM0, MConst(s_s8_max_half));
      PMINSW(XMM1, MConst(s_s8_max_half));
    }
    else
    {
      PMAXSD(XMM0, MConst(s_s16_min_word));
      PMAXSD(XMM1, MConst(s_s16_min_word));
      PMINSD(XMM0, MConst(s_s16_max_word));
      PMINSD(XMM1, MConst(s_s16_max_word));
    }
    if (saturating)
    {
      if (word_to_half)
      {
        PCMPEQD(XMM2, R(XMM0));
        PCMPEQD(XMM3, R(XMM1));
      }
      else
      {
        PCMPEQW(XMM2, R(XMM0));
        PCMPEQW(XMM3, R(XMM1));
      }
      PAND(XMM2, R(XMM3));
      PMOVMSKB(RSCRATCH, R(XMM2));
      CMP(32, R(RSCRATCH), Imm32(0xffff));
      FixupBranch no_saturation = J_CC(CC_E, Jump::Near);
      OR(32, PPCSTATE(vscr), Imm8(1));
      SetJumpTarget(no_saturation);
    }
    if (word_to_half)
    {
      if (decoded_op == 462)
        PACKSSDW(XMM1, R(XMM0));
      else
        PACKUSDW(XMM1, R(XMM0));
    }
    else
    {
      if (decoded_op == 398)
        PACKSSWB(XMM1, R(XMM0));
      else
        PACKUSWB(XMM1, R(XMM0));
    }
    MOVDQA(XMM0, R(XMM1));
    break;
  }
  case 782:                                   // vpkpx
  {
    FALLBACK_IF(!cpu_info.bSSE4_1);
    RCX64Reg scratch_guard = gpr.Scratch(RSCRATCH_EXTRA);
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    PXOR(XMM2, R(XMM2));
    for (size_t lane = 0; lane < 8; ++lane)
    {
      const X64Reg source = lane < 4 ? XMM1 : XMM0;
      PEXTRD(RSCRATCH, R(source), static_cast<u8>(lane & 3));
      MOV(32, R(RSCRATCH_EXTRA), R(RSCRATCH));
      SHR(32, R(RSCRATCH), Imm8(9));
      AND(32, R(RSCRATCH), Imm32(0xfc00));
      SHR(32, R(RSCRATCH_EXTRA), Imm8(6));
      AND(32, R(RSCRATCH_EXTRA), Imm32(0x03e0));
      OR(32, R(RSCRATCH), R(RSCRATCH_EXTRA));
      PEXTRD(RSCRATCH_EXTRA, R(source), static_cast<u8>(lane & 3));
      SHR(32, R(RSCRATCH_EXTRA), Imm8(3));
      AND(32, R(RSCRATCH_EXTRA), Imm8(0x1f));
      OR(32, R(RSCRATCH), R(RSCRATCH_EXTRA));
      PINSRW(XMM2, R(RSCRATCH), static_cast<u8>(lane));
    }
    MOVDQA(XMM0, R(XMM2));
    break;
  }
  case 846: case 974:                         // vupkhpx/vupklpx
  {
    FALLBACK_IF(!cpu_info.bSSE4_1);
    RCX64Reg scratch_guard = gpr.Scratch(RSCRATCH_EXTRA);
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    PXOR(XMM2, R(XMM2));
    const u8 start = decoded_op == 846 ? 4 : 0;
    for (u8 lane = 0; lane < 4; ++lane)
    {
      PEXTRW(RSCRATCH, R(XMM1), start + lane);
      MOV(32, R(RSCRATCH_EXTRA), R(RSCRATCH));
      AND(32, R(RSCRATCH_EXTRA), Imm32(0x8000));
      NEG(32, R(RSCRATCH_EXTRA));
      AND(32, R(RSCRATCH_EXTRA), Imm32(0xff000000));
      SHL(32, R(RSCRATCH), Imm8(6));
      AND(32, R(RSCRATCH), Imm32(0x001f0000));
      OR(32, R(RSCRATCH), R(RSCRATCH_EXTRA));
      PEXTRW(RSCRATCH_EXTRA, R(XMM1), start + lane);
      SHL(32, R(RSCRATCH_EXTRA), Imm8(3));
      AND(32, R(RSCRATCH_EXTRA), Imm32(0x00001f00));
      OR(32, R(RSCRATCH), R(RSCRATCH_EXTRA));
      PEXTRW(RSCRATCH_EXTRA, R(XMM1), start + lane);
      AND(32, R(RSCRATCH_EXTRA), Imm8(0x1f));
      OR(32, R(RSCRATCH), R(RSCRATCH_EXTRA));
      PINSRD(XMM2, R(RSCRATCH), lane);
    }
    MOVDQA(XMM0, R(XMM2));
    break;
  }
  case 1544: case 1800: case 1608: case 1672: case 1928:
  {
    FALLBACK_IF(!cpu_info.bSSE4_1);
    RCX64Reg scratch_guard = gpr.Scratch(RSCRATCH_EXTRA);
    RCX64Reg xmm2_guard = fpr.Scratch(XMM2);
    PXOR(XMM2, R(XMM2));
    const auto clamp_signed_word = [&] {
      CMP(64, R(RSCRATCH), Imm32(INT32_MAX));
      FixupBranch not_high = J_CC(CC_LE, Jump::Near);
      MOV(32, R(RSCRATCH), Imm32(INT32_MAX));
      OR(32, PPCSTATE(vscr), Imm8(1));
      FixupBranch clipped = J(Jump::Near);
      SetJumpTarget(not_high);
      CMP(64, R(RSCRATCH), Imm32(INT32_MIN));
      FixupBranch not_low = J_CC(CC_GE, Jump::Near);
      MOV(32, R(RSCRATCH), Imm32(static_cast<u32>(INT32_MIN)));
      OR(32, PPCSTATE(vscr), Imm8(1));
      SetJumpTarget(not_low);
      SetJumpTarget(clipped);
    };
    const auto clamp_unsigned_word = [&] {
      MOV(64, R(RSCRATCH2), Imm64(UINT32_MAX));
      CMP(64, R(RSCRATCH), R(RSCRATCH2));
      FixupBranch in_range = J_CC(CC_BE, Jump::Near);
      MOV(32, R(RSCRATCH), Imm32(UINT32_MAX));
      OR(32, PPCSTATE(vscr), Imm8(1));
      SetJumpTarget(in_range);
    };

    if (decoded_op == 1544 || decoded_op == 1800)
    {
      for (u8 arch_word = 0; arch_word < 4; ++arch_word)
      {
        const u8 host_word = 3 - arch_word;
        PEXTRD(RSCRATCH, R(XMM1), host_word);
        if (decoded_op == 1544)
          MOVZX(64, 32, RSCRATCH, R(RSCRATCH));
        else
          MOVSX(64, 32, RSCRATCH, R(RSCRATCH));
        for (u8 byte = 0; byte < 4; ++byte)
        {
          const u8 host_byte = 15 - (arch_word * 4 + byte);
          PEXTRB(RSCRATCH_EXTRA, R(XMM0), host_byte);
          if (decoded_op == 1800)
            MOVSX(64, 8, RSCRATCH_EXTRA, R(RSCRATCH_EXTRA));
          else
            MOVZX(64, 8, RSCRATCH_EXTRA, R(RSCRATCH_EXTRA));
          ADD(64, R(RSCRATCH), R(RSCRATCH_EXTRA));
        }
        if (decoded_op == 1544) clamp_unsigned_word(); else clamp_signed_word();
        PINSRD(XMM2, R(RSCRATCH), host_word);
      }
    }
    else if (decoded_op == 1608)
    {
      for (u8 arch_word = 0; arch_word < 4; ++arch_word)
      {
        const u8 host_word = 3 - arch_word;
        PEXTRD(RSCRATCH, R(XMM1), host_word);
        MOVSX(64, 32, RSCRATCH, R(RSCRATCH));
        for (u8 half = 0; half < 2; ++half)
        {
          const u8 host_half = 7 - (arch_word * 2 + half);
          PEXTRW(RSCRATCH_EXTRA, R(XMM0), host_half);
          MOVSX(64, 16, RSCRATCH_EXTRA, R(RSCRATCH_EXTRA));
          ADD(64, R(RSCRATCH), R(RSCRATCH_EXTRA));
        }
        clamp_signed_word();
        PINSRD(XMM2, R(RSCRATCH), host_word);
      }
    }
    else if (decoded_op == 1672)
    {
      for (const u8 arch_word : {u8{1}, u8{3}})
      {
        const u8 host_word = 3 - arch_word;
        PEXTRD(RSCRATCH, R(XMM1), host_word);
        MOVSX(64, 32, RSCRATCH, R(RSCRATCH));
        for (u8 source = arch_word - 1; source <= arch_word; ++source)
        {
          PEXTRD(RSCRATCH_EXTRA, R(XMM0), 3 - source);
          MOVSX(64, 32, RSCRATCH_EXTRA, R(RSCRATCH_EXTRA));
          ADD(64, R(RSCRATCH), R(RSCRATCH_EXTRA));
        }
        clamp_signed_word();
        PINSRD(XMM2, R(RSCRATCH), host_word);
      }
    }
    else
    {
      PEXTRD(RSCRATCH, R(XMM1), 0);
      MOVSX(64, 32, RSCRATCH, R(RSCRATCH));
      for (u8 host_word = 0; host_word < 4; ++host_word)
      {
        PEXTRD(RSCRATCH_EXTRA, R(XMM0), host_word);
        MOVSX(64, 32, RSCRATCH_EXTRA, R(RSCRATCH_EXTRA));
        ADD(64, R(RSCRATCH), R(RSCRATCH_EXTRA));
      }
      clamp_signed_word();
      PINSRD(XMM2, R(RSCRATCH), 0);
    }
    MOVDQA(XMM0, R(XMM2));
    break;
  }

  case 1540:                                  // mfvscr
    PXOR(XMM0, R(XMM0));
    MOV(32, R(RSCRATCH), PPCSTATE(vscr));
    AND(32, R(RSCRATCH), Imm32(0x00010001));
    MOVD_xmm(XMM0, R(RSCRATCH));
    break;
  case 1604:                                  // mtvscr
    MOVD_xmm(R(RSCRATCH), XMM1);
    AND(32, R(RSCRATCH), Imm32(0x00010001));
    MOV(32, PPCSTATE(vscr), R(RSCRATCH));
    MOV(8, PPCSTATE(vector_used), Imm8(1));
    return;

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
    FallBackToInterpreter(inst);
    return;
  }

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

void Jit64::EnterVectorFloatMode()
{
  if (m_vector_float_mode)
    return;
  MOV(32, R(RSCRATCH), PPCSTATE(vscr));
  SHR(32, R(RSCRATCH), Imm8(16));
  AND(32, R(RSCRATCH), Imm8(1));
  MOV(64, R(RSCRATCH2), ImmPtr(s_vector_mxcsr.data()));
  LDMXCSR(MComplex(RSCRATCH2, RSCRATCH, SCALE_4, 0));
  m_vector_float_mode = true;
}

void Jit64::LeaveVectorFloatMode()
{
  if (!m_vector_float_mode)
    return;
  MOV(32, R(RSCRATCH), PPCSTATE(fpscr));
  UpdateMXCSR();
  m_vector_float_mode = false;
}

#undef PPCSTATE_VR
