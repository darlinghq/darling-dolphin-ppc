// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/Jit64/Jit.h"

#include <array>

#include "Common/CPUDetect.h"
#include "Common/x64Emitter.h"
#include "Core/PowerPC/Jit64Common/Jit64PowerPCState.h"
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

  switch (op)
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

  case 6:                                     // vcmpequb (non-record)
    FALLBACK_IF(inst.hex & 0x400);
    PCMPEQB(XMM0, R(XMM1));
    break;
  case 70:                                    // vcmpequh (non-record)
    FALLBACK_IF(inst.hex & 0x400);
    PCMPEQW(XMM0, R(XMM1));
    break;
  case 134:                                   // vcmpequw (non-record)
    FALLBACK_IF(inst.hex & 0x400);
    PCMPEQD(XMM0, R(XMM1));
    break;
  case 774:                                   // vcmpgtsb (non-record)
    FALLBACK_IF(inst.hex & 0x400);
    PCMPGTB(XMM0, R(XMM1));
    break;
  case 838:                                   // vcmpgtsh (non-record)
    FALLBACK_IF(inst.hex & 0x400);
    PCMPGTW(XMM0, R(XMM1));
    break;
  case 902:                                   // vcmpgtsw (non-record)
    FALLBACK_IF(inst.hex & 0x400);
    PCMPGTD(XMM0, R(XMM1));
    break;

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

  MOVDQU(PPCSTATE_VR(d), XMM0);
  MOV(8, PPCSTATE(vector_used), Imm8(1));
}

#undef PPCSTATE_VR
