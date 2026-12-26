// Copyright 2008 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/Interpreter/Interpreter.h"

#include <bit>
#include <cmath>
#include <utility>

#include "Common/CommonTypes.h"
#include "Common/FloatUtils.h"
#include "Core/PowerPC/Gekko.h"
#include "Core/PowerPC/Interpreter/Interpreter_FPUtils.h"
#include "Core/PowerPC/PowerPC.h"

namespace
{
// Apply current rounding mode
enum class RoundingMode
{
  Nearest = 0b00,
  TowardsZero = 0b01,
  TowardsPositiveInfinity = 0b10,
  TowardsNegativeInfinity = 0b11
};

void SetFI(PowerPC::PowerPCState& ppc_state, u32 FI)
{
  if (FI != 0)
  {
    SetFPException(ppc_state, FPSCR_XX);
  }
  ppc_state.fpscr.FI = FI;
}

double ScaleByPowerOfTwo(double value, int exponent)
{
  return value * std::bit_cast<double>(u64(1023 + exponent) << Common::DOUBLE_FRAC_WIDTH);
}

// Round a number to an integer in the same direction as the CPU rounding mode,
// without setting any CPU flags or being careful about NaNs
double RoundToIntegerMode(double number)
{
  // This value is 2^52 -- The first number in which double precision floating point
  // numbers can only store subsequent integers, and no longer any decimals
  // This keeps the sign of the unrounded value because it needs to scale it
  // upwards when added
  const double int_precision = std::copysign(4503599627370496.0, number);

  // By adding this value to the original number,
  // it will be forced to decide a integer to round to
  // This rounding will be the same as the CPU rounding mode
  return (number + int_precision) - int_precision;
}

// Note that the convert to integer operation is defined
// in Appendix C.4.2 in PowerPC Microprocessor Family:
// The Programming Environments Manual for 32 and 64-bit Microprocessors
void ConvertToInteger(PowerPC::PowerPCState& ppc_state, UGeckoInstruction inst,
                      RoundingMode rounding_mode)
{
  const double b = ppc_state.ps[inst.FB].PS0AsDouble();
  double rounded;
  u32 value;
  bool exception_occurred = false;

  // To reduce complexity, this takes in a rounding mode in a switch case,
  // rather than always judging based on the emulated CPU rounding mode
  switch (rounding_mode)
  {
  case RoundingMode::Nearest:
    // On generic platforms, the rounding should be assumed to be ties to even
    // For targeted platforms this would work for any rounding mode,
    // but it's mainly just kept in to replace roundeven,
    // due to its lack in the C++17 (and possible lack for future versions)
    rounded = RoundToIntegerMode(b);
    break;
  case RoundingMode::TowardsZero:
    rounded = std::trunc(b);
    break;
  case RoundingMode::TowardsPositiveInfinity:
    rounded = std::ceil(b);
    break;
  case RoundingMode::TowardsNegativeInfinity:
    rounded = std::floor(b);
    break;
  default:
    std::unreachable();
  }

  if (std::isnan(b))
  {
    if (Common::IsSNAN(b))
      SetFPException(ppc_state, FPSCR_VXSNAN);

    value = 0x80000000;
    SetFPException(ppc_state, FPSCR_VXCVI);
    exception_occurred = true;
  }
  else if (rounded >= static_cast<double>(0x80000000))
  {
    // Positive large operand or +inf
    value = 0x7fffffff;
    SetFPException(ppc_state, FPSCR_VXCVI);
    exception_occurred = true;
  }
  else if (rounded < -static_cast<double>(0x80000000))
  {
    // Negative large operand or -inf
    value = 0x80000000;
    SetFPException(ppc_state, FPSCR_VXCVI);
    exception_occurred = true;
  }
  else
  {
    s32 signed_value = static_cast<s32>(rounded);
    value = static_cast<u32>(signed_value);
    const double di = static_cast<double>(signed_value);
    if (di == b)
    {
      ppc_state.fpscr.ClearFIFR();
    }
    else
    {
      // Also sets FPSCR[XX]
      SetFI(ppc_state, 1);
      ppc_state.fpscr.FR = fabs(di) > fabs(b);
    }
  }

  if (exception_occurred)
  {
    ppc_state.fpscr.ClearFIFR();
  }

  if (!exception_occurred || ppc_state.fpscr.VE == 0)
  {
    // Based on HW tests
    // FPRF is not affected
    u64 result = 0xfff8000000000000ull | value;
    if (value == 0 && std::signbit(b))
      result |= 0x100000000ull;

    ppc_state.ps[inst.FD].SetPS0(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}
}  // Anonymous namespace

void Interpreter::Helper_FloatCompareOrdered(PowerPC::PowerPCState& ppc_state,
                                             UGeckoInstruction inst, double fa, double fb)
{
  FPCC compare_result;

  if (std::isnan(fa) || std::isnan(fb))
  {
    compare_result = FPCC::FU;
    if (Common::IsSNAN(fa) || Common::IsSNAN(fb))
    {
      SetFPException(ppc_state, FPSCR_VXSNAN);
      if (ppc_state.fpscr.VE == 0)
      {
        SetFPException(ppc_state, FPSCR_VXVC);
      }
    }
    else  // QNaN
    {
      SetFPException(ppc_state, FPSCR_VXVC);
    }
  }
  else if (fa < fb)
  {
    compare_result = FPCC::FL;
  }
  else if (fa > fb)
  {
    compare_result = FPCC::FG;
  }
  else  // Equals
  {
    compare_result = FPCC::FE;
  }

  const u32 compare_value = static_cast<u32>(compare_result);

  // Clear and set the FPCC bits accordingly.
  ppc_state.MaterializeFPRF();
  ppc_state.fpscr.FPRF = (ppc_state.fpscr.FPRF & ~(FPCC_MASK >> FPRF_SHIFT)) | compare_value;

  ppc_state.cr.SetField(inst.CRFD, compare_value);
}

void Interpreter::Helper_FloatCompareUnordered(PowerPC::PowerPCState& ppc_state,
                                               UGeckoInstruction inst, double fa, double fb)
{
  FPCC compare_result;

  if (std::isnan(fa) || std::isnan(fb))
  {
    compare_result = FPCC::FU;

    if (Common::IsSNAN(fa) || Common::IsSNAN(fb))
    {
      SetFPException(ppc_state, FPSCR_VXSNAN);
    }
  }
  else if (fa < fb)
  {
    compare_result = FPCC::FL;
  }
  else if (fa > fb)
  {
    compare_result = FPCC::FG;
  }
  else  // Equals
  {
    compare_result = FPCC::FE;
  }

  const u32 compare_value = static_cast<u32>(compare_result);

  // Clear and set the FPCC bits accordingly.
  ppc_state.MaterializeFPRF();
  ppc_state.fpscr.FPRF = (ppc_state.fpscr.FPRF & ~(FPCC_MASK >> FPRF_SHIFT)) | compare_value;

  ppc_state.cr.SetField(inst.CRFD, compare_value);
}

void Interpreter::fcmpo(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];

  Helper_FloatCompareOrdered(ppc_state, inst, a.PS0AsDouble(), b.PS0AsDouble());
}

void Interpreter::fcmpu(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];

  Helper_FloatCompareUnordered(ppc_state, inst, a.PS0AsDouble(), b.PS0AsDouble());
}

void Interpreter::fctiwx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  ConvertToInteger(ppc_state, inst, static_cast<RoundingMode>(ppc_state.fpscr.RN.Value()));
}

void Interpreter::fctiwzx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  ConvertToInteger(ppc_state, inst, RoundingMode::TowardsZero);
}

void Interpreter::fmrx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  ppc_state.ps[inst.FD].SetPS0(ppc_state.ps[inst.FB].PS0AsU64());

  // This is a binary instruction. Does not alter FPSCR
  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fabsx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  ppc_state.ps[inst.FD].SetPS0(fabs(ppc_state.ps[inst.FB].PS0AsDouble()));

  // This is a binary instruction. Does not alter FPSCR
  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fnabsx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  ppc_state.ps[inst.FD].SetPS0(ppc_state.ps[inst.FB].PS0AsU64() | (UINT64_C(1) << 63));

  // This is a binary instruction. Does not alter FPSCR
  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fnegx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  ppc_state.ps[inst.FD].SetPS0(ppc_state.ps[inst.FB].PS0AsU64() ^ (UINT64_C(1) << 63));

  // This is a binary instruction. Does not alter FPSCR
  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fselx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];
  const auto& c = ppc_state.ps[inst.FC];

  ppc_state.ps[inst.FD].SetPS0((a.PS0AsDouble() >= -0.0) ? c.PS0AsDouble() : b.PS0AsDouble());

  // This is a binary instruction. Does not alter FPSCR
  if (inst.Rc)
    ppc_state.UpdateCR1();
}

// !!! warning !!!
// PS1 must be set to the value of PS0 or DragonballZ will be f**ked up
// PS1 is said to be undefined
void Interpreter::frspx(Interpreter& interpreter, UGeckoInstruction inst)  // round to single
{
  auto& ppc_state = interpreter.m_ppc_state;
  const double b = ppc_state.ps[inst.FB].PS0AsDouble();
  const float rounded = ForceSingle(ppc_state.fpscr, b);

  if (std::isnan(b))
  {
    const bool is_snan = Common::IsSNAN(b);

    if (is_snan)
      SetFPException(ppc_state, FPSCR_VXSNAN);

    if (!is_snan || ppc_state.fpscr.VE == 0)
    {
      ppc_state.ps[inst.FD].Fill(rounded);
      ppc_state.UpdateFPRFSingle(rounded);
    }

    ppc_state.fpscr.ClearFIFR();
  }
  else
  {
    // Book I Appendix A.1 (Round to Single-Precision Model), on the result rounded with an
    // unbounded exponent: overflow is an exponent of 128 or more, underflow is a tiny operand
    // (below 2^-126, before rounding) that loses accuracy, or any tiny operand when UE=1.
    // An enabled exception stores the rounded result scaled by 2^-192 (overflow) or 2^192
    // (underflow); a disabled one stores the cast.
    bool scaled = false;
    int scale = 0;
    u32 flag = 0;
    UnboundedSingle unbounded{};
    if (b != 0.0 && !std::isinf(b))
    {
      unbounded = RoundToSingleUnbounded(b);
      const bool overflow = unbounded.exponent + (std::fabs(unbounded.rounded) >= 2.0) >= 128;
      const bool tiny = unbounded.exponent < -126;
      if (overflow)
      {
        flag = FPSCR_OX;
        scaled = ppc_state.fpscr.OE;
        scale = -192;
      }
      else if (tiny && (ppc_state.fpscr.UE || b != rounded))
      {
        flag = FPSCR_UX;
        scaled = ppc_state.fpscr.UE;
        scale = 192;
      }
    }

    if (flag != 0)
      SetFPException(ppc_state, flag);

    if (scaled)
    {
      const double result = ScaleByPowerOfTwo(unbounded.rounded, unbounded.exponent + scale);
      SetFI(ppc_state, unbounded.rounded != unbounded.m);
      ppc_state.fpscr.FR = std::fabs(unbounded.rounded) > std::fabs(unbounded.m);
      ppc_state.UpdateFPRFDouble(result);
      ppc_state.ps[inst.FD].Fill(result);
    }
    else
    {
      SetFI(ppc_state, b != rounded);
      ppc_state.fpscr.FR = fabs(rounded) > fabs(b);
      ppc_state.UpdateFPRFSingle(rounded);
      ppc_state.ps[inst.FD].Fill(rounded);
    }
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fmulx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& c = ppc_state.ps[inst.FC];

  const FPResult product = NI_mul(ppc_state, a.PS0AsDouble(), c.PS0AsDouble());

  if (ppc_state.fpscr.VE == 0 || product.HasNoInvalidExceptions())
  {
    ppc_state.fpscr.FI = 0;  // are these flags important?
    ppc_state.fpscr.FR = 0;
    const double result =
        CheckOverUnderflow(ppc_state, ArithOp::Mul, a.PS0AsDouble(), c.PS0AsDouble(),
                           ForceDouble(ppc_state.fpscr, product.value));

    ppc_state.ps[inst.FD].SetPS0(result);
    ppc_state.UpdateFPRFDouble(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}
void Interpreter::fmulsx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& c = ppc_state.ps[inst.FC];

  const double c_value = Force25Bit(c.PS0AsDouble());
  const FPResult product = NI_mul(ppc_state, a.PS0AsDouble(), c_value);

  if (ppc_state.fpscr.VE == 0 || product.HasNoInvalidExceptions())
  {
    ppc_state.fpscr.FI = 0;
    ppc_state.fpscr.FR = 0;
    const float result = ForceSingle(
        ppc_state.fpscr, CheckOverUnderflow(ppc_state, ArithOp::Mul, a.PS0AsDouble(), c_value,
                                            product.value, 0.0, true));

    ppc_state.ps[inst.FD].Fill(result);
    ppc_state.UpdateFPRFSingle(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fmaddx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];
  const auto& c = ppc_state.ps[inst.FC];

  const FPResult product =
      NI_madd<false>(ppc_state, a.PS0AsDouble(), c.PS0AsDouble(), b.PS0AsDouble());

  if (ppc_state.fpscr.VE == 0 || product.HasNoInvalidExceptions())
  {
    const double result =
        CheckOverUnderflow(ppc_state, ArithOp::Madd, a.PS0AsDouble(), c.PS0AsDouble(),
                           ForceDouble(ppc_state.fpscr, product.value), b.PS0AsDouble());
    ppc_state.ps[inst.FD].SetPS0(result);
    ppc_state.UpdateFPRFDouble(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fmaddsx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];
  const auto& c = ppc_state.ps[inst.FC];

  const FPResult product =
      NI_madd<true>(ppc_state, a.PS0AsDouble(), c.PS0AsDouble(), b.PS0AsDouble());

  if (ppc_state.fpscr.VE == 0 || product.HasNoInvalidExceptions())
  {
    ppc_state.fpscr.FI = product.value != ForceSingle(ppc_state.fpscr, product.value);
    ppc_state.fpscr.FR = 0;
    const float result = ForceSingle(
        ppc_state.fpscr,
        CheckOverUnderflow(ppc_state, ArithOp::Madd, a.PS0AsDouble(), Force25Bit(c.PS0AsDouble()),
                           product.value, b.PS0AsDouble(), true));

    ppc_state.ps[inst.FD].Fill(result);
    ppc_state.UpdateFPRFSingle(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

// An ordinary inexact result never sets XX or FR (as upstream, on every core): fadd, fsub, fdiv
// and fmadd leave FI and FR alone, fmul and fmuls clear them, fmadds sets FI. See the pinning test.
void Interpreter::faddx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];

  const FPResult sum = NI_add(ppc_state, a.PS0AsDouble(), b.PS0AsDouble());

  if (ppc_state.fpscr.VE == 0 || sum.HasNoInvalidExceptions())
  {
    const double result =
        CheckOverUnderflow(ppc_state, ArithOp::Add, a.PS0AsDouble(), b.PS0AsDouble(),
                           ForceDouble(ppc_state.fpscr, sum.value));
    ppc_state.ps[inst.FD].SetPS0(result);
    ppc_state.UpdateFPRFDouble(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}
void Interpreter::faddsx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];

  const FPResult sum = NI_add(ppc_state, a.PS0AsDouble(), b.PS0AsDouble());

  if (ppc_state.fpscr.VE == 0 || sum.HasNoInvalidExceptions())
  {
    const float result = ForceSingle(
        ppc_state.fpscr, CheckOverUnderflow(ppc_state, ArithOp::Add, a.PS0AsDouble(),
                                            b.PS0AsDouble(), sum.value, 0.0, true));
    ppc_state.ps[inst.FD].Fill(result);
    ppc_state.UpdateFPRFSingle(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fdivx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];

  const FPResult quotient = NI_div(ppc_state, a.PS0AsDouble(), b.PS0AsDouble());
  const bool not_divide_by_zero = ppc_state.fpscr.ZE == 0 || quotient.exception != FPSCR_ZX;
  const bool not_invalid = ppc_state.fpscr.VE == 0 || quotient.HasNoInvalidExceptions();

  if (not_divide_by_zero && not_invalid)
  {
    const double result =
        CheckOverUnderflow(ppc_state, ArithOp::Div, a.PS0AsDouble(), b.PS0AsDouble(),
                           ForceDouble(ppc_state.fpscr, quotient.value));
    ppc_state.ps[inst.FD].SetPS0(result);
    ppc_state.UpdateFPRFDouble(result);
  }

  // FR,FI,OX,UX???
  if (inst.Rc)
    ppc_state.UpdateCR1();
}
void Interpreter::fdivsx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];

  const FPResult quotient = NI_div(ppc_state, a.PS0AsDouble(), b.PS0AsDouble());
  const bool not_divide_by_zero = ppc_state.fpscr.ZE == 0 || quotient.exception != FPSCR_ZX;
  const bool not_invalid = ppc_state.fpscr.VE == 0 || quotient.HasNoInvalidExceptions();

  if (not_divide_by_zero && not_invalid)
  {
    const float result = ForceSingle(
        ppc_state.fpscr, CheckOverUnderflow(ppc_state, ArithOp::Div, a.PS0AsDouble(),
                                            b.PS0AsDouble(), quotient.value, 0.0, true));
    ppc_state.ps[inst.FD].Fill(result);
    ppc_state.UpdateFPRFSingle(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fsqrtx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const FPResult root = NI_sqrt(ppc_state, ppc_state.ps[inst.FB].PS0AsDouble());

  if (ppc_state.fpscr.VE == 0 || root.HasNoInvalidExceptions())
  {
    const double result = ForceDouble(ppc_state.fpscr, root.value);
    ppc_state.ps[inst.FD].SetPS0(result);
    ppc_state.UpdateFPRFDouble(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fsqrtsx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const FPResult root = NI_sqrt(ppc_state, ppc_state.ps[inst.FB].PS0AsDouble());

  if (ppc_state.fpscr.VE == 0 || root.HasNoInvalidExceptions())
  {
    const float result = ForceSingle(ppc_state.fpscr, root.value);
    ppc_state.ps[inst.FD].Fill(result);
    ppc_state.UpdateFPRFSingle(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

// Single precision only.
void Interpreter::fresx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const double b = ppc_state.ps[inst.FB].PS0AsDouble();

  const auto compute_result = [&ppc_state, inst](double value) {
    const double result = Common::ApproximateReciprocal(value);
    ppc_state.ps[inst.FD].Fill(result);
    ppc_state.UpdateFPRFSingle(float(result));
  };

  if (b == 0.0)
  {
    SetFPException(ppc_state, FPSCR_ZX);
    ppc_state.fpscr.ClearFIFR();

    // Under NI a denormal compares equal to zero; the result must come from the signed zero
    if (ppc_state.fpscr.ZE == 0)
      compute_result(std::copysign(0.0, b));
  }
  else if (Common::IsSNAN(b))
  {
    SetFPException(ppc_state, FPSCR_VXSNAN);
    ppc_state.fpscr.ClearFIFR();

    if (ppc_state.fpscr.VE == 0)
      compute_result(b);
  }
  else
  {
    if (std::isnan(b) || std::isinf(b))
      ppc_state.fpscr.ClearFIFR();

    compute_result(b);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::frsqrtex(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const double b = ppc_state.ps[inst.FB].PS0AsDouble();

  const auto compute_result = [&ppc_state, inst](double value) {
    const double result = Common::ApproximateReciprocalSquareRoot(value);
    ppc_state.ps[inst.FD].SetPS0(result);
    ppc_state.UpdateFPRFDouble(result);
  };

  if (b < 0.0)
  {
    SetFPException(ppc_state, FPSCR_VXSQRT);
    ppc_state.fpscr.ClearFIFR();

    if (ppc_state.fpscr.VE == 0)
      compute_result(b);
  }
  else if (b == 0.0)
  {
    SetFPException(ppc_state, FPSCR_ZX);
    ppc_state.fpscr.ClearFIFR();

    // Under NI a denormal compares equal to zero; the result must come from the signed zero
    if (ppc_state.fpscr.ZE == 0)
      compute_result(std::copysign(0.0, b));
  }
  else if (Common::IsSNAN(b))
  {
    SetFPException(ppc_state, FPSCR_VXSNAN);
    ppc_state.fpscr.ClearFIFR();

    if (ppc_state.fpscr.VE == 0)
      compute_result(b);
  }
  else
  {
    if (std::isnan(b) || std::isinf(b))
      ppc_state.fpscr.ClearFIFR();

    compute_result(b);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fmsubx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];
  const auto& c = ppc_state.ps[inst.FC];

  const FPResult product =
      NI_msub<false>(ppc_state, a.PS0AsDouble(), c.PS0AsDouble(), b.PS0AsDouble());

  if (ppc_state.fpscr.VE == 0 || product.HasNoInvalidExceptions())
  {
    const double result =
        CheckOverUnderflow(ppc_state, ArithOp::Msub, a.PS0AsDouble(), c.PS0AsDouble(),
                           ForceDouble(ppc_state.fpscr, product.value), b.PS0AsDouble());
    ppc_state.ps[inst.FD].SetPS0(result);
    ppc_state.UpdateFPRFDouble(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fmsubsx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];
  const auto& c = ppc_state.ps[inst.FC];

  const FPResult product =
      NI_msub<true>(ppc_state, a.PS0AsDouble(), c.PS0AsDouble(), b.PS0AsDouble());

  if (ppc_state.fpscr.VE == 0 || product.HasNoInvalidExceptions())
  {
    const float result = ForceSingle(
        ppc_state.fpscr,
        CheckOverUnderflow(ppc_state, ArithOp::Msub, a.PS0AsDouble(), Force25Bit(c.PS0AsDouble()),
                           product.value, b.PS0AsDouble(), true));
    ppc_state.ps[inst.FD].Fill(result);
    ppc_state.UpdateFPRFSingle(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fnmaddx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];
  const auto& c = ppc_state.ps[inst.FC];

  const FPResult product =
      NI_madd<false>(ppc_state, a.PS0AsDouble(), c.PS0AsDouble(), b.PS0AsDouble());

  if (ppc_state.fpscr.VE == 0 || product.HasNoInvalidExceptions())
  {
    const double tmp =
        CheckOverUnderflow(ppc_state, ArithOp::Madd, a.PS0AsDouble(), c.PS0AsDouble(),
                           ForceDouble(ppc_state.fpscr, product.value), b.PS0AsDouble());
    const double result = std::isnan(tmp) ? tmp : -tmp;

    ppc_state.ps[inst.FD].SetPS0(result);
    ppc_state.UpdateFPRFDouble(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fnmaddsx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];
  const auto& c = ppc_state.ps[inst.FC];

  const FPResult product =
      NI_madd<true>(ppc_state, a.PS0AsDouble(), c.PS0AsDouble(), b.PS0AsDouble());

  if (ppc_state.fpscr.VE == 0 || product.HasNoInvalidExceptions())
  {
    const float tmp = ForceSingle(
        ppc_state.fpscr,
        CheckOverUnderflow(ppc_state, ArithOp::Madd, a.PS0AsDouble(), Force25Bit(c.PS0AsDouble()),
                           product.value, b.PS0AsDouble(), true));
    const float result = std::isnan(tmp) ? tmp : -tmp;

    ppc_state.ps[inst.FD].Fill(result);
    ppc_state.UpdateFPRFSingle(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fnmsubx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];
  const auto& c = ppc_state.ps[inst.FC];

  const FPResult product =
      NI_msub<false>(ppc_state, a.PS0AsDouble(), c.PS0AsDouble(), b.PS0AsDouble());

  if (ppc_state.fpscr.VE == 0 || product.HasNoInvalidExceptions())
  {
    const double tmp =
        CheckOverUnderflow(ppc_state, ArithOp::Msub, a.PS0AsDouble(), c.PS0AsDouble(),
                           ForceDouble(ppc_state.fpscr, product.value), b.PS0AsDouble());
    const double result = std::isnan(tmp) ? tmp : -tmp;

    ppc_state.ps[inst.FD].SetPS0(result);
    ppc_state.UpdateFPRFDouble(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fnmsubsx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];
  const auto& c = ppc_state.ps[inst.FC];

  const FPResult product =
      NI_msub<true>(ppc_state, a.PS0AsDouble(), c.PS0AsDouble(), b.PS0AsDouble());

  if (ppc_state.fpscr.VE == 0 || product.HasNoInvalidExceptions())
  {
    const float tmp = ForceSingle(
        ppc_state.fpscr,
        CheckOverUnderflow(ppc_state, ArithOp::Msub, a.PS0AsDouble(), Force25Bit(c.PS0AsDouble()),
                           product.value, b.PS0AsDouble(), true));
    const float result = std::isnan(tmp) ? tmp : -tmp;

    ppc_state.ps[inst.FD].Fill(result);
    ppc_state.UpdateFPRFSingle(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fsubx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];

  const FPResult difference = NI_sub(ppc_state, a.PS0AsDouble(), b.PS0AsDouble());

  if (ppc_state.fpscr.VE == 0 || difference.HasNoInvalidExceptions())
  {
    const double result =
        CheckOverUnderflow(ppc_state, ArithOp::Sub, a.PS0AsDouble(), b.PS0AsDouble(),
                           ForceDouble(ppc_state.fpscr, difference.value));
    ppc_state.ps[inst.FD].SetPS0(result);
    ppc_state.UpdateFPRFDouble(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}

void Interpreter::fsubsx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const auto& a = ppc_state.ps[inst.FA];
  const auto& b = ppc_state.ps[inst.FB];

  const FPResult difference = NI_sub(ppc_state, a.PS0AsDouble(), b.PS0AsDouble());

  if (ppc_state.fpscr.VE == 0 || difference.HasNoInvalidExceptions())
  {
    const float result = ForceSingle(
        ppc_state.fpscr, CheckOverUnderflow(ppc_state, ArithOp::Sub, a.PS0AsDouble(),
                                            b.PS0AsDouble(), difference.value, 0.0, true));
    ppc_state.ps[inst.FD].Fill(result);
    ppc_state.UpdateFPRFSingle(result);
  }

  if (inst.Rc)
    ppc_state.UpdateCR1();
}
