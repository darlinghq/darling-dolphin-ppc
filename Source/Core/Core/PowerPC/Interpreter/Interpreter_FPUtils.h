// Copyright 2009 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <limits>

#include "Common/CommonTypes.h"
#include "Common/FPURoundMode.h"
#include "Common/FloatUtils.h"
#include "Core/PowerPC/Gekko.h"
#include "Core/PowerPC/Interpreter/ExceptionUtils.h"
#include "Core/PowerPC/PowerPC.h"

constexpr double PPC_NAN = std::numeric_limits<double>::quiet_NaN();

// the 4 less-significand bits in FPSCR[FPRF]
enum class FPCC
{
  FL = 8,  // <
  FG = 4,  // >
  FE = 2,  // =
  FU = 1,  // ?
};

inline void CheckFPExceptions(PowerPC::PowerPCState& ppc_state)
{
  if (ppc_state.fpscr.FEX && (ppc_state.msr.FE0 || ppc_state.msr.FE1))
    GenerateProgramException(ppc_state, ProgramExceptionCause::FloatingPoint);
}

inline void UpdateFPExceptionSummary(PowerPC::PowerPCState& ppc_state)
{
  ppc_state.fpscr.VX = (ppc_state.fpscr.Hex & FPSCR_VX_ANY) != 0;
  ppc_state.fpscr.FEX = ((ppc_state.fpscr.Hex >> 22) & (ppc_state.fpscr.Hex & FPSCR_ANY_E)) != 0;

  CheckFPExceptions(ppc_state);
}

inline void SetFPException(PowerPC::PowerPCState& ppc_state, u32 mask)
{
  if ((ppc_state.fpscr.Hex & mask) != mask)
  {
    ppc_state.fpscr.FX = 1;
  }

  ppc_state.fpscr.Hex |= mask;
  UpdateFPExceptionSummary(ppc_state);
}

inline float ForceSingle(const UReg_FPSCR& fpscr, double value)
{
  if (fpscr.NI)
  {
    // Emulate a rounding quirk. If the conversion result before rounding is a subnormal single,
    // it's always flushed to zero, even if rounding would have caused it to become normal.

    constexpr u64 smallest_normal_single = 0x3810000000000000;
    const u64 value_without_sign =
        std::bit_cast<u64>(value) & (Common::DOUBLE_EXP | Common::DOUBLE_FRAC);

    if (value_without_sign < smallest_normal_single)
    {
      const u64 flushed_double = std::bit_cast<u64>(value) & Common::DOUBLE_SIGN;
      const u32 flushed_single = static_cast<u32>(flushed_double >> 32);
      return std::bit_cast<float>(flushed_single);
    }
  }

  // Emulate standard conversion to single precision.

  // Non-IEEE mode (FPSCR[NI]) flushes denormals through the host's flush-to-zero mode
  // (RoundingModeUpdated), which x86-64 and AArch64 have.
  return static_cast<float>(value);
}

inline double ForceDouble(const UReg_FPSCR& fpscr, double d)
{
  return d;
}

inline double Force25Bit(double d)
{
  u64 integral = std::bit_cast<u64>(d);

  u64 exponent = integral & Common::DOUBLE_EXP;
  u64 fraction = integral & Common::DOUBLE_FRAC;

  // A NaN or an infinity is left as it is: rounding a NaN's fraction could carry out of it and
  // make a number, and the NaN tests come after this
  if (exponent == Common::DOUBLE_EXP)
    return d;

  if (exponent == 0 && fraction != 0)
  {
    // Subnormals get "normalized" before they're rounded
    // In the end, this practically just means that the rounding is
    // at a different bit

    s64 keep_mask = 0xFFFFFFFFF8000000LL;
    u64 round = 0x8000000;

    // Shift the mask and rounding bit to the right until
    // the fraction is "normal"
    // That is to say shifting it until the MSB of the fraction
    // would escape into the exponent
    u32 shift = std::countl_zero(fraction) - (63 - Common::DOUBLE_FRAC_WIDTH);
    keep_mask >>= shift;
    round >>= shift;

    // Round using these shifted values
    integral = (integral & keep_mask) + (integral & round);
  }
  else
  {
    integral = (integral & 0xFFFFFFFFF8000000ULL) + (integral & 0x8000000);
  }

  return std::bit_cast<double>(integral);
}

enum class ArithOp
{
  Add,
  Sub,
  Mul,
  Div,
  Madd,  // a * b + addend, with one rounding
  Msub,  // a * b - addend
};

// A finite nonzero double as m * 2^exponent with m in [1, 2), and m rounded to the 24 bits of a
// single in the current rounding mode (rounded, which can reach 2). This is the result of frsp
// with an unbounded exponent range, which Book I rounds before it checks for overflow and
// underflow.
struct UnboundedSingle
{
  double m;
  double rounded;
  int exponent;
};

// A finite nonzero double as m * 2^exponent with the sign on m and |m| in [1, 2); denormals too.
struct Normalized
{
  double m;
  int exponent;
};

inline Normalized Normalize(double value)
{
  const u64 bits = std::bit_cast<u64>(value);
  const u64 sign = bits & Common::DOUBLE_SIGN;
  u64 fraction = bits & Common::DOUBLE_FRAC;
  const int biased = static_cast<int>((bits & Common::DOUBLE_EXP) >> Common::DOUBLE_FRAC_WIDTH);
  int exponent = biased - 1023;
  if (biased == 0)
  {
    const int top = 63 - std::countl_zero(fraction);
    exponent = top - 1074;
    fraction = (fraction << (Common::DOUBLE_FRAC_WIDTH - top)) & Common::DOUBLE_FRAC;
  }
  return {std::bit_cast<double>(sign | (u64{1023} << Common::DOUBLE_FRAC_WIDTH) | fraction),
          exponent};
}

inline UnboundedSingle RoundToSingleUnbounded(double value)
{
  const Normalized n = Normalize(value);
  return {n.m, static_cast<double>(static_cast<float>(n.m)), n.exponent};
}

// The magnitude as an integer, for comparing without the host's FZ: under NI=1, aarch64 compares a
// denormal as zero.
inline u64 Magnitude(double v)
{
  return std::bit_cast<u64>(v) & ~Common::DOUBLE_SIGN;
}

constexpr u64 kMinNormal = u64{1} << Common::DOUBLE_FRAC_WIDTH;

// The host op on operands and a result that the compiler cannot see through: the tree has no
// FENV_ACCESS, so a plain expression could be folded or moved across the rounding mode changes.
inline double RunArithOp(ArithOp op, double a, double b, double addend)
{
  volatile double x = a;
  volatile double y = b;
  volatile double z = addend;
  volatile double r;
  switch (op)
  {
  case ArithOp::Add:
    r = x + y;
    break;
  case ArithOp::Sub:
    r = x - y;
    break;
  case ArithOp::Mul:
    r = x * y;
    break;
  case ArithOp::Div:
    r = x / y;
    break;
  case ArithOp::Madd:
    r = std::fma(x, y, z);
    break;
  case ArithOp::Msub:
    r = std::fma(x, y, -z);
    break;
  }
  return r;
}

// `rounded` is the host fma of a * b + addend on an even tie at the single-precision rounding
// point, where an error of the 53-bit fma can decide the single rounding. Returns it nudged one ulp
// toward the exact result if the fma was inexact, else unchanged. The caller detects the tie: its
// position differs between NI_madd_msub (exponent-derived, covers denormal singles) and
// ScaledArith (always normal). RunArithOp keeps the compiler from folding the steps across a
// rounding mode change.
//
// The error is computed with an error-free transformation (Ole Moller's 2Sum):
// s  := a  + b
// a' := s  - b
// b' := s  - a'
// da := a  - a'
// db := b  - b'
// t  := da + db
// But for these calculations, we assume "a" := a * b, allowing the usage of FMA,
// both being shorter and allowing for likely necessary increased precision!
// We also switch up the signs a bit so we don't introduce an instruction simply to
// negate one of the operands of an FMA
//
// `error` will properly match the direction for rounding *even for 64-bit inputs*.
// Thoroughly proving that this works for even all normal values isn't entirely trivial,
// nor are the exact details really important, but the basic logic is:
// rounded = roundf64(a * b + addend) = a * b + addend - e0
// a_prime = roundf64(addend - a * b - addend + e0)
//         = -a * b + e0 - e1
// b_prime = roundf64(a * b + addend - e0 - a * b + e0 - e1)
//         = addend - e1 - e2
// delta_a = roundf64(a * b - a * b + e0 - e1)
//         = e0 - e1 - e3
// delta_b = roundf64(addend - addend + e1 + e2)
//         = e1 + e2 - e4
// error   = roundf64(delta_a + delta_b)
//         = roundf64(e0 + e2 - e3 - e4)
// Then showing that e2 - e3 - e4 is tiny enough to not change the sign of
// e0 (the true error value, as `error` can't capture all of the possible precision),
// including that if the true e0 = 0 then e1 = e2 = e3 = e4 = error = 0.
//
// This "error" value represents the number such that `rounded + error == exact_result`.
// If it is nonzero we need to round in a specific direction and not just tie to even.
// error is NaN only if rounded is inf or NaN, so it is not checked: a NaN error nudges like a
// non-zero one, as before.
inline double NudgeFmaTie(double a, double b, double addend, double rounded)
{
  const double a_prime = RunArithOp(ArithOp::Sub, addend, rounded, 0.0);
  const double b_prime = RunArithOp(ArithOp::Add, rounded, a_prime, 0.0);
  const double delta_a = RunArithOp(ArithOp::Madd, a, b, a_prime);
  const double delta_b = RunArithOp(ArithOp::Sub, addend, b_prime, 0.0);
  const double error = RunArithOp(ArithOp::Add, delta_a, delta_b, 0.0);
  if (error == 0.0)
    return rounded;
  const u64 bits = std::bit_cast<u64>(rounded);
  // Tie is too small: round up. Tie is too large: round down.
  return std::bit_cast<double>((error > 0.0) == (rounded > 0.0) ? bits + 1 : bits - 1);
}

// The result of an op rounded with an unbounded exponent range (Book I 4.4.3.2, 4.4.4.2), as
// value * 2^adjust, with whether that rounding was inexact and whether it rounded away from zero.
// With `single` the 53-bit result is then rounded to the 24 bits of a single.
// Operands are scaled into the normal range so the host never overflows, flushes or denormalizes,
// and one host fma computes every op but div. The addend sits at most 64 bits above the product,
// and at least 110 bits below it: the product has bits down to 2^-104, so the clamped addend stays
// below them and only acts as a sticky bit. A scaled operand tiny enough to flush would lose it.
struct ScaledResult
{
  double value;
  bool inexact;
  bool away;
};

inline ScaledResult ScaledArith(ArithOp op, u32 rn, double a, double b, double addend, int adjust,
                                bool single)
{
  const bool add_like = op == ArithOp::Add || op == ArithOp::Sub;
  double c = 0.0;
  switch (op)
  {
  case ArithOp::Add:
    c = b;
    break;
  case ArithOp::Sub:
    c = -b;
    break;
  case ArithOp::Madd:
    c = addend;
    break;
  case ArithOp::Msub:
    c = -addend;
    break;
  default:
    break;
  }

  // A zero product leaves the addend as the sum; it is non-zero here, as no zero result is tiny
  if (op != ArithOp::Div && (a == 0.0 || (!add_like && b == 0.0)) && c != 0.0)
  {
    if (!single)
    {
      const Normalized nc = Normalize(c);
      return {std::ldexp(nc.m, nc.exponent + adjust), false, false};
    }

    // Rounded to 24 bits in the guest mode, like the non-zero path
    std::fenv_t zero_env;
    std::fegetenv(&zero_env);
    Common::FPU::SetSIMDMode(static_cast<Common::FPU::RoundMode>(rn), false);
    const UnboundedSingle u = RoundToSingleUnbounded(c);
    std::fesetenv(&zero_env);
    return {std::ldexp(u.rounded, u.exponent + adjust), u.rounded != u.m,
            std::fabs(u.rounded) > std::fabs(u.m)};
  }

  const Normalized na = Normalize(a);
  const Normalized nb = add_like ? Normalized{1.0, 0} : Normalize(b);
  int exponent = op == ArithOp::Div ? na.exponent - nb.exponent : na.exponent + nb.exponent;
  double x = 0.0;
  if (c != 0.0)
  {
    const Normalized nc = Normalize(c);
    int d = nc.exponent - exponent;
    if (d > 64)
    {
      exponent = nc.exponent - 64;
      d = 64;
    }
    else
    {
      d = std::max(d, -110);
    }
    x = std::ldexp(nc.m, d);
  }

  const ArithOp host_op = op == ArithOp::Div ? ArithOp::Div : ArithOp::Madd;
  std::fenv_t host_env;
  std::fegetenv(&host_env);
  Common::FPU::SetSIMDMode(static_cast<Common::FPU::RoundMode>(rn), false);
  std::feclearexcept(FE_ALL_EXCEPT);
  double rounded = RunArithOp(host_op, na.m, nb.m, x);
  bool inexact = std::fetestexcept(FE_INEXACT) != 0;

  if (single && rn == Common::FPU::ROUND_NEAR && host_op == ArithOp::Madd &&
      (std::bit_cast<u64>(rounded) & 0x1fffffff) == 0x10000000)
  {
    // An even tie at the 24th bit may hide an error of the 53-bit fma that decides the single
    // rounding
    rounded = NudgeFmaTie(na.m, nb.m, x, rounded);
  }

  // Unbounded-exponent rounding to 24 bits, in the guest mode
  double single_rounded = 0.0;
  int single_exponent = 0;
  if (single)
  {
    const UnboundedSingle u = RoundToSingleUnbounded(rounded);
    single_rounded = u.rounded;
    single_exponent = u.exponent;
    inexact |= u.rounded != u.m;
  }

  Common::FPU::SetSIMDMode(Common::FPU::ROUND_CHOP, false);
  const double chopped = RunArithOp(host_op, na.m, nb.m, x);
  std::fesetenv(&host_env);
  if (single)
  {
    const double value = std::ldexp(single_rounded, single_exponent);
    return {std::ldexp(single_rounded, single_exponent + exponent + adjust), inexact,
            std::fabs(value) > std::fabs(chopped)};
  }
  return {std::ldexp(rounded, exponent + adjust), inexact,
          std::fabs(rounded) > std::fabs(chopped)};
}

// Book I 4.4: overflow and underflow are judged on the result rounded with an unbounded exponent,
// and tininess before rounding. The host judges tininess after rounding (x86) and has no unbounded
// mode, so this re-runs the op in the guest mode (overflow, inexact) and toward zero (tininess,
// and whether the guest result was rounded away from zero). FTZ, DAZ and FZ are cleared for the
// runs and NI is applied in software.
//
// Only OX, UX, XX, FI and FR change, and only when overflow or underflow fires. With OE=1 or UE=1
// the stored result is the ScaledArith one (exponent -1536 / +1536, or -192 / +192 for a single
// op), and XX and FI describe that rounding.
//
// With `single`, the result is the one the caller then converts with ForceSingle: tininess is
// judged against 2^-126, overflow on the result rounded to 24 bits with an unbounded exponent (a
// clamp is FLT_MAX or inf), and the result is inexact if the double op was or float(d) != d.
//
// `d` is the host result. Returns the value to store. For fmadd and fmsub the result is the one
// before the negation that fnmadd and fnmsub apply, which is done after rounding.
[[gnu::cold]] [[gnu::noinline]] inline double ResolveOverUnderflow(
    PowerPC::PowerPCState& ppc_state, ArithOp op, double a, double b, double d,
    double addend = 0.0, bool single = false)
{
  if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(addend) || std::isnan(d))
    return d;

  const UReg_FPSCR fpscr = ppc_state.fpscr;
  const auto flush_denormal = [](double v) {
    return (std::bit_cast<u64>(v) & Common::DOUBLE_EXP) == 0 ?
               std::bit_cast<double>(std::bit_cast<u64>(v) & Common::DOUBLE_SIGN) :
               v;
  };
  bool flushed_input = false;
  if (fpscr.NI)
  {
    const auto flush = [&flushed_input, &flush_denormal](double& v) {
      const double flushed = flush_denormal(v);
      flushed_input |= std::bit_cast<u64>(flushed) != std::bit_cast<u64>(v);
      v = flushed;
    };
    flush(a);
    flush(b);
    flush(addend);
  }

  // The saved state is local: guest threads run their own interpreters at once. The environment
  // holds MXCSR (rounding, FTZ, DAZ) on x86 and FPCR (rounding, FZ) on aarch64.
  std::fenv_t host_env;
  std::fegetenv(&host_env);
  Common::FPU::SetSIMDMode(static_cast<Common::FPU::RoundMode>(fpscr.RN), false);
  std::feclearexcept(FE_ALL_EXCEPT);
  const double guest = RunArithOp(op, a, b, addend);
  const int guest_flags = std::fetestexcept(FE_ALL_EXCEPT);
  Common::FPU::SetSIMDMode(Common::FPU::ROUND_CHOP, false);
  std::feclearexcept(FE_ALL_EXCEPT);
  const double chopped = RunArithOp(op, a, b, addend);
  const int chopped_flags = std::fetestexcept(FE_ALL_EXCEPT);
  std::fesetenv(&host_env);

  // The single FMA's tie fix is in d, not in the plain rerun, so keep d unless NI changed an input
  const double base = single && !flushed_input ? d : guest;
  const bool negative = std::signbit(guest);
  // Single: judge `base`, the value that is stored (the plain `guest` fma lacks the tie fix and can
  // sit on a tie that `base` is just below). A host double overflow still implies a single one.
  bool overflow = (guest_flags & FE_OVERFLOW) != 0;
  if (single && !overflow && base != 0.0)
  {
    const UnboundedSingle unbounded = RoundToSingleUnbounded(base);
    overflow = unbounded.exponent + (std::fabs(unbounded.rounded) >= 2.0) >= 128;
  }
  if (overflow && fpscr.OE)
  {
    const ScaledResult scaled =
        ScaledArith(op, fpscr.RN, a, b, addend, single ? -192 : -1536, single);
    SetFPException(ppc_state, FPSCR_OX | (scaled.inexact ? FPSCR_XX : 0));
    ppc_state.fpscr.FI = scaled.inexact;
    ppc_state.fpscr.FR = scaled.away;
    return scaled.value;
  }
  if (overflow)
  {
    SetFPException(ppc_state, FPSCR_OX | FPSCR_XX);
    ppc_state.fpscr.FI = 1;
    ppc_state.fpscr.FR = 0;
    const u32 rn = fpscr.RN;
    const bool to_infinity =
        rn == Common::FPU::ROUND_NEAR || (rn == Common::FPU::ROUND_UP && !negative) ||
        (rn == Common::FPU::ROUND_DOWN && negative);
    const double largest = single ? static_cast<double>(std::numeric_limits<float>::max()) :
                                    std::numeric_limits<double>::max();
    const double magnitude = to_infinity ? std::numeric_limits<double>::infinity() : largest;
    return negative ? -magnitude : magnitude;
  }

  // An exact zero (x - x) is not tiny
  const u64 min_normal = single ? Magnitude(std::numeric_limits<float>::min()) : kMinNormal;
  const bool tiny = Magnitude(chopped) < min_normal &&
                    (Magnitude(chopped) != 0 || (chopped_flags & FE_INEXACT) != 0);
  if (tiny && fpscr.UE && !fpscr.NI)
  {
    const ScaledResult scaled =
        ScaledArith(op, fpscr.RN, a, b, addend, single ? 192 : 1536, single);
    SetFPException(ppc_state, FPSCR_UX | (scaled.inexact ? FPSCR_XX : 0));
    ppc_state.fpscr.FI = scaled.inexact;
    ppc_state.fpscr.FR = scaled.away;
    return scaled.value;
  }
  double result = base;
  double stored = single ? static_cast<double>(static_cast<float>(base)) : base;
  bool inexact = (guest_flags & FE_INEXACT) != 0 || stored != base;
  if (fpscr.NI && tiny)
  {
    // Like ForceSingle: a result tiny before rounding is flushed even if it rounds up to normal
    result = stored = std::copysign(0.0, guest);
    inexact = true;
  }
  if (tiny && (fpscr.UE || inexact))
  {
    SetFPException(ppc_state, FPSCR_UX | (inexact ? FPSCR_XX : 0));
    ppc_state.fpscr.FI = inexact;
    ppc_state.fpscr.FR = inexact && Magnitude(stored) > Magnitude(chopped);
  }
  return result;
}

// The result of fadd/fsub/fmul/fdiv/fmadd/fmsub that can be an overflow or underflow, and so goes
// to the resolver: a result with an exponent field of 0 (tiny; a zero only when it is not exact:
// from a mul or div of non-zero operands, an add or sub of different magnitudes, which only NI
// flushing makes zero, or an fma whose product operands are non-zero, which includes an exact
// cancellation that the resolver finds is not tiny), 1 (can round up from tiny), 0x7FE (DBL_MAX,
// an overflow toward zero) or 0x7FF.
// For a single op the result is the one before ForceSingle: 2^-126 or less (a tiny result can round
// up to 2^-126, which is normal, and 2^-126 itself can come from a tiny one), or 2^127 or more.
inline double CheckOverUnderflow(PowerPC::PowerPCState& ppc_state, ArithOp op, double a, double b,
                                 double d, double addend = 0.0, bool single = false)
{
  const u64 magnitude = std::bit_cast<u64>(d) & ~Common::DOUBLE_SIGN;
  const u64 exponent = magnitude >> Common::DOUBLE_FRAC_WIDTH;
  const bool zero_underflows = (op != ArithOp::Add && op != ArithOp::Sub) ?
                                   Magnitude(a) != 0 && Magnitude(b) != 0 :
                                   Magnitude(a) != Magnitude(b);
  if (single)
  {
    constexpr u64 kSingleMinNormal = u64{1023 - 126} << Common::DOUBLE_FRAC_WIDTH;
    constexpr u64 kSingleOverflow = u64{1023 + 127} << Common::DOUBLE_FRAC_WIDTH;
    if (magnitude <= kSingleMinNormal ? (magnitude != 0 || zero_underflows) :
                                        magnitude >= kSingleOverflow)
      return ResolveOverUnderflow(ppc_state, op, a, b, d, addend, true);
    return d;
  }
  if (exponent < 2 ? (magnitude != 0 || zero_underflows) : exponent >= 0x7fe)
    return ResolveOverUnderflow(ppc_state, op, a, b, d, addend);
  return d;
}

// these functions allow globally modify operations behaviour
// also, these may be used to set flags like FR, FI, OX, UX

struct FPResult
{
  bool HasNoInvalidExceptions() const { return (exception & FPSCR_VX_ANY) == 0; }

  void SetException(PowerPC::PowerPCState& ppc_state, FPSCRExceptionFlag flag)
  {
    exception = flag;
    SetFPException(ppc_state, flag);
  }

  double value = 0.0;
  FPSCRExceptionFlag exception{};
};

inline FPResult NI_mul(PowerPC::PowerPCState& ppc_state, double a, double b)
{
  FPResult result{a * b};

  if (std::isnan(result.value))
  {
    if (Common::IsSNAN(a) || Common::IsSNAN(b))
    {
      result.SetException(ppc_state, FPSCR_VXSNAN);
    }

    ppc_state.fpscr.ClearFIFR();

    if (std::isnan(a))
    {
      result.value = Common::MakeQuiet(a);
      return result;
    }
    if (std::isnan(b))
    {
      result.value = Common::MakeQuiet(b);
      return result;
    }

    result.value = PPC_NAN;
    result.SetException(ppc_state, FPSCR_VXIMZ);
    return result;
  }

  return result;
}

inline FPResult NI_div(PowerPC::PowerPCState& ppc_state, double a, double b)
{
  // Under NI a denormal operand is zero, as on the host (aarch64 FZ, x86 DAZ); flushing here keeps
  // the ZX and VXZDZ tests below on the guest value
  if (ppc_state.fpscr.NI)
  {
    if ((std::bit_cast<u64>(a) & Common::DOUBLE_EXP) == 0)
      a = std::copysign(0.0, a);
    if ((std::bit_cast<u64>(b) & Common::DOUBLE_EXP) == 0)
      b = std::copysign(0.0, b);
  }
  FPResult result{a / b};

  if (std::isinf(result.value))
  {
    if (b == 0.0)
    {
      result.SetException(ppc_state, FPSCR_ZX);
      return result;
    }
  }
  else if (std::isnan(result.value))
  {
    if (Common::IsSNAN(a) || Common::IsSNAN(b))
      result.SetException(ppc_state, FPSCR_VXSNAN);

    ppc_state.fpscr.ClearFIFR();

    if (std::isnan(a))
    {
      result.value = Common::MakeQuiet(a);
      return result;
    }
    if (std::isnan(b))
    {
      result.value = Common::MakeQuiet(b);
      return result;
    }

    if (b == 0.0)
      result.SetException(ppc_state, FPSCR_VXZDZ);
    else if (std::isinf(a) && std::isinf(b))
      result.SetException(ppc_state, FPSCR_VXIDI);

    result.value = PPC_NAN;
    return result;
  }

  return result;
}

// fsqrt and fsqrts (optional in the architecture; the PowerPC 970 has them)
inline FPResult NI_sqrt(PowerPC::PowerPCState& ppc_state, double b)
{
  if (std::isnan(b))
  {
    if (Common::IsSNAN(b))
    {
      FPResult result{Common::MakeQuiet(b)};
      result.SetException(ppc_state, FPSCR_VXSNAN);
      ppc_state.fpscr.ClearFIFR();
      return result;
    }
    ppc_state.fpscr.ClearFIFR();
    return FPResult{b};
  }

  // The square root of -0 is -0
  if (b < 0.0)
  {
    FPResult result{PPC_NAN};
    result.SetException(ppc_state, FPSCR_VXSQRT);
    ppc_state.fpscr.ClearFIFR();
    return result;
  }

  return FPResult{std::sqrt(b)};
}

inline FPResult NI_add(PowerPC::PowerPCState& ppc_state, double a, double b)
{
  FPResult result{a + b};

  if (std::isnan(result.value))
  {
    if (Common::IsSNAN(a) || Common::IsSNAN(b))
      result.SetException(ppc_state, FPSCR_VXSNAN);

    ppc_state.fpscr.ClearFIFR();

    if (std::isnan(a))
    {
      result.value = Common::MakeQuiet(a);
      return result;
    }
    if (std::isnan(b))
    {
      result.value = Common::MakeQuiet(b);
      return result;
    }

    result.SetException(ppc_state, FPSCR_VXISI);
    result.value = PPC_NAN;
    return result;
  }

  if (std::isinf(a) || std::isinf(b))
    ppc_state.fpscr.ClearFIFR();

  return result;
}

inline FPResult NI_sub(PowerPC::PowerPCState& ppc_state, double a, double b)
{
  FPResult result{a - b};

  if (std::isnan(result.value))
  {
    if (Common::IsSNAN(a) || Common::IsSNAN(b))
      result.SetException(ppc_state, FPSCR_VXSNAN);

    ppc_state.fpscr.ClearFIFR();

    if (std::isnan(a))
    {
      result.value = Common::MakeQuiet(a);
      return result;
    }
    if (std::isnan(b))
    {
      result.value = Common::MakeQuiet(b);
      return result;
    }

    result.SetException(ppc_state, FPSCR_VXISI);
    result.value = PPC_NAN;
    return result;
  }

  if (std::isinf(a) || std::isinf(b))
    ppc_state.fpscr.ClearFIFR();

  return result;
}

// The bulk work for fm(add/sub)(s)x operations
template <bool sub, bool single>
inline FPResult NI_madd_msub(PowerPC::PowerPCState& ppc_state, double a, double c, double b)
{
  // The FMA instructions on PowerPC are incredibly weird, and the single precision variations are
  // the only ones with the unfortunate side effect of completely accurately emulating them
  // requiring either software floats or the manual checking of the individual float
  // operations performed, down to a precision greater than that of subnormals.
  // The first oddity to be found is that they calculate (a * c) + b, but in the case of NaNs,
  // they're still checked in the order a, b, c.
  // The rest generally come from the single precision variation.
  // 1. The arguments are *not* forced to 32-bit precision in all ways, meaning you can end
  //    up with results that rely on a 64-bit precision mantissa.
  // 2. The only argument which *is* forced to 32-bit precision in a way is frC, and even that
  //    is only forced to have a 32-bit mantissa.
  // 3. fC is forced to have a 32-bit mantissa (rounding in the same way no matter what the
  //    rounding mode is set to), while keeping the exponent at any 64-bit value.
  //    But rather than the highest values rounding to infinity, because PowerPC internally uses
  //    a higher precision exponent, it rounds up to a value normally unreachable with even
  //    double precision floats.
  // 4. CPUs, unsurprisingly, don't tend to support 64-bit float inputs to an operation with a
  //    32-bit result.
  //    One quirk of PowerPC is that instead of just not caring about handling the precision
  //    in the registers of the operands of single precision instructions, it instead
  //    takes into account that extra precision and *only rounds once* to 32-bit.
  //    This means that you can have double precision inputs such that the result rounds
  //    differently than if you did a double precision FMA and rounded the result to 32-bit.
  //    - What makes FMA so special here is that it's the only basic operation which, upon being
  //      converted to a 64-bit operation then rounded back to a 32-bit result, does *not* give
  //      the same result when rounding to nearest!
  //      Addition, subtraction, multiplication, and division do not have this issue and will give
  //      the correct result for all inputs!
  //    - In fact, rounding to nearest is the *only* rounding mode where it ends up having issues!
  //      The reason being, if the result was to round in one direction, it would
  //      always direct the double precision output in a way such that rounding to single precision
  //      would end up having that same transformation (or it would already be exactly
  //      representable as a single precision value).
  //
  // It is relatively easy to find 32-bit values which do not round properly if one performs
  // f32(fma(f64(a), f64(c), f64(b))), despite the rarity.
  // The requirements can be shown fairly easily as well:
  // - Final Result = sign * (1.fffffffffffffffffffffffddddddddddddddddddddddddddddd * 2^exponent
  //                          + c * 2^(exponent - 52))
  // What we need is some form of discrepancy which occurs from rounding twice,
  // such that rounding from the perspective `d` just being in front of `c` (like in the actual
  // operation which only rounds once) will give a different result than rounding `d` then
  // rounding again to single precision.
  // There are a few ways which this discrepancy from rounding twice can be caused, with all
  // of them relating to rounding to nearest ties even:
  // 1. Tying down to even because `c` is too small
  //    a. The highest bit of `d` is 1, the rest of the bits of `d` are 0 (this means it ties)
  //    b. The lowest bit of `f` is 0 (this means it ties to even downwards)
  //    c. `c` is positive (nonzero) and does not round `d` upwards
  //    -  This means while a single round would round up,
  //       instead this rounds down because of tying to even.
  // 2. Tying up because `d` rounded up
  //    a. The highest bit of `d` is 0, the rest of the bits of `d` are 1
  //    b. The lowest bit of `f` is 1 (this means it ties to even upwards)
  //    c. `c` is positive, and the highest bit of c is 1
  //    - This will cause `d` to round to 100...00, meaning it will tie then round upwards.
  // 3. Tying up to even because `c` is too small
  //    a. The highest bit of `d` is 1, the rest of the bits of `d` are 0 (this means it ties)
  //    b. The lowest bit of `f` is 1 (this means it ties to even upwards)
  //    c. `c` is negative and does not round `d` downwards
  //    -  This is similar to the first one but in reverse, rounding up instead of down.
  // 4. Tying down because `d` rounded down
  //    a. The highest and lowest bits of `d` are 1, the rest of the bits of `d` are 0
  //    b. The lowest bit of `f` is 0 (this means it ties to even downwards)
  //    c. `c` is negative, and the highest bit of c is 1,
  //       and at least one other bit of c is nonzero
  //    - The backwards counterpart to case 2, this will cause `d` to round back down to 100..00,
  //      where the tie down will cause it to round down instead of up.
  //
  // The first values found which were shown to definitively cause issues appeared
  // in Mario Strikers Charged, where:
  // a = 0x42480000 (50.0)
  // c = 0xbc88cc38 (-0.01669894158840179443359375)
  // b = 0x1b1c72a0
  //     (1.294105489087172032066277841712287344222431784146465361118316650390625 * 10^-22)
  //
  // Performing the FMADDS we get:
  //            1.fffffffffffffffffffffffddddddddddddddddddddddddddddd * 2^exp
  //              +/- c
  // Result = -(1.1010101101111110001011110000000000000000000000000000 * 2^-1
  //               -  1.001110001110010101 * 2^-73)
  // This exactly matches case 3 as shown above, so while the result should be 0xbf55bf17,
  // Dolphin was returning 0xbf55bf18!
  // Due to being able to choose any value of `c` easily to counter the value of `d`,
  // it's not particularly difficult to make your own examples as well,
  // but of course these happening in practice is going to be absurdly uncommon most of the time.
  //
  // Currently Dolphin supports:
  // - Correct ordering of NaN checking (for both double and single precision)
  // - Rounding frC up
  // - Rounding only once for single precision inputs (this will be the large majority of cases!)
  // - Rounding only once for double precision inputs
  //   - This is a side effect of how we handle single-precision inputs: By doing
  //     error calculations rather than checking if every input is a float, we ensure that we know
  //     at the very least the rounding direction that was taken and that would need to be taken.
  //
  // Currently it does not support:
  // - Handling frC overflowing to an unreachable value
  //   - This is simple enough to check for and handle properly, but the likelihood of it occurring
  //     is so low that it's not worth it to check for it for the rare accuracy improvement.
  // - Dealing with every 64-bit subnormal possibility correctly
  //   - Double precision subnormals are what cause requiring more precision than double precision
  //     to be a thing if you want a correct implementation for every possible inputs.
  //     If a case where this was necessary came up it'd just be more worth it to fall back to
  //     a software floating point implementation instead.
  //
  // All of these can be resolved in a software float emulation method, or by using things such as
  // error-free float algorithms, but the nature of both of these lead to incredible speed costs,
  // and with the extreme rarity of anything beyond what's currently handled mattering, the other
  // cases don't seem to have any reason to be implemented as of now.

  FPResult result;

  // In double precision, just doing the normal operation will be exact with no issues.
  if (!single)
  {
    result.value = std::fma(a, c, sub ? -b : b);
  }
  else
  {
    // For single precision inputs, we never actually cast to a float -- we instead compute the
    // result using a 64-bit FMA, and if the bits end up being an even tie when converting to
    // a float, we approximate (for single-precision-only inputs this will be exact) the
    // amount rounded by the FMA, and use that to manually fix which direction we round!
    // We of course still properly round `c` first, though.
    const double c_round = Force25Bit(c);

    // First, we compute the 64-bit FMA forwards
    const double b_sign = sub ? -b : b;
    result.value = std::fma(a, c_round, b_sign);

    // We then check if we're currently tying in rounding direction
    const u64 result_bits = std::bit_cast<u64>(result.value);

    // The tie to even is at bit 28 of `d`'s significand for a normal single result. A single
    // denormal result keeps fewer bits, so its tie sits `extra` bits higher (extra is 24 for
    // d == 2^-150; below that d rounds to 0 or 2^-149 without a tie).
    // 897 = 1023 - 126 is the biased double exponent of the smallest normal single.
    const u64 exponent = (result_bits >> 52) & 0x7ff;
    const u64 extra = exponent >= 897 ? 0 : 897 - exponent;
    const u64 significand = (result_bits & 0x000fffffffffffff) | (u64{1} << 52);

    // An infinity or NaN has extra == 0, so it matches only with the tie bit set and the 28
    // bits below it clear in its mantissa, which an infinity (mantissa 0) never does.
    // The bound on `extra` keeps the shifts defined for zero and tiny results.
    if (extra <= 24 && (significand & ((u64{1} << (29 + extra)) - 1)) == (u64{1} << (28 + extra)))
    {
      // Because we have a tie, we compute any error in the FMA calculation and, if there is
      // one, round in its direction instead of tying to even. We do not cast to a float here,
      // as individual instructions using this function will on their own afterwards.
      result.value = NudgeFmaTie(a, c_round, b_sign, result.value);
    }
  }

  if (std::isnan(result.value))
  {
    if (Common::IsSNAN(a) || Common::IsSNAN(b) || Common::IsSNAN(c))
      result.SetException(ppc_state, FPSCR_VXSNAN);

    ppc_state.fpscr.ClearFIFR();

    if (std::isnan(a))
    {
      result.value = Common::MakeQuiet(a);
      return result;
    }
    if (std::isnan(b))
    {
      result.value = Common::MakeQuiet(b);  // !
      return result;
    }
    if (std::isnan(c))
    {
      result.value = Common::MakeQuiet(c);
      return result;
    }

    result.SetException(ppc_state, std::isnan(a * c) ? FPSCR_VXIMZ : FPSCR_VXISI);
    result.value = PPC_NAN;
    return result;
  }

  if (std::isinf(a) || std::isinf(b) || std::isinf(c))
    ppc_state.fpscr.ClearFIFR();

  return result;
}

template <bool single>
inline FPResult NI_madd(PowerPC::PowerPCState& ppc_state, double a, double c, double b)
{
  return NI_madd_msub<false, single>(ppc_state, a, c, b);
}

template <bool single>
inline FPResult NI_msub(PowerPC::PowerPCState& ppc_state, double a, double c, double b)
{
  return NI_madd_msub<true, single>(ppc_state, a, c, b);
}

// used by stfsXX instructions and ps_rsqrte
inline u32 ConvertToSingle(u64 x)
{
  const u32 exp = u32((x >> 52) & 0x7ff);

  if (exp > 896 || (x & ~Common::DOUBLE_SIGN) == 0)
  {
    return u32(((x >> 32) & 0xc0000000) | ((x >> 29) & 0x3fffffff));
  }
  else if (exp >= 874)
  {
    u32 t = u32(0x80000000 | ((x & Common::DOUBLE_FRAC) >> 21));
    t = t >> (905 - exp);
    t |= u32((x >> 32) & 0x80000000);
    return t;
  }
  else
  {
    // This is said to be undefined.
    // The code is based on hardware tests.
    return u32(((x >> 32) & 0xc0000000) | ((x >> 29) & 0x3fffffff));
  }
}

// used by psq_stXX operations.
inline u32 ConvertToSingleFTZ(u64 x)
{
  const u32 exp = u32((x >> 52) & 0x7ff);

  if (exp > 896 || (x & ~Common::DOUBLE_SIGN) == 0)
  {
    return u32(((x >> 32) & 0xc0000000) | ((x >> 29) & 0x3fffffff));
  }
  else
  {
    return u32((x >> 32) & 0x80000000);
  }
}

inline u64 ConvertToDouble(u32 value)
{
  // This is a little-endian re-implementation of the algorithm described in
  // the PowerPC Programming Environments Manual for loading single
  // precision floating point numbers.
  // See page 566 of http://www.freescale.com/files/product/doc/MPCFPE32B.pdf

  u64 x = value;
  u64 exp = (x >> 23) & 0xff;
  u64 frac = x & 0x007fffff;

  if (exp > 0 && exp < 255)  // Normal number
  {
    u64 y = !(exp >> 7);
    u64 z = y << 61 | y << 60 | y << 59;
    return ((x & 0xc0000000) << 32) | z | ((x & 0x3fffffff) << 29);
  }
  else if (exp == 0 && frac != 0)  // Subnormal number
  {
    exp = 1023 - 126;
    do
    {
      frac <<= 1;
      exp -= 1;
    } while ((frac & 0x00800000) == 0);

    return ((x & 0x80000000) << 32) | (exp << 52) | ((frac & 0x007fffff) << 29);
  }
  else  // QNaN, SNaN or Zero
  {
    u64 y = exp >> 7;
    u64 z = y << 61 | y << 60 | y << 59;
    return ((x & 0xc0000000) << 32) | z | ((x & 0x3fffffff) << 29);
  }
}
