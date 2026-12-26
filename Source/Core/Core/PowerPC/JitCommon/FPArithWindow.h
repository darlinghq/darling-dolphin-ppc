// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "Common/CommonTypes.h"

namespace JitCommon
{
// On JitArm64 the double arithmetic ops (fadd, fsub, fmul, fdiv, fmadd family), and on Jit64 fdiv
// (which checks the others' results instead), run natively only when every
// operand is zero or has an exponent field in [lo, hi]. Then, in all four rounding modes, the exact
// result is finite, no larger than DBL_MAX, and either zero or at least 2^-1022, so it can neither
// overflow nor underflow and the interpreter would not set OX, UX, XX, FI or FR. Denormals and
// non-finite values are in no window. A zero operand makes the result exact, but not a fdiv
// divisor, which falls back.
//   add, sub: |x| < 2^1023 so |a+b| <= DBL_MAX; operands are multiples of 2^-1022, so is their sum.
//   mul:      2^-1022 <= |a*c| < DBL_MAX.
//   div:      d = ea - eb is in [-1021, 1021], so 2^(d-1) < |a/b| < 2^(d+1).
//   fma:      as mul for the product; a nonzero sum with |b| in (|ac|/2, 2|ac|) has ea+ec >= 1533, so
//             it is a multiple of 2^-617; otherwise it is at least half of the larger term.
struct FPArithWindow
{
  u32 lo;
  u32 hi;
};

constexpr FPArithWindow GetFPArithWindow(u32 op5)
{
  switch (op5)
  {
  case 20:  // fsub
  case 21:  // fadd
    return {53, 0x7FD};
  case 18:  // fdiv
    return {512, 1533};
  default:  // fmul and the fused ops
    return {512, 1534};
  }
}
}  // namespace JitCommon
