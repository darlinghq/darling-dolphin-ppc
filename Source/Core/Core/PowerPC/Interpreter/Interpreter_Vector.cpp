// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/Interpreter/Interpreter.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "Common/FPURoundMode.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"
#include "Core/PowerPC/VectorOpcodes.h"

namespace
{
using PowerPC::PowerPCState;
using PowerPC::VectorRegister;
constexpr u32 VSCR_NJ = 0x00010000;
constexpr u32 VSCR_SAT = 0x00000001;
template <typename T> using Signed = std::make_signed_t<T>;

template <typename T, typename F>
VectorRegister Binary(const VectorRegister& a, const VectorRegister& b, F fn)
{
  VectorRegister r;
  for (size_t i = 0; i < 16 / sizeof(T); ++i)
    r.Set<T>(i, static_cast<T>(fn(a.Get<T>(i), b.Get<T>(i))));
  return r;
}

template <typename T, bool IsSigned, bool IsSubtract>
VectorRegister Saturating(PowerPCState& state, const VectorRegister& a, const VectorRegister& b)
{
  VectorRegister r;
  bool sat = false;
  for (size_t i = 0; i < 16 / sizeof(T); ++i)
  {
    if constexpr (IsSigned)
    {
      const int64_t x = static_cast<Signed<T>>(a.Get<T>(i));
      const int64_t y = static_cast<Signed<T>>(b.Get<T>(i));
      const int64_t wide = IsSubtract ? x - y : x + y;
      const int64_t clipped = std::clamp(wide, int64_t(std::numeric_limits<Signed<T>>::min()),
                                        int64_t(std::numeric_limits<Signed<T>>::max()));
      sat |= clipped != wide;
      r.Set<T>(i, static_cast<T>(static_cast<Signed<T>>(clipped)));
    }
    else
    {
      const uint64_t x = a.Get<T>(i), y = b.Get<T>(i);
      uint64_t clipped;
      if constexpr (IsSubtract)
      {
        clipped = x < y ? 0 : x - y;
        sat |= x < y;
      }
      else
      {
        const uint64_t wide = x + y;
        clipped = std::min(wide, uint64_t(std::numeric_limits<T>::max()));
        sat |= clipped != wide;
      }
      r.Set<T>(i, static_cast<T>(clipped));
    }
  }
  if (sat)
    state.vscr |= VSCR_SAT;
  return r;
}

template <typename T, typename F>
VectorRegister Compare(PowerPCState& state, const VectorRegister& a, const VectorRegister& b,
                       bool record, F relation)
{
  VectorRegister r;
  bool all = true, none = true;
  for (size_t i = 0; i < 16 / sizeof(T); ++i)
  {
    const bool value = relation(a.Get<T>(i), b.Get<T>(i));
    r.Set<T>(i, value ? std::numeric_limits<T>::max() : 0);
    all &= value;
    none &= !value;
  }
  if (record)
    state.cr.SetField(6, all ? 8 : (none ? 2 : 0));
  return r;
}

template <typename T>
VectorRegister Rotate(const VectorRegister& a, const VectorRegister& b)
{
  constexpr unsigned bits = sizeof(T) * 8;
  return Binary<T>(a, b, [](T x, T count) { return std::rotl(x, unsigned(count) & (bits - 1)); });
}

template <typename T, bool Left, bool Arithmetic = false>
VectorRegister ShiftElements(const VectorRegister& a, const VectorRegister& b)
{
  constexpr unsigned bits = sizeof(T) * 8;
  return Binary<T>(a, b, [](T x, T count) {
    const unsigned shift = unsigned(count) & (bits - 1);
    if constexpr (Arithmetic)
      return static_cast<T>(static_cast<Signed<T>>(x) >> shift);
    else if constexpr (Left)
      return static_cast<T>(x << shift);
    else
      return static_cast<T>(x >> shift);
  });
}

u8 ArchByte(const VectorRegister& v, size_t i) { return v.bytes[15 - i]; }
void SetArchByte(VectorRegister& v, size_t i, u8 x) { v.bytes[15 - i] = x; }
u32 EA(const PowerPCState& s, UGeckoInstruction i)
{
  return (i.RA ? s.gpr[i.RA] : 0) + s.gpr[i.RB];
}

float Flush(float x, bool nj)
{
  return nj && std::fpclassify(x) == FP_SUBNORMAL ? std::copysign(0.0f, x) : x;
}
u32 FloatBits(const VectorRegister& v, size_t i, bool nj)
{
  return std::bit_cast<u32>(Flush(std::bit_cast<float>(v.Get<u32>(i)), nj));
}
bool IsNaNBits(u32 x) { return (x & 0x7f800000) == 0x7f800000 && (x & 0x007fffff) != 0; }
u32 QuietNaN(u32 x) { return x | 0x00400000; }
u32 SelectNaN(u32 a, u32 b, u32 c = 0)
{
  if (IsNaNBits(a)) return QuietNaN(a);
  if (IsNaNBits(b)) return QuietNaN(b);
  if (IsNaNBits(c)) return QuietNaN(c);
  return 0;
}
void SetFloatBits(VectorRegister& v, size_t i, u32 x, bool nj)
{
  v.Set<u32>(i, std::bit_cast<u32>(Flush(std::bit_cast<float>(x), nj)));
}
float GetFloat(const VectorRegister& v, size_t i, bool nj)
{
  return Flush(std::bit_cast<float>(v.Get<u32>(i)), nj);
}
void SetFloat(VectorRegister& v, size_t i, float x, bool nj)
{
  v.Set<u32>(i, std::bit_cast<u32>(Flush(x, nj)));
}
u32 FPBinary(u32 a_bits, u32 b_bits, bool subtract)
{
  if (const u32 nan = SelectNaN(a_bits, b_bits)) return nan;
  const float a = std::bit_cast<float>(a_bits), b = std::bit_cast<float>(b_bits);
  const float result = subtract ? a - b : a + b;
  return std::isnan(result) ? 0x7fc00000 : std::bit_cast<u32>(result);
}
u32 FPMinMax(u32 a_bits, u32 b_bits, bool minimum)
{
  if (const u32 nan = SelectNaN(a_bits, b_bits)) return nan;
  const float a = std::bit_cast<float>(a_bits), b = std::bit_cast<float>(b_bits);
  if (a == b)
    return minimum ? (std::signbit(a) ? a_bits : b_bits) : (std::signbit(a) ? b_bits : a_bits);
  return std::bit_cast<u32>(minimum ? std::min(a, b) : std::max(a, b));
}

class VectorFloatMode
{
public:
  explicit VectorFloatMode(PowerPCState& state) : m_state(state)
  {
    Common::FPU::SetSIMDMode(Common::FPU::ROUND_NEAR, false);
  }
  ~VectorFloatMode() { PowerPC::RoundingModeUpdated(m_state); }

private:
  PowerPCState& m_state;
};

template <typename From, typename To, bool SignedInput, bool Sat>
VectorRegister Pack(PowerPCState& state, const VectorRegister& a, const VectorRegister& b)
{
  VectorRegister r;
  bool saturated = false;
  constexpr size_t per_source = (16 / sizeof(To)) / 2;
  for (size_t i = 0; i < 2 * per_source; ++i)
  {
    const VectorRegister& source = i < per_source ? a : b;
    const size_t n = i % per_source;
    const int64_t value = SignedInput ? int64_t(static_cast<Signed<From>>(source.Get<From>(n))) :
                                       int64_t(source.Get<From>(n));
    if constexpr (!Sat)
      r.Set<To>(i, static_cast<To>(value));
    else
    {
      const int64_t low = std::is_signed_v<To> ? std::numeric_limits<To>::min() : 0;
      const int64_t high = std::numeric_limits<To>::max();
      const int64_t clipped = std::clamp(value, low, high);
      using UTo = std::make_unsigned_t<To>;
      r.Set<UTo>(i, static_cast<UTo>(clipped));
      saturated |= value != clipped;
    }
  }
  if (saturated) state.vscr |= VSCR_SAT;
  return r;
}

template <typename From, typename To>
VectorRegister UnpackSigned(const VectorRegister& b, bool low)
{
  VectorRegister r;
  constexpr size_t count = 16 / sizeof(To);
  const size_t start = low ? count : 0;
  for (size_t i = 0; i < count; ++i)
    r.Set<To>(i, static_cast<To>(static_cast<Signed<To>>(static_cast<Signed<From>>(b.Get<From>(start + i)))));
  return r;
}

void SaturateWord(PowerPCState& state, VectorRegister& r, size_t i, int64_t value)
{
  const int64_t clipped = std::clamp(value, int64_t(INT32_MIN), int64_t(INT32_MAX));
  r.Set<u32>(i, static_cast<u32>(static_cast<s32>(clipped)));
  if (clipped != value) state.vscr |= VSCR_SAT;
}
}  // namespace

void Interpreter::Vector(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& state = interpreter.m_ppc_state;
  const PowerPC::VectorOpInfo* const op = PowerPC::DecodeVectorOp(inst);
  if (!op || !state.has_altivec || !state.msr.VEC)
  {
    unknown_instruction(interpreter, inst);
    return;
  }
  state.vector_used = true;
  const VectorFloatMode vector_float_mode(state);
  if (op->flags & PowerPC::VECTOR_HINT) return;

  const u32 d = inst.RD, ai = inst.RA, bi = inst.RB, ci = (inst.hex >> 6) & 31;
  const VectorRegister a = state.vr[ai], b = state.vr[bi], c = state.vr[ci];

  if (inst.OPCD == 31)
  {
    const u32 raw_ea = EA(state, inst);
    switch (inst.SUBOP10)
    {
    case 103: case 359:
    {
      const u32 ea = raw_ea & ~u32{15};
      VectorRegister loaded;
      loaded.Set<u64>(0, interpreter.m_mmu.Read<u64>(ea));
      loaded.Set<u64>(1, interpreter.m_mmu.Read<u64>(ea + 8));
      if (!(state.Exceptions & EXCEPTION_DSI)) state.vr[d] = loaded;
      return;
    }
    case 231: case 487:
    {
      const u32 ea = raw_ea & ~u32{15};
      interpreter.m_mmu.Write<u64>(state.vr[d].Get<u64>(0), ea);
      if (!(state.Exceptions & EXCEPTION_DSI))
        interpreter.m_mmu.Write<u64>(state.vr[d].Get<u64>(1), ea + 8);
      return;
    }
    case 7:
    {
      const u8 value = interpreter.m_mmu.Read<u8>(raw_ea);
      if (!(state.Exceptions & EXCEPTION_DSI)) state.vr[d].Set<u8>(raw_ea & 15, value);
      return;
    }
    case 39:
    {
      const u32 ea = raw_ea & ~u32{1};
      const u16 value = interpreter.m_mmu.Read<u16>(ea);
      if (!(state.Exceptions & EXCEPTION_DSI)) state.vr[d].Set<u16>((ea & 15) / 2, value);
      return;
    }
    case 71:
    {
      const u32 ea = raw_ea & ~u32{3};
      const u32 value = interpreter.m_mmu.Read<u32>(ea);
      if (!(state.Exceptions & EXCEPTION_DSI)) state.vr[d].Set<u32>((ea & 15) / 4, value);
      return;
    }
    case 135:
      interpreter.m_mmu.Write<u8>(state.vr[d].Get<u8>(raw_ea & 15), raw_ea);
      return;
    case 167:
    {
      const u32 ea = raw_ea & ~u32{1};
      interpreter.m_mmu.Write<u16>(state.vr[d].Get<u16>((ea & 15) / 2), ea);
      return;
    }
    case 199:
    {
      const u32 ea = raw_ea & ~u32{3};
      interpreter.m_mmu.Write<u32>(state.vr[d].Get<u32>((ea & 15) / 4), ea);
      return;
    }
    case 6: case 38:
    {
      VectorRegister r;
      const u8 shift = raw_ea & 15;
      for (size_t i = 0; i < 16; ++i)
        SetArchByte(r, i, inst.SUBOP10 == 6 ? u8(shift + i) : u8(16 - shift + i));
      state.vr[d] = r;
      return;
    }
    default:
      unknown_instruction(interpreter, inst);
      return;
    }
  }

  if (op->form == PowerPC::VectorForm::VA)
  {
    const u32 opcode = inst.hex & 0x3f;
    VectorRegister r;
    switch (opcode)
    {
    case 42:
      for (size_t i = 0; i < 16; ++i) r.bytes[i] = (a.bytes[i] & ~c.bytes[i]) | (b.bytes[i] & c.bytes[i]);
      break;
    case 43:
      for (size_t i = 0; i < 16; ++i)
      {
        const u8 select = ArchByte(c, i) & 31;
        SetArchByte(r, i, select < 16 ? ArchByte(a, select) : ArchByte(b, select - 16));
      }
      break;
    case 44:
    {
      const unsigned shift = (inst.hex >> 6) & 15;
      for (size_t i = 0; i < 16; ++i)
      {
        const size_t source = i + shift;
        SetArchByte(r, i, source < 16 ? ArchByte(a, source) : ArchByte(b, source - 16));
      }
      break;
    }
    case 46: case 47:
    {
      const bool nj = state.vscr & VSCR_NJ;
      for (size_t i = 0; i < 4; ++i)
      {
        const u32 ab = FloatBits(a, i, nj), bb = FloatBits(b, i, nj), cb = FloatBits(c, i, nj);
        if (const u32 nan = SelectNaN(ab, bb, cb))
        {
          r.Set<u32>(i, nan);
          continue;
        }
        const float av = std::bit_cast<float>(ab), bv = std::bit_cast<float>(bb);
        const float cv = std::bit_cast<float>(cb);
        const float value = opcode == 46 ? std::fma(av, cv, bv) : -std::fma(av, cv, -bv);
        SetFloatBits(r, i, std::isnan(value) ? 0x7fc00000 : std::bit_cast<u32>(value), nj);
      }
      break;
    }
    case 32: case 33:
      for (size_t i = 0; i < 8; ++i)
      {
        int64_t product = int64_t(static_cast<s16>(a.Get<u16>(i))) * static_cast<s16>(b.Get<u16>(i));
        if (opcode == 33) product += 0x4000;
        const int64_t value = (product >> 15) + static_cast<s16>(c.Get<u16>(i));
        const int64_t clipped = std::clamp<int64_t>(value, INT16_MIN, INT16_MAX);
        r.Set<u16>(i, static_cast<u16>(static_cast<s16>(clipped)));
        if (value != clipped) state.vscr |= VSCR_SAT;
      }
      break;
    case 34:
      for (size_t i = 0; i < 8; ++i)
        r.Set<u16>(i, static_cast<u16>(a.Get<u16>(i) * b.Get<u16>(i) + c.Get<u16>(i)));
      break;
    case 36: case 37: case 38: case 39: case 40: case 41:
      for (size_t i = 0; i < 4; ++i)
      {
        int64_t sum = opcode == 38 || opcode == 39 ? int64_t(c.Get<u32>(i)) :
                                                     int64_t(static_cast<s32>(c.Get<u32>(i)));
        if (opcode == 36 || opcode == 37)
        {
          sum = c.Get<u32>(i);
          for (size_t j = 0; j < 4; ++j)
          {
            const size_t n = i * 4 + j;
            sum += (opcode == 37 ? int64_t(static_cast<s8>(a.Get<u8>(n))) : a.Get<u8>(n)) * b.Get<u8>(n);
          }
        }
        else
        {
          for (size_t j = 0; j < 2; ++j)
          {
            const size_t n = i * 2 + j;
            const int64_t av = opcode >= 40 ? static_cast<s16>(a.Get<u16>(n)) : a.Get<u16>(n);
            const int64_t bv = opcode >= 40 ? static_cast<s16>(b.Get<u16>(n)) : b.Get<u16>(n);
            sum += av * bv;
          }
        }
        if (opcode == 39)
        {
          const uint64_t clipped = std::min<uint64_t>(std::max<int64_t>(sum, 0), UINT32_MAX);
          r.Set<u32>(i, static_cast<u32>(clipped));
          if (sum < 0 || uint64_t(sum) != clipped) state.vscr |= VSCR_SAT;
        }
        else if (opcode == 41) SaturateWord(state, r, i, sum);
        else r.Set<u32>(i, static_cast<u32>(sum));
      }
      break;
    default:
      unknown_instruction(interpreter, inst);
      return;
    }
    state.vr[d] = r;
    return;
  }

  const u32 encoded = inst.hex & 0x7ff;
  const bool record = (encoded & 0x400) != 0;
  const u32 opcode = op->form == PowerPC::VectorForm::VXR ? encoded & ~0x400u : encoded;
  VectorRegister r;
  switch (opcode)
  {
  case 0: r=Binary<u8>(a,b,[](u8 x,u8 y){return x+y;}); break;
  case 64: r=Binary<u16>(a,b,[](u16 x,u16 y){return x+y;}); break;
  case 128: r=Binary<u32>(a,b,[](u32 x,u32 y){return x+y;}); break;
  case 1024: r=Binary<u8>(a,b,[](u8 x,u8 y){return x-y;}); break;
  case 1088: r=Binary<u16>(a,b,[](u16 x,u16 y){return x-y;}); break;
  case 1152: r=Binary<u32>(a,b,[](u32 x,u32 y){return x-y;}); break;
  case 384: r=Binary<u32>(a,b,[](u32 x,u32 y){return u32(uint64_t(x)+y>UINT32_MAX);}); break;
  case 1408: r=Binary<u32>(a,b,[](u32 x,u32 y){return u32(x>=y);}); break;
  case 512: r=Saturating<u8,false,false>(state,a,b); break;
  case 576: r=Saturating<u16,false,false>(state,a,b); break;
  case 640: r=Saturating<u32,false,false>(state,a,b); break;
  case 768: r=Saturating<u8,true,false>(state,a,b); break;
  case 832: r=Saturating<u16,true,false>(state,a,b); break;
  case 896: r=Saturating<u32,true,false>(state,a,b); break;
  case 1536: r=Saturating<u8,false,true>(state,a,b); break;
  case 1600: r=Saturating<u16,false,true>(state,a,b); break;
  case 1664: r=Saturating<u32,false,true>(state,a,b); break;
  case 1792: r=Saturating<u8,true,true>(state,a,b); break;
  case 1856: r=Saturating<u16,true,true>(state,a,b); break;
  case 1920: r=Saturating<u32,true,true>(state,a,b); break;

  case 1026: r=Binary<u8>(a,b,[](u8 x,u8 y){return (unsigned(x)+y+1)>>1;}); break;
  case 1090: r=Binary<u16>(a,b,[](u16 x,u16 y){return (u32(x)+y+1)>>1;}); break;
  case 1154: r=Binary<u32>(a,b,[](u32 x,u32 y){return (uint64_t(x)+y+1)>>1;}); break;
  case 1282: r=Binary<u8>(a,b,[](u8 x,u8 y){return u8((int(static_cast<s8>(x))+static_cast<s8>(y)+1)>>1);}); break;
  case 1346: r=Binary<u16>(a,b,[](u16 x,u16 y){return u16((int(static_cast<s16>(x))+static_cast<s16>(y)+1)>>1);}); break;
  case 1410: r=Binary<u32>(a,b,[](u32 x,u32 y){return u32((int64_t(static_cast<s32>(x))+static_cast<s32>(y)+1)>>1);}); break;

  case 2: r=Binary<u8>(a,b,[](u8 x,u8 y){return std::max(x,y);}); break;
  case 66: r=Binary<u16>(a,b,[](u16 x,u16 y){return std::max(x,y);}); break;
  case 130: r=Binary<u32>(a,b,[](u32 x,u32 y){return std::max(x,y);}); break;
  case 258: r=Binary<u8>(a,b,[](u8 x,u8 y){return u8(std::max(static_cast<s8>(x),static_cast<s8>(y)));}); break;
  case 322: r=Binary<u16>(a,b,[](u16 x,u16 y){return u16(std::max(static_cast<s16>(x),static_cast<s16>(y)));}); break;
  case 386: r=Binary<u32>(a,b,[](u32 x,u32 y){return u32(std::max(static_cast<s32>(x),static_cast<s32>(y)));}); break;
  case 514: r=Binary<u8>(a,b,[](u8 x,u8 y){return std::min(x,y);}); break;
  case 578: r=Binary<u16>(a,b,[](u16 x,u16 y){return std::min(x,y);}); break;
  case 642: r=Binary<u32>(a,b,[](u32 x,u32 y){return std::min(x,y);}); break;
  case 770: r=Binary<u8>(a,b,[](u8 x,u8 y){return u8(std::min(static_cast<s8>(x),static_cast<s8>(y)));}); break;
  case 834: r=Binary<u16>(a,b,[](u16 x,u16 y){return u16(std::min(static_cast<s16>(x),static_cast<s16>(y)));}); break;
  case 898: r=Binary<u32>(a,b,[](u32 x,u32 y){return u32(std::min(static_cast<s32>(x),static_cast<s32>(y)));}); break;

  case 6: r=Compare<u8>(state,a,b,record,[](u8 x,u8 y){return x==y;}); break;
  case 70: r=Compare<u16>(state,a,b,record,[](u16 x,u16 y){return x==y;}); break;
  case 134: r=Compare<u32>(state,a,b,record,[](u32 x,u32 y){return x==y;}); break;
  case 518: r=Compare<u8>(state,a,b,record,[](u8 x,u8 y){return x>y;}); break;
  case 582: r=Compare<u16>(state,a,b,record,[](u16 x,u16 y){return x>y;}); break;
  case 646: r=Compare<u32>(state,a,b,record,[](u32 x,u32 y){return x>y;}); break;
  case 774: r=Compare<u8>(state,a,b,record,[](u8 x,u8 y){return static_cast<s8>(x)>static_cast<s8>(y);}); break;
  case 838: r=Compare<u16>(state,a,b,record,[](u16 x,u16 y){return static_cast<s16>(x)>static_cast<s16>(y);}); break;
  case 902: r=Compare<u32>(state,a,b,record,[](u32 x,u32 y){return static_cast<s32>(x)>static_cast<s32>(y);}); break;

  case 1028: for(size_t i=0;i<16;++i)r.bytes[i]=a.bytes[i]&b.bytes[i]; break;
  case 1092: for(size_t i=0;i<16;++i)r.bytes[i]=a.bytes[i]&~b.bytes[i]; break;
  case 1156: for(size_t i=0;i<16;++i)r.bytes[i]=a.bytes[i]|b.bytes[i]; break;
  case 1220: for(size_t i=0;i<16;++i)r.bytes[i]=a.bytes[i]^b.bytes[i]; break;
  case 1284: for(size_t i=0;i<16;++i)r.bytes[i]=~(a.bytes[i]|b.bytes[i]); break;
  case 4: r=Rotate<u8>(a,b); break;
  case 68: r=Rotate<u16>(a,b); break;
  case 132: r=Rotate<u32>(a,b); break;
  case 260: r=ShiftElements<u8,true>(a,b); break;
  case 324: r=ShiftElements<u16,true>(a,b); break;
  case 388: r=ShiftElements<u32,true>(a,b); break;
  case 516: r=ShiftElements<u8,false>(a,b); break;
  case 580: r=ShiftElements<u16,false>(a,b); break;
  case 644: r=ShiftElements<u32,false>(a,b); break;
  case 772: r=ShiftElements<u8,false,true>(a,b); break;
  case 836: r=ShiftElements<u16,false,true>(a,b); break;
  case 900: r=ShiftElements<u32,false,true>(a,b); break;
  case 452: case 708:
  {
    unsigned __int128 value;
    std::memcpy(&value,a.bytes,16);
    const unsigned shift=b.Get<u8>(15)&7;
    value=opcode==452?value<<shift:value>>shift;
    std::memcpy(r.bytes,&value,16);
    break;
  }
  case 1036: case 1100:
  {
    unsigned __int128 value;
    std::memcpy(&value,a.bytes,16);
    const unsigned shift=(b.Get<u8>(15)>>3)&15;
    value=opcode==1036?value<<(shift*8):value>>(shift*8);
    std::memcpy(r.bytes,&value,16);
    break;
  }

  case 8: case 264: case 520: case 776:
    for(size_t i=0;i<8;++i)
    {
      const size_t n=i*2+((opcode==8||opcode==264)?1:0);
      if(opcode==264||opcode==776)
        r.Set<u16>(i,u16(s16(static_cast<s8>(a.Get<u8>(n)))*s16(static_cast<s8>(b.Get<u8>(n)))));
      else r.Set<u16>(i,u16(a.Get<u8>(n)*b.Get<u8>(n)));
    }
    break;
  case 72: case 328: case 584: case 840:
    for(size_t i=0;i<4;++i)
    {
      const size_t n=i*2+((opcode==72||opcode==328)?1:0);
      if(opcode==328||opcode==840)
        r.Set<u32>(i,u32(s32(static_cast<s16>(a.Get<u16>(n)))*s32(static_cast<s16>(b.Get<u16>(n)))));
      else r.Set<u32>(i,u32(a.Get<u16>(n))*b.Get<u16>(n));
    }
    break;

  case 12: case 268:
    for(size_t i=0;i<8;++i){const size_t n=(opcode==12?0:8)+i;r.Set<u8>(i*2,a.Get<u8>(n));r.Set<u8>(i*2+1,b.Get<u8>(n));}
    break;
  case 76: case 332:
    for(size_t i=0;i<4;++i){const size_t n=(opcode==76?0:4)+i;r.Set<u16>(i*2,a.Get<u16>(n));r.Set<u16>(i*2+1,b.Get<u16>(n));}
    break;
  case 140: case 396:
    for(size_t i=0;i<2;++i){const size_t n=(opcode==140?0:2)+i;r.Set<u32>(i*2,a.Get<u32>(n));r.Set<u32>(i*2+1,b.Get<u32>(n));}
    break;
  case 14: r=Pack<u16,u8,false,false>(state,a,b); break;
  case 78: r=Pack<u32,u16,false,false>(state,a,b); break;
  case 142: r=Pack<u16,u8,false,true>(state,a,b); break;
  case 206: r=Pack<u32,u16,false,true>(state,a,b); break;
  case 270: r=Pack<u16,u8,true,true>(state,a,b); break;
  case 334: r=Pack<u32,u16,true,true>(state,a,b); break;
  case 398: r=Pack<u16,s8,true,true>(state,a,b); break;
  case 462: r=Pack<u32,s16,true,true>(state,a,b); break;
  case 526: r=UnpackSigned<u8,u16>(b,false); break;
  case 590: r=UnpackSigned<u16,u32>(b,false); break;
  case 654: r=UnpackSigned<u8,u16>(b,true); break;
  case 718: r=UnpackSigned<u16,u32>(b,true); break;
  case 782:
    for(size_t i=0;i<8;++i)
    {
      const VectorRegister& source=i<4?a:b;
      const u32 x=source.Get<u32>(i&3);
      r.Set<u16>(i,u16(((x>>9)&0x8000)|((x>>9)&0x7c00)|((x>>6)&0x03e0)|((x>>3)&0x001f)));
    }
    break;
  case 846: case 974:
    for(size_t i=0;i<4;++i)
    {
      const u16 x=b.Get<u16>((opcode==846?0:4)+i);
      const u32 alpha=(x&0x8000)?0xff:0;
      r.Set<u32>(i,(alpha<<24)|(((x>>10)&31)<<16)|(((x>>5)&31)<<8)|(x&31));
    }
    break;

  case 524: for(size_t i=0;i<16;++i)r.Set<u8>(i,b.Get<u8>(ai&15)); break;
  case 588: for(size_t i=0;i<8;++i)r.Set<u16>(i,b.Get<u16>(ai&7)); break;
  case 652: for(size_t i=0;i<4;++i)r.Set<u32>(i,b.Get<u32>(ai&3)); break;
  case 780:
  {
    const s8 value=static_cast<s8>((ai&16)?(ai|~31u):ai);
    for(size_t i=0;i<16;++i)r.Set<u8>(i,u8(value));
    break;
  }
  case 844:
  {
    const s16 value=static_cast<s16>((ai&16)?(ai|~31u):ai);
    for(size_t i=0;i<8;++i)r.Set<u16>(i,u16(value));
    break;
  }
  case 908:
  {
    const s32 value=static_cast<s32>((ai&16)?(ai|~31u):ai);
    for(size_t i=0;i<4;++i)r.Set<u32>(i,u32(value));
    break;
  }

  case 1540: r.Set<u32>(3,state.vscr&(VSCR_NJ|VSCR_SAT)); break;
  case 1604: state.vscr=b.Get<u32>(3)&(VSCR_NJ|VSCR_SAT); return;
  case 10: case 74: case 1034: case 1098:
  {
    const bool nj=state.vscr&VSCR_NJ;
    for(size_t i=0;i<4;++i)
    {
      const u32 ab=FloatBits(a,i,nj),bb=FloatBits(b,i,nj);
      const u32 result=opcode==10?FPBinary(ab,bb,false):opcode==74?FPBinary(ab,bb,true):
                       FPMinMax(ab,bb,opcode==1098);
      SetFloatBits(r,i,result,nj);
    }
    break;
  }
  case 266: case 330: case 394: case 458: case 522: case 586: case 650: case 714:
  {
    const bool nj=state.vscr&VSCR_NJ;
    for(size_t i=0;i<4;++i)
    {
      const u32 xb=FloatBits(b,i,nj);
      if(IsNaNBits(xb))
      {
        SetFloatBits(r,i,QuietNaN(xb),nj);
        continue;
      }
      const float x=std::bit_cast<float>(xb);
      float y;
      switch(opcode){case 266:y=1.0f/x;break;case 330:
        if(x<0){SetFloatBits(r,i,0x7fc00000,nj);continue;}y=1.0f/std::sqrt(x);break;
      case 394:y=std::exp2(x);break;case 458:
        if(x<0){SetFloatBits(r,i,0x7fc00000,nj);continue;}y=std::log2(x);break;
      case 522:y=std::nearbyint(x);break;case 586:y=std::trunc(x);break;
      case 650:y=std::ceil(x);break;default:y=std::floor(x);break;}
      SetFloat(r,i,y,nj);
    }
    break;
  }
  case 778: case 842:
  {
    const float scale=std::ldexp(1.0f,-int(ai));
    for(size_t i=0;i<4;++i)
    {
      const float value=opcode==778?float(b.Get<u32>(i)):float(static_cast<s32>(b.Get<u32>(i)));
      SetFloat(r,i,value*scale,state.vscr&VSCR_NJ);
    }
    break;
  }
  case 906: case 970:
  {
    const float scale=std::ldexp(1.0f,int(ai));
    for(size_t i=0;i<4;++i)
    {
      const float x=GetFloat(b,i,state.vscr&VSCR_NJ)*scale;
      if(opcode==906)
      {
        const double clipped=std::isnan(x)?0:std::clamp<double>(std::trunc(x),0,UINT32_MAX);
        r.Set<u32>(i,u32(clipped));
        if(!std::isnan(x)&&clipped!=std::trunc(x))state.vscr|=VSCR_SAT;
      }
      else
      {
        const double clipped=std::isnan(x)?0:std::clamp<double>(std::trunc(x),INT32_MIN,INT32_MAX);
        r.Set<u32>(i,u32(s32(clipped)));
        if(!std::isnan(x)&&clipped!=std::trunc(x))state.vscr|=VSCR_SAT;
      }
    }
    break;
  }
  case 198: case 454: case 710:
  {
    const bool nj=state.vscr&VSCR_NJ;
    bool all=true,none=true;
    for(size_t i=0;i<4;++i)
    {
      const float x=GetFloat(a,i,nj),y=GetFloat(b,i,nj);
      const bool value=opcode==198?x==y:(opcode==454?x>=y:x>y);
      r.Set<u32>(i,value?UINT32_MAX:0);all&=value;none&=!value;
    }
    if(record)state.cr.SetField(6,all?8:(none?2:0));
    break;
  }
  case 966:
  {
    const bool nj=state.vscr&VSCR_NJ;
    bool all_in=true;
    for(size_t i=0;i<4;++i)
    {
      const float x=GetFloat(a,i,nj),bound=GetFloat(b,i,nj);
      const u32 value=(!(x<=bound)?0x80000000u:0)|(!(x>=-bound)?0x40000000u:0);
      r.Set<u32>(i,value);all_in&=value==0;
    }
    if(record)state.cr.SetField(6,all_in?2:0);
    break;
  }

  case 1544: case 1800:
    for(size_t i=0;i<4;++i)
    {
      int64_t sum=opcode==1544?int64_t(b.Get<u32>(i)):int64_t(static_cast<s32>(b.Get<u32>(i)));
      for(size_t j=0;j<4;++j)sum+=opcode==1544?a.Get<u8>(i*4+j):static_cast<s8>(a.Get<u8>(i*4+j));
      if(opcode==1544)
      {
        const uint64_t clipped=std::min<uint64_t>(std::max<int64_t>(sum,0),UINT32_MAX);
        r.Set<u32>(i,u32(clipped));if(sum<0||uint64_t(sum)!=clipped)state.vscr|=VSCR_SAT;
      }
      else SaturateWord(state,r,i,sum);
    }
    break;
  case 1608:
    for(size_t i=0;i<4;++i)SaturateWord(state,r,i,int64_t(static_cast<s16>(a.Get<u16>(i*2)))+static_cast<s16>(a.Get<u16>(i*2+1))+static_cast<s32>(b.Get<u32>(i)));
    break;
  case 1672:
    SaturateWord(state,r,1,int64_t(static_cast<s32>(a.Get<u32>(0)))+static_cast<s32>(a.Get<u32>(1))+static_cast<s32>(b.Get<u32>(1)));
    SaturateWord(state,r,3,int64_t(static_cast<s32>(a.Get<u32>(2)))+static_cast<s32>(a.Get<u32>(3))+static_cast<s32>(b.Get<u32>(3)));
    break;
  case 1928:
  {
    int64_t sum=static_cast<s32>(b.Get<u32>(3));
    for(size_t i=0;i<4;++i)sum+=static_cast<s32>(a.Get<u32>(i));
    SaturateWord(state,r,3,sum);
    break;
  }
  default: unknown_instruction(interpreter,inst); return;
  }
  state.vr[d]=r;
}
