// Copyright 2008 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <tuple>
#include <type_traits>

#include "Common/CommonTypes.h"

#include "Core/PowerPC/ConditionRegister.h"
#include "Core/PowerPC/Gekko.h"

// The state's layout depends on _M_X86_64, which the build defines for x86_64 hosts
#if defined(__x86_64__) && !defined(_M_X86_64)
#error "_M_X86_64 must be defined when building for x86_64"
#endif

struct JitBlock;

namespace PowerPC
{
struct PairedSingle
{
  u64 PS0AsU64() const { return ps0; }
  u64 PS1AsU64() const { return ps1; }

  u32 PS0AsU32() const { return static_cast<u32>(ps0); }
  u32 PS1AsU32() const { return static_cast<u32>(ps1); }

  double PS0AsDouble() const;
  double PS1AsDouble() const;

  void SetPS0(u64 value) { ps0 = value; }
  void SetPS0(double value);

  void SetPS1(u64 value) { ps1 = value; }
  void SetPS1(double value);

  void SetBoth(u64 lhs, u64 rhs)
  {
    SetPS0(lhs);
    SetPS1(rhs);
  }
  void SetBoth(double lhs, double rhs)
  {
    SetPS0(lhs);
    SetPS1(rhs);
  }

  void Fill(u64 value) { SetBoth(value, value); }
  void Fill(double value) { SetBoth(value, value); }

  u64 ps0 = 0;
  u64 ps1 = 0;
};
// Paired single must be standard layout in order for offsetof to work, which is used by the JITs
static_assert(std::is_standard_layout<PairedSingle>(), "PairedSingle must be standard layout");

// A vector register is kept in host SIMD order: byte 0 in memory is the least-significant byte of
// the 128-bit register. On the little-endian hosts supported by this library this lets SSE and NEON
// operate directly on integer lanes. PowerPC's big-endian byte element N is bytes[15 - N]; the
// element accessors make that reversal explicit. Quad-word loads and stores reverse all 16 bytes.
struct alignas(16) VectorRegister
{
  u8 bytes[16]{};

  template <typename T>
  T Get(size_t element) const
  {
    static_assert(std::is_unsigned_v<T> && sizeof(T) <= 8);
    T value;
    std::memcpy(&value, bytes + sizeof(bytes) - (element + 1) * sizeof(T), sizeof(T));
    return value;
  }

  template <typename T>
  void Set(size_t element, T value)
  {
    static_assert(std::is_unsigned_v<T> && sizeof(T) <= 8);
    std::memcpy(bytes + sizeof(bytes) - (element + 1) * sizeof(T), &value, sizeof(T));
  }
};
static_assert(sizeof(VectorRegister) == 16);
static_assert(std::is_trivially_copyable_v<VectorRegister>);

// This contains the entire user-mode state of the emulated PowerPC CPU.
//
// The layout is the one upstream's JITs address. To minimize code size on x86, as much useful stuff
// as possible is in the first 256 bytes (above_fits_in_first_0x100); ps is larger than that by
// itself, so it comes later there. On AArch64 pc and npc must be in the first 260 bytes, for LDP and
// STP, and gpr and ps close to them.
struct PowerPCState
{
  u32 pc = 0;  // program counter
  u32 npc = 0;

  // Storage for the stack pointer of the BLR optimization.
  u8* stored_stack_pointer = nullptr;

  u32 gpr[32]{};  // General purpose registers. r1 = stack pointer.

#ifndef _M_X86_64
  // The floating-point registers. Only ps0 is used: paired singles are the Gekko's.
  alignas(16) PairedSingle ps[32];
#endif

  ConditionRegister cr{};

  UReg_MSR msr;      // machine state register
  UReg_FPSCR fpscr;  // floating point flags/status bits

  CPUEmuFeatureFlags feature_flags{};

  // Exception management.
  u32 Exceptions = 0;

  // The sc word that raised EXCEPTION_SYSCALL, whose LEV field the host looks at.
  u32 syscall_inst = 0;

  // Counts down as instructions run; JIT blocks subtract their cost from it.
  int downcount = 0;

  // XER, reformatted into byte fields for easier access.
  u8 xer_ca = 0;
  u8 xer_so_ov = 0;  // format: (SO << 1) | OV
  // The byte count of lswx and stswx, and the compare byte of lscbx
  u16 xer_stringctrl = 0;

  // The reservation of lwarx for stwcx.: its address and the word lwarx loaded, as stored in memory.
  u32 reserve_address = 0;
  u32 reserve_value = 0;
  bool reserve = false;

  // Jit64's native arithmetic does not classify every result: it stores the result's bits here, and
  // FPSCR[FPRF] in `fpscr` is stale until somebody needs it (FPRF_NOT_LAZY: it is not stale). The
  // interpreter and the JIT write it into `fpscr` before an instruction that reads or partly writes
  // FPRF, before every call to the host and at the end of a run. A result is never stored with the
  // bits of FPRF_NOT_LAZY: only zero and normal numbers are.
  static constexpr u64 FPRF_NOT_LAZY = ~u64{0};
  u64 fprf_lazy = FPRF_NOT_LAZY;

#ifdef _M_X86_64
  // This member exists only for the purpose of an assertion that its offset <= 0x100.
  std::tuple<> above_fits_in_first_0x100;

  // The floating-point registers. Only ps0 is used: paired singles are the Gekko's.
  alignas(16) PairedSingle ps[32];
#endif

  // special purpose registers. JitArm64 needs 64-bit alignment for SPR_TL.
  alignas(8) u32 spr[1024]{};

  // The base of the guest's memory in the host's address space (MMU::GetBase()), for the JITs.
  u8* mem_ptr = nullptr;

  // What a JIT dispatcher loads with one offset from this state instead of materializing a pointer
  // for each: the context's pending-invalidations flag and fast block map. The JIT publishes them
  // at every poll (JitBase::PublishDispatchPointers), after the host's calls, so a state that a
  // host copies from another context holds the right ones by the next unlinked jump.
  const std::atomic<bool>* pending_invalidations = nullptr;
  JitBlock** fast_block_map = nullptr;

  // Kept after the fields addressed with short JIT displacements. VSCR uses architectural bit
  // numbering: NJ is represented by host bit 16 and sticky SAT by host bit 0.
  alignas(16) VectorRegister vr[32];
  u32 vscr = 0;
  bool has_altivec = false;
  bool vector_used = false;

  void UpdateCR1()
  {
    cr.SetField(1, (fpscr.FX << 3) | (fpscr.FEX << 2) | (fpscr.VX << 1) | fpscr.OX);
  }

  void SetCarry(u32 ca) { xer_ca = ca; }

  u32 GetCarry() const { return xer_ca; }

  UReg_XER GetXER() const
  {
    u32 xer = 0;
    xer |= xer_stringctrl;
    xer |= xer_ca << XER_CA_SHIFT;
    xer |= xer_so_ov << XER_OV_SHIFT;
    return UReg_XER{xer};
  }

  void SetXER(UReg_XER new_xer)
  {
    xer_stringctrl = new_xer.BYTE_COUNT + (new_xer.BYTE_CMP << 8);
    xer_ca = new_xer.CA;
    xer_so_ov = (new_xer.SO << 1) + new_xer.OV;
  }

  u32 GetXER_SO() const { return xer_so_ov >> 1; }

  void SetXER_SO(bool value) { xer_so_ov |= static_cast<u32>(value) << 1; }

  u32 GetXER_OV() const { return xer_so_ov & 1; }

  void SetXER_OV(bool value)
  {
    xer_so_ov = (xer_so_ov & 0xFE) | static_cast<u32>(value);
    SetXER_SO(value);
  }

  // FPSCR as the guest sees it, and a write of all of it, for code outside the cores (which leave
  // nothing pending in the state they show to it)
  UReg_FPSCR GetFPSCR() const;
  void SetFPSCR(u32 hex)
  {
    fpscr.Hex = hex;
    fprf_lazy = FPRF_NOT_LAZY;
  }
  void MaterializeFPRF()
  {
    if (fprf_lazy != FPRF_NOT_LAZY)
      SetFPSCR(GetFPSCR().Hex);
  }

  void UpdateFPRFDouble(double dvalue);
  void UpdateFPRFSingle(float fvalue);
};

// offsetof, which the JITs use, needs a standard-layout type
static_assert(std::is_standard_layout_v<PowerPCState>, "PowerPCState must be standard layout");
// Nested runs save and restore the whole state with memcpy
static_assert(std::is_trivially_copyable_v<PowerPCState>, "PowerPCState must be trivially copyable");
#ifdef _M_X86_64
static_assert(offsetof(PowerPCState, above_fits_in_first_0x100) <= 0x100,
              "top of PowerPCState too big");
#endif

// Easy register access macros.
#define HID0(ppc_state) ((UReg_HID0&)(ppc_state).spr[SPR_HID0])

#define LR(ppc_state) (ppc_state).spr[SPR_LR]
#define CTR(ppc_state) (ppc_state).spr[SPR_CTR]
#define SRR0(ppc_state) (ppc_state).spr[SPR_SRR0]
#define SRR1(ppc_state) (ppc_state).spr[SPR_SRR1]
#define TL(ppc_state) (ppc_state).spr[SPR_TL]
#define TU(ppc_state) (ppc_state).spr[SPR_TU]

void RoundingModeUpdated(PowerPCState& ppc_state);

// PowerPCState is trivially copyable but not copy-assignable (its bit fields are not), so a host
// that runs a nested guest saves the state with the copy constructor and restores it with this.
inline void CopyState(PowerPCState& to, const PowerPCState& from)
{
  std::memcpy(static_cast<void*>(&to), &from, sizeof(to));
}

}  // namespace PowerPC
