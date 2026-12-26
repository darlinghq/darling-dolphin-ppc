// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "Common/CommonTypes.h"
#include "Common/TypeUtils.h"
#include "Core/PowerPC/HostFault.h"

namespace PowerPC
{
struct PowerPCState;
struct VectorRegister;

struct TryReadInstResult
{
  bool valid = false;
  u32 hex = 0;
  u32 physical_address = 0;  // the guest address: there is no translation
};

// The guest's memory as one flat, big-endian 4 GiB space: guest address `ea` is host address
// base + ea, where base may be 0 (the guest's memory is the host's low 4 GiB). The host maps what is
// valid; an access to anything else faults on the host, which the host turns into the guest's
// exception with PowerPC::HandleHostFault. There is no address translation, cache or MMIO.
class MMU
{
public:
  // The widest guest access, in bytes (lfd, stfd). A fault at base + 2^32 + n, n < MAX_ACCESS, is a
  // straddling access's: the JIT's fastmem filters accept it and the slow path wraps it.
  static constexpr uintptr_t MAX_ACCESS = 16;

  // `ppc_state` is the state of the thread that uses this view: the accesses of the JIT's slow path
  // raise a DSI in it when the host faults.
  MMU(uintptr_t base, PowerPCState& ppc_state) : m_base(base), m_ppc_state(ppc_state) {}
  MMU(u8* base, PowerPCState& ppc_state)
      : m_base(reinterpret_cast<uintptr_t>(base)), m_ppc_state(ppc_state)
  {
  }

  uintptr_t GetBase() const { return m_base; }
  PowerPCState& GetPPCState() const { return m_ppc_state; }
  u8* HostAddress(u32 address) const { return reinterpret_cast<u8*>(m_base + address); }

  // The caller keeps at least one host page after base + 2^32 inaccessible (PROT_NONE), so that the
  // JIT's inlined [base + ea] access to a straddling address faults and falls back to this wrap
  // instead of reading or writing host memory. The interpreter and the cached core do not need it.
  // An access that ends past 4 GiB wraps to address 0, byte by byte, as the address arithmetic does
  // (upstream Dolphin's software path does the same). A store that wraps onto an inaccessible
  // address 0 writes the top bytes and then raises the DSI. The bytes are accessed in ascending
  // order, through volatile (the compiler would otherwise reorder or merge them), so the DSI's DAR
  // is the first inaccessible byte: the access's own address when the top is inaccessible, 0 when
  // only the low block is. Upstream continues past a faulting byte and reports the last one
  // instead.
  template <typename T>
  T Read(u32 address) const
  {
    static_assert(std::is_unsigned_v<T>);
    T value;
    if (u64(address) + sizeof(T) > (u64(1) << 32)) [[unlikely]]
    {
      u8 bytes[sizeof(T)];
      for (size_t i = 0; i < sizeof(T); i++)
        bytes[i] = *static_cast<volatile u8*>(HostAddress(address + u32(i)));
      std::memcpy(&value, bytes, sizeof(T));
    }
    else
    {
      std::memcpy(&value, HostAddress(address), sizeof(T));
    }
    return FromBigEndian(value);
  }

  template <typename T>
  void Write(T value, u32 address) const
  {
    static_assert(std::is_unsigned_v<T>);
    value = FromBigEndian(value);
    if (u64(address) + sizeof(T) > (u64(1) << 32)) [[unlikely]]
    {
      u8 bytes[sizeof(T)];
      std::memcpy(bytes, &value, sizeof(T));
      for (size_t i = 0; i < sizeof(T); i++)
        *static_cast<volatile u8*>(HostAddress(address + u32(i))) = bytes[i];
    }
    else
    {
      std::memcpy(HostAddress(address), &value, sizeof(T));
    }
  }

  // The instruction at `address`. Never 0 for a fetch that worked: 0 is not a valid instruction.
  u32 Read_Opcode(u32 address) const { return Read<u32>(address); }

  // The instruction at `address`, or valid = false if the host faults reading it. This is the
  // translator's read: a word it cannot read ends a block and is not an exception.
  TryReadInstResult TryReadInstruction(u32 address) const
  {
    TryReadInstResult result;
    result.physical_address = address;
    result.valid = Guarded(m_base, [&] { result.hex = Read_Opcode(address); });
    return result;
  }

  // sthbrx and stwbrx: the value is stored byte-reversed, that is little-endian.
  void Write_U16_Swap(u32 value, u32 address) const { Write<u16>(std::byteswap(u16(value)), address); }
  void Write_U32_Swap(u32 value, u32 address) const { Write<u32>(std::byteswap(value), address); }
  void Write_U64_Swap(u64 value, u32 address) const { Write<u64>(std::byteswap(value), address); }

  // The word at `address` (aligned) as stored, that is big-endian, read atomically.
  u32 ReadRaw32(u32 address) const
  {
    return std::atomic_ref<u32>(*reinterpret_cast<u32*>(HostAddress(address)))
        .load(std::memory_order_acquire);
  }

  // Stores `desired` at `address` (aligned) if the word there is still `expected`, atomically with
  // respect to every host thread. Both are as stored, that is big-endian.
  bool CompareAndSwapRaw32(u32 address, u32 expected, u32 desired) const
  {
    return std::atomic_ref<u32>(*reinterpret_cast<u32*>(HostAddress(address)))
        .compare_exchange_strong(expected, desired, std::memory_order_acq_rel);
  }

  // dcbz: a cache block is 32 bytes on the PowerPC 750 and 7400.
  static constexpr u32 CACHE_BLOCK_SIZE = 32;
  void ClearDCacheLine(u32 address) const
  {
    std::memset(HostAddress(address & ~(CACHE_BLOCK_SIZE - 1)), 0, CACHE_BLOCK_SIZE);
  }

  template <typename T>
  static T FromBigEndian(T value)
  {
    if constexpr (sizeof(T) == 1 || std::endian::native == std::endian::big)
      return value;
    else
      return std::byteswap(value);
  }

private:
  uintptr_t m_base;
  PowerPCState& m_ppc_state;
};

// What the JIT's slow path of a guest access calls. An access that faults on the host does not
// return a value or store one: it sets EXCEPTION_DSI in the state of the MMU and the guest address
// that faulted in DAR (the value the interpreter reports), and the JIT leaves the block for it.
void ClearDCacheLineFromJit(MMU& mmu, u32 address);
template <std::unsigned_integral T>
Common::MakeAtLeastU32<T> ReadFromJit(MMU& mmu, u32 address);
template <std::unsigned_integral T>
void WriteFromJit(MMU& mmu, Common::MakeAtLeastU32<T> var, u32 address);
void WriteU16SwapFromJit(MMU& mmu, u32 var, u32 address);
void WriteU32SwapFromJit(MMU& mmu, u32 var, u32 address);
void WriteU64SwapFromJit(MMU& mmu, u64 var, u32 address);
u32 CompareAndSwapRaw32FromJit(MMU& mmu, u32 address, u32 expected, u32 desired);
void ReadVectorFromJit(MMU& mmu, u32 address, VectorRegister* destination);
void WriteVectorFromJit(MMU& mmu, u32 address, const VectorRegister* source);
}  // namespace PowerPC
