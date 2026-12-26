// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/MMU.h"

#include <concepts>

#include "Core/PowerPC/Gekko.h"
#include "Core/PowerPC/HostFault.h"
#include "Core/PowerPC/PowerPC.h"

namespace PowerPC
{
namespace
{
// Runs `access` under a guard: a host fault in it is the guest's DSI.
template <typename F>
void GuardedFromJit(MMU& mmu, F access)
{
  u32 fault_address;
  if (!Guarded(mmu.GetBase(), access, &fault_address))
  {
    PowerPCState& ppc_state = mmu.GetPPCState();
    ppc_state.Exceptions |= EXCEPTION_DSI;
    ppc_state.spr[SPR_DAR] = fault_address;
  }
}
}  // namespace

void ClearDCacheLineFromJit(MMU& mmu, u32 address)
{
  GuardedFromJit(mmu, [&] { mmu.ClearDCacheLine(address); });
}

template <std::unsigned_integral T>
Common::MakeAtLeastU32<T> ReadFromJit(MMU& mmu, u32 address)
{
  T value = 0;
  GuardedFromJit(mmu, [&] { value = mmu.Read<T>(address); });
  return value;
}
template u32 ReadFromJit<u8>(MMU& mmu, u32 address);
template u32 ReadFromJit<u16>(MMU& mmu, u32 address);
template u32 ReadFromJit<u32>(MMU& mmu, u32 address);
template u64 ReadFromJit<u64>(MMU& mmu, u32 address);

template <std::unsigned_integral T>
void WriteFromJit(MMU& mmu, Common::MakeAtLeastU32<T> var, u32 address)
{
  GuardedFromJit(mmu, [&] { mmu.Write<T>(var, address); });
}
template void WriteFromJit<u8>(MMU& mmu, u32 var, u32 address);
template void WriteFromJit<u16>(MMU& mmu, u32 var, u32 address);
template void WriteFromJit<u32>(MMU& mmu, u32 var, u32 address);
template void WriteFromJit<u64>(MMU& mmu, u64 var, u32 address);

void WriteU16SwapFromJit(MMU& mmu, u32 var, u32 address)
{
  GuardedFromJit(mmu, [&] { mmu.Write_U16_Swap(var, address); });
}

void WriteU32SwapFromJit(MMU& mmu, u32 var, u32 address)
{
  GuardedFromJit(mmu, [&] { mmu.Write_U32_Swap(var, address); });
}

void WriteU64SwapFromJit(MMU& mmu, u64 var, u32 address)
{
  GuardedFromJit(mmu, [&] { mmu.Write_U64_Swap(var, address); });
}

u32 CompareAndSwapRaw32FromJit(MMU& mmu, u32 address, u32 expected, u32 desired)
{
  bool stored = false;
  GuardedFromJit(mmu, [&] { stored = mmu.CompareAndSwapRaw32(address, expected, desired); });
  return stored ? 1 : 0;
}

void ReadVectorFromJit(MMU& mmu, u32 address, VectorRegister* destination)
{
  VectorRegister value{};
  bool completed = false;
  GuardedFromJit(mmu, [&] {
    const u8* const memory = mmu.HostAddress(address);
    for (size_t i = 0; i < 16; ++i)
      value.bytes[15 - i] = memory[i];
    completed = true;
  });
  if (completed)
    *destination = value;
}

void WriteVectorFromJit(MMU& mmu, u32 address, const VectorRegister* source)
{
  GuardedFromJit(mmu, [&] {
    u8* const memory = mmu.HostAddress(address);
    for (size_t i = 0; i < 16; ++i)
      memory[i] = source->bytes[15 - i];
  });
}
}  // namespace PowerPC
