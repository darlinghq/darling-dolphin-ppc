// Copyright 2008 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/JitCommon/JitCache.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <utility>

#include "Common/Align.h"
#include "Common/CommonTypes.h"
#include "Core/PowerPC/Gekko.h"
#include "Core/PowerPC/JitCommon/JitBase.h"
#include "Core/PowerPC/PowerPC.h"

#ifdef _WIN32
#include <windows.h>
#endif

bool JitBlock::OverlapsPhysicalRange(u32 address, u64 end) const
{
  return physical_addresses.overlaps(address, end);
}

namespace
{
constexpr u64 ADDRESS_SPACE_END = u64{1} << 32;

// The end of [address, address + length) in 64 bits, clipped to the end of the address space
u64 RangeEnd(u32 address, u32 length)
{
  return std::min(u64{address} + length, ADDRESS_SPACE_END);
}
}  // namespace

JitBaseBlockCache::JitBaseBlockCache(JitBase& jit) : m_jit{jit}
{
}

JitBaseBlockCache::~JitBaseBlockCache() = default;

bool JitBaseBlockCache::Init()
{
  if (!valid_block.IsValid())
  {
    ERROR_LOG_FMT(DYNA_REC, "Failed to create valid_block");
    return false;
  }

  Clear();

  return true;
}

void JitBaseBlockCache::Shutdown()
{
}

// This clears the JIT cache. It's called from JitCache.cpp when the JIT cache
// is full and when saving and loading states.
void JitBaseBlockCache::Clear()
{
  for (auto& e : block_map)
  {
    DestroyBlock(e.second);
  }
  block_map.clear();
  links_to.clear();
  block_range_map.clear();

  valid_block.Clear();
}

bool JitBaseBlockCache::Reset()
{
  Shutdown();
  return Init();
}

JitBlock** JitBaseBlockCache::GetFastBlockMapFallback()
{
  return m_fast_block_map_fallback.data();
}

JitBlock* JitBaseBlockCache::AllocateBlock(u32 em_address)
{
  // Guest addresses are never translated: the physical address is the effective one.
  const u32 physical_address = em_address;
  JitBlock& b = block_map.emplace(physical_address, JitBlock{})->second;
  b.effectiveAddress = em_address;
  b.physicalAddress = physical_address;
  b.feature_flags = m_jit.m_ppc_state.feature_flags;
  b.linkData.clear();
  b.fast_block_map_index = 0;
  return &b;
}

void JitBaseBlockCache::FinalizeBlock(JitBlock& block, bool block_link,
                                      const PPCAnalyst::CodeBlock& code_block)
{
  size_t index = FastLookupIndexForAddress(block.effectiveAddress);
  m_fast_block_map_fallback[index] = &block;
  block.fast_block_map_index = index;

  block.physical_addresses = code_block.m_physical_addresses;

  block.originalSize = code_block.m_num_instructions;

  for (auto [range_start, range_end] : block.physical_addresses)
  {
    valid_block.SetBits(range_start / VALID_BLOCK_CACHE_LINE_SIZE,
                        Common::DivideRoundingUp(range_end, VALID_BLOCK_CACHE_LINE_SIZE));

    for (u64 i = range_start & BLOCK_RANGE_MAP_MASK; i < range_end; i += BLOCK_RANGE_SIZE)
      block_range_map[static_cast<u32>(i)].insert(&block);
  }

  if (block_link)
  {
    for (const auto& e : block.linkData)
    {
      links_to[e.exitAddress].insert(&block);
    }

    LinkBlock(block);
  }
}

JitBlock* JitBaseBlockCache::GetBlockFromStartAddress(u32 addr, CPUEmuFeatureFlags feature_flags)
{
  auto iter = block_map.equal_range(addr);
  for (; iter.first != iter.second; iter.first++)
  {
    JitBlock& b = iter.first->second;
    if (b.effectiveAddress == addr && b.feature_flags == feature_flags)
      return &b;
  }

  return nullptr;
}

const u8* JitBaseBlockCache::Dispatch()
{
  const auto& ppc_state = m_jit.m_ppc_state;

  JitBlock* block = m_fast_block_map_fallback[FastLookupIndexForAddress(ppc_state.pc)];

  if (!block || block->effectiveAddress != ppc_state.pc ||
      block->feature_flags != ppc_state.feature_flags)
  {
    block = MoveBlockIntoFastCache(ppc_state.pc, ppc_state.feature_flags);
  }

  if (!block)
    return nullptr;

  return block->normalEntry;
}

void JitBaseBlockCache::InvalidateICacheLine(u32 address)
{
  InvalidateICache(address & ~0x1f, 32);
}

void JitBaseBlockCache::InvalidateICache(u32 address, u32 length)
{
  if (length == 0)
    return;

  // Optimization for the case of invalidating a single cache line, which is used by the dcb*
  // instructions. If the valid_block bit for that cacheline is not set, we can safely skip
  // the remaining invalidation logic.
  bool destroy_block = true;
  if (length == 32 && (address & 0x1fu) == 0)
  {
    if (!valid_block.TestBit(address / VALID_BLOCK_CACHE_LINE_SIZE))
      destroy_block = false;
    else
      valid_block.ClearBit(address / VALID_BLOCK_CACHE_LINE_SIZE);
  }
  else if (length > 32)
  {
    // Even if we can't check the set for optimization, we still want to remove all fully covered
    // cache lines from the valid_block set so that later calls don't try to invalidate already
    // cleared regions.
    const u64 covered_block_start = (u64{address} + 0x1f) / VALID_BLOCK_CACHE_LINE_SIZE;
    const u64 covered_block_end = RangeEnd(address, length) / VALID_BLOCK_CACHE_LINE_SIZE;
    valid_block.ClearBits(covered_block_start, covered_block_end);
  }

  if (destroy_block)
  {
    // destroy JIT blocks
    ErasePhysicalRange(address, length);
  }
}

void JitBaseBlockCache::ErasePhysicalRange(u32 address, u32 length)
{
  const u64 range_end = RangeEnd(address, length);

  // Iterate over all macro blocks which overlap the given range.
  auto start = block_range_map.lower_bound(address & BLOCK_RANGE_MAP_MASK);
  auto end = range_end == ADDRESS_SPACE_END ? block_range_map.end() :
                                              block_range_map.lower_bound(range_end);
  while (start != end)
  {
    // Iterate over all blocks in the macro block.
    auto iter = start->second.begin();
    while (iter != start->second.end())
    {
      JitBlock* block = *iter;
      if (block->OverlapsPhysicalRange(address, range_end))
      {
        // If the block overlaps, also remove all other occupied slots in the other macro blocks.
        // This will leak empty macro blocks, but they may be reused or cleared later on.
        for (auto [range_start, block_end] : block->physical_addresses)
        {
          DEBUG_ASSERT(range_start != block_end);
          for (u64 i = range_start & BLOCK_RANGE_MAP_MASK; i < block_end; i += BLOCK_RANGE_SIZE)
          {
            if (i != start->first)
              block_range_map[static_cast<u32>(i)].erase(block);
          }
        }

        // And remove the block. A block that follows a branch contains code that is not at its
        // start, so the change must start its count again too.
        m_jit.ForgetColdHits(block->effectiveAddress, 4);
        DestroyBlock(*block);
        auto block_map_iter = block_map.equal_range(block->physicalAddress);
        while (block_map_iter.first != block_map_iter.second)
        {
          if (&block_map_iter.first->second == block)
          {
            block_map.erase(block_map_iter.first);
            break;
          }
          block_map_iter.first++;
        }
        iter = start->second.erase(iter);
      }
      else
      {
        iter++;
      }
    }

    // If the macro block is empty, drop it.
    if (start->second.empty())
      start = block_range_map.erase(start);
    else
      start++;
  }
}

void JitBaseBlockCache::EraseSingleBlock(const JitBlock& block)
{
  const auto equal_range = block_map.equal_range(block.physicalAddress);
  const auto block_map_iter = std::ranges::find(equal_range.first, equal_range.second, &block,
                                                [](const auto& kv) { return &kv.second; });
  if (block_map_iter == equal_range.second) [[unlikely]]
    return;

  JitBlock& mutable_block = block_map_iter->second;

  for (auto [range_start, range_end] : mutable_block.physical_addresses)
  {
    for (u64 i = range_start & BLOCK_RANGE_MAP_MASK; i < range_end; i += BLOCK_RANGE_SIZE)
      block_range_map[static_cast<u32>(i)].erase(&mutable_block);
  }

  m_jit.ForgetColdHits(mutable_block.effectiveAddress, 4);
  DestroyBlock(mutable_block);
  block_map.erase(block_map_iter);  // The original JitBlock reference is now dangling.
}

const u32* JitBaseBlockCache::GetBlockBitSet() const
{
  return valid_block.GetRawMemory();
}

void JitBaseBlockCache::WriteDestroyBlock(const JitBlock& block)
{
}

// Block linker
// Make sure to have as many blocks as possible compiled before calling this
// It's O(N), so it's fast :)
// Can be faster by doing a queue for blocks to link up, and only process those
// Should probably be done

void JitBaseBlockCache::LinkBlockExits(JitBlock& block)
{
  for (auto& e : block.linkData)
  {
    if (!e.linkStatus)
    {
      JitBlock* destinationBlock = GetBlockFromStartAddress(e.exitAddress, block.feature_flags);
      if (destinationBlock)
      {
        WriteLinkBlock(e, destinationBlock);
        e.linkStatus = true;
      }
    }
  }
}

void JitBaseBlockCache::LinkBlock(JitBlock& block)
{
  LinkBlockExits(block);
  const auto it = links_to.find(block.effectiveAddress);
  if (it == links_to.end())
    return;

  for (JitBlock* b2 : it->second)
  {
    if (block.feature_flags == b2->feature_flags)
      LinkBlockExits(*b2);
  }
}

void JitBaseBlockCache::UnlinkBlock(const JitBlock& block)
{
  // Unlink all exits of this block.
  for (auto& e : block.linkData)
  {
    WriteLinkBlock(e, nullptr);
  }

  // Unlink all exits of other blocks which points to this block
  const auto it = links_to.find(block.effectiveAddress);
  if (it == links_to.end())
    return;
  for (JitBlock* sourceBlock : it->second)
  {
    if (sourceBlock->feature_flags != block.feature_flags)
      continue;

    for (auto& e : sourceBlock->linkData)
    {
      if (e.exitAddress == block.effectiveAddress)
      {
        WriteLinkBlock(e, nullptr);
        e.linkStatus = false;
      }
    }
  }
}

IndirectSlot* JitBaseBlockCache::AllocateIndirectSlot(JitBlock& block)
{
  if (m_free_indirect_slots.empty())
  {
    IndirectSlot* chunk =
        m_indirect_slot_chunks.emplace_back(std::make_unique<IndirectSlot[]>(INDIRECT_SLOTS_PER_CHUNK))
            .get();
    for (size_t i = INDIRECT_SLOTS_PER_CHUNK; i > 0; i--)
      m_free_indirect_slots.push_back(&chunk[i - 1]);
  }
  IndirectSlot* slot = m_free_indirect_slots.back();
  m_free_indirect_slots.pop_back();
  *slot = {};
  block.indirectSlots.push_back(slot);
  return slot;
}

void JitBaseBlockCache::ReleaseIndirectSlots(JitBlock& block)
{
  for (IndirectSlot* slot : block.indirectSlots)
    slot->exit = nullptr;
  m_free_indirect_slots.insert(m_free_indirect_slots.end(), block.indirectSlots.begin(),
                               block.indirectSlots.end());
  block.indirectSlots.clear();
}

void JitBaseBlockCache::ChangeIndirectEpoch()
{
  m_indirect_epoch += INDIRECT_EPOCH_STEP;
  if (m_indirect_epoch != 0)
    return;

  // The epoch wrapped: a slot filled 2^32 changes ago would match again
  for (const auto& chunk : m_indirect_slot_chunks)
  {
    for (size_t i = 0; i < INDIRECT_SLOTS_PER_CHUNK; i++)
      chunk[i].key = 0;
  }
  m_indirect_epoch = INDIRECT_EPOCH_STEP;
}

void JitBaseBlockCache::DestroyBlock(JitBlock& block)
{
  ChangeIndirectEpoch();
  ReleaseIndirectSlots(block);

  if (m_fast_block_map_fallback[block.fast_block_map_index] == &block)
    m_fast_block_map_fallback[block.fast_block_map_index] = nullptr;

  UnlinkBlock(block);

  // Delete linking addresses
  for (const auto& e : block.linkData)
  {
    auto it = links_to.find(e.exitAddress);
    if (it == links_to.end())
      continue;
    it->second.erase(&block);
    if (it->second.empty())
      links_to.erase(it);
  }

  // Raise an signal if we are going to call this block again
  WriteDestroyBlock(block);
}

JitBlock* JitBaseBlockCache::MoveBlockIntoFastCache(u32 addr, CPUEmuFeatureFlags feature_flags)
{
  JitBlock* block = GetBlockFromStartAddress(addr, feature_flags);

  if (!block)
    return nullptr;

  // Drop old fast block map entry
  if (m_fast_block_map_fallback[block->fast_block_map_index] == block)
    m_fast_block_map_fallback[block->fast_block_map_index] = nullptr;

  // And create a new one
  size_t index = FastLookupIndexForAddress(addr);
  m_fast_block_map_fallback[index] = block;
  block->fast_block_map_index = index;

  return block;
}

size_t JitBaseBlockCache::FastLookupIndexForAddress(u32 address)
{
  return (address >> 2) & FAST_BLOCK_MAP_FALLBACK_MASK;
}
