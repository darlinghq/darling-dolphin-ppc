// Copyright 2008 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <bitset>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Common/CommonTypes.h"
#include "Common/LazyMemoryRegionBitSet.h"
#include "Common/RangeSet.h"
#include "Core/PowerPC/Gekko.h"
#include "Core/PowerPC/PPCAnalyst.h"

class JitBase;

// offsetof is only conditionally supported for non-standard layout types,
// so this struct needs to have a standard layout.
struct JitBlockData
{
  // Memory range this code block takes up in near and far code caches.
  u8* near_begin;
  u8* near_end;
  u8* far_begin;
  u8* far_end;

  // The normal entry point for the block, returned by Dispatch().
  u8* normalEntry;

  // The features that this block was compiled with support for.
  CPUEmuFeatureFlags feature_flags;
  // The effective address (PC) for the beginning of the block.
  u32 effectiveAddress;
  // The physical address of the code represented by this block.
  // Various maps in the cache are indexed by this (block_map
  // and valid_block in particular). This is useful because of
  // of the way the instruction cache works on PowerPC.
  u32 physicalAddress;
  // The number of PPC instructions represented by this block. Mostly
  // useful for logging.
  u32 originalSize;
  // This tracks the position of this block within the fast block cache.
  // We only allow each block to have one map entry.
  size_t fast_block_map_index;
};
static_assert(std::is_standard_layout_v<JitBlockData>, "JitBlockData must have a standard layout");

// What an indirect exit remembers: the last target it left for, as `key` (the target pc, with the
// cache's epoch above it) and the `entry` of that target's block. Standard layout, as emitted code
// reads it.
struct IndirectSlot
{
  u64 key;
  u64 entry;
  // How many misses in a row found the slot filled for this epoch with another target; a hit
  // clears it
  u64 changes;
  // The code that compares the slot, which is made to skip it once the slot has changed too often;
  // null once the slot is handed back
  u8* exit;
};
static_assert(std::is_standard_layout_v<IndirectSlot> && sizeof(IndirectSlot) == 32);

// A JitBlock is a block of compiled code which corresponds to the PowerPC
// code at a given address.
//
// The notion of the address of a block is a bit complicated because of the
// way address translation works, but basically it's the combination of an
// effective address, the address translation bits in MSR, and the physical
// address.
struct JitBlock : public JitBlockData
{
  // [address, end) shares a byte with the block. `end` is 64 bits so that a range may end at 4 GiB.
  bool OverlapsPhysicalRange(u32 address, u64 end) const;

  // Information about exits to a known address from this block.
  // This is used to implement block linking.
  struct LinkData
  {
    u8* exitPtrs;  // to be able to rewrite the exit jump
#ifdef _M_ARM_64
    const u8* exitFarcode;
#endif
    u32 exitAddress;
    bool linkStatus;  // is it already linked?
    bool call;
  };
  std::vector<LinkData> linkData;

  // The slots of this block's indirect exits, handed back to the cache when the block is destroyed.
  std::vector<IndirectSlot*> indirectSlots;

  // This set stores all physical addresses of all occupied instructions. 64 bits, because the
  // range of the last word of the address space ends at 4 GiB.
  Common::RangeSet<u64> physical_addresses;

  // The guest words this block was translated from, if any of its pages is not known to be
  // read-only (plan section 3); empty for a block that needs no check. The block compares them with
  // the guest's memory when it is entered, and is translated again if one changed.
  struct VerifiedWord
  {
    u32 address;
    u32 hex;
  };
  std::vector<VerifiedWord> verified_words;
};

typedef void (*CompiledCode)();

class JitBaseBlockCache
{
public:
  static constexpr u32 FAST_BLOCK_MAP_FALLBACK_ELEMENTS = 0x10000;
  static constexpr u32 FAST_BLOCK_MAP_FALLBACK_MASK = FAST_BLOCK_MAP_FALLBACK_ELEMENTS - 1;

  explicit JitBaseBlockCache(JitBase& jit);
  virtual ~JitBaseBlockCache();

  [[nodiscard]] virtual bool Init();
  void Shutdown();
  void Clear();
  [[nodiscard]] bool Reset();

  // Code Cache
  JitBlock** GetFastBlockMapFallback();
  std::size_t GetBlockCount() const { return block_map.size(); }

  JitBlock* AllocateBlock(u32 em_address);
  void FinalizeBlock(JitBlock& block, bool block_link, const PPCAnalyst::CodeBlock& code_block);

  // Look for the block in the slow but accurate way.
  // This function shall be used if FastLookupIndexForAddress() failed.
  // This might return nullptr if there is no such block.
  JitBlock* GetBlockFromStartAddress(u32 em_address, CPUEmuFeatureFlags feature_flags);

  // Get the normal entry for the block associated with the current program
  // counter. This will JIT code if necessary. (This is the reference
  // implementation; high-performance JITs will want to use a custom
  // assembly version.)
  const u8* Dispatch();

  // Drops the blocks that share a byte with [address, address + length). The part of the range
  // past 4 GiB is ignored, so (0, 0xffffffff) covers every instruction.
  void InvalidateICache(u32 address, u32 length);
  void InvalidateICacheLine(u32 address);
  void ErasePhysicalRange(u32 address, u32 length);
  void EraseSingleBlock(const JitBlock& block);

  const u32* GetBlockBitSet() const;

  // A slot for an indirect exit of `block`, which starts empty. An exit jumps to slot->entry when
  // slot->key equals (the target pc | *GetIndirectEpoch()). Destroying any block changes the epoch,
  // so every entry the exits remember stops matching at once, and each one is filled again from the
  // fast block map, which only holds blocks that still exist.
  IndirectSlot* AllocateIndirectSlot(JitBlock& block);
  // The misses in a row, each on another target, after which an exit stops using its slot: a site
  // that keeps changing target (a virtual call that sees many classes) loses more to the compare and
  // the fill than it gains from a hit. A hit clears the count, so a site that hits at least once in
  // nine calls is never cut off. One that never hits is, after eight calls: that includes a return
  // from a function that two places call alternately. Only speed changes; the exit then takes the
  // dispatcher, which gives the same result.
  static constexpr u64 INDIRECT_MEGAMORPHIC_CHANGES = 8;
  u64 GetMegamorphicExits() const { return m_megamorphic_exits; }
  void CountMegamorphicExit() { m_megamorphic_exits++; }
  const u64* GetIndirectEpoch() const { return &m_indirect_epoch; }

protected:
  virtual void DestroyBlock(JitBlock& block);

  JitBase& m_jit;

private:
  virtual void WriteLinkBlock(const JitBlock::LinkData& source, const JitBlock* dest) = 0;
  virtual void WriteDestroyBlock(const JitBlock& block);

  void LinkBlockExits(JitBlock& block);
  void LinkBlock(JitBlock& block);
  void UnlinkBlock(const JitBlock& block);

  void ReleaseIndirectSlots(JitBlock& block);
  void ChangeIndirectEpoch();

  JitBlock* MoveBlockIntoFastCache(u32 em_address, CPUEmuFeatureFlags feature_flags);

  // Fast but risky block lookup based on fast_block_map.
  size_t FastLookupIndexForAddress(u32 address);

  // links_to hold all exit points of all valid blocks in a reverse way.
  // It is used to query all blocks which links to an address.
  std::unordered_map<u32, std::unordered_set<JitBlock*>> links_to;  // destination_PC -> number

  // Map indexed by the physical address of the entry point.
  // This is used to query the block based on the current PC in a slow way.
  std::multimap<u32, JitBlock> block_map;  // start_addr -> block

  // Range of overlapping code indexed by a masked physical address.
  // This is used for invalidation of memory regions. The range is grouped
  // in macro blocks of each 0x100 bytes.
  static constexpr u32 BLOCK_RANGE_SIZE = 0x100;
  static constexpr u32 BLOCK_RANGE_MAP_MASK = ~(BLOCK_RANGE_SIZE - 1);
  std::map<u32, std::unordered_set<JitBlock*>> block_range_map;

  // This bitset shows which cachelines overlap with any blocks.
  // It is used to provide a fast way to query if no icache invalidation is needed.
  static constexpr u32 VALID_BLOCK_CACHE_LINE_SIZE = 32;
  Common::LazyMemoryRegionBitSet valid_block{(1ULL << 32) / VALID_BLOCK_CACHE_LINE_SIZE};

  // The epoch is kept in the high half of the key, so it is never 0 and an empty slot never matches.
  static constexpr u64 INDIRECT_EPOCH_STEP = u64{1} << 32;
  static constexpr size_t INDIRECT_SLOTS_PER_CHUNK = 256;
  u64 m_indirect_epoch = INDIRECT_EPOCH_STEP;
  u64 m_megamorphic_exits = 0;
  std::vector<std::unique_ptr<IndirectSlot[]>> m_indirect_slot_chunks;
  std::vector<IndirectSlot*> m_free_indirect_slots;

  // The block for each pc, for the assembly dispatcher to jump to quickly.
  std::array<JitBlock*, FAST_BLOCK_MAP_FALLBACK_ELEMENTS>
      m_fast_block_map_fallback{};  // start_addr & mask -> number
};
