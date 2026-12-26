// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

// Builds the smallest JitBase and its block cache, and checks that a block is found at its guest
// address and dropped by an invalidation, and that invalidating an empty cache does nothing.

#include <cstdio>
#include <utility>
#include <vector>

#include <sys/mman.h>

#include "Common/CommonTypes.h"
#include "Core/PowerPC/CPUContext.h"
#include "Core/PowerPC/CodeProtection.h"
#include "Core/PowerPC/JitCommon/ColdHits.h"
#include "Core/PowerPC/JitCommon/JitBase.h"
#include "Core/PowerPC/JitCommon/JitCache.h"

namespace
{
int s_failures = 0;

#define CHECK_EQ(a, b)                                                                             \
  do                                                                                               \
  {                                                                                                \
    const auto va = (a);                                                                           \
    const auto vb = (b);                                                                           \
    if (!(va == vb))                                                                               \
    {                                                                                              \
      std::fprintf(stderr, "%s:%d: %s != %s\n", __FILE__, __LINE__, #a, #b);                       \
      ++s_failures;                                                                                \
    }                                                                                              \
  } while (0)

class StubBlockCache final : public JitBaseBlockCache
{
public:
  using JitBaseBlockCache::JitBaseBlockCache;

  // (exit address, destination) of every link written; a null destination is an unlink.
  std::vector<std::pair<u32, const JitBlock*>> links;

private:
  void WriteLinkBlock(const JitBlock::LinkData& source, const JitBlock* dest) override
  {
    links.emplace_back(source.exitAddress, dest);
  }
};

class StubJit final : public JitBase
{
public:
  explicit StubJit(PowerPC::CPUContext& context) : JitBase(context), m_cache(*this) {}

  bool Init() override { return m_cache.Init(); }
  void Shutdown() override { m_cache.Shutdown(); }
  void ClearCache() override { m_cache.Clear(); }
  void Run() override {}
  PowerPC::RunEnd Run(PowerPC::Host&, int) override { return PowerPC::RunEnd::Stop; }
  void SingleStep() override {}
  const char* GetName() const override { return "stub"; }
  StubBlockCache& Cache() { return m_cache; }
  JitBaseBlockCache* GetBlockCache() override { return &m_cache; }
  void Jit(u32) override {}
  void EraseSingleBlock(const JitBlock& block) override { m_cache.EraseSingleBlock(block); }
  std::vector<MemoryStats> GetMemoryStats() const override { return {}; }
  const CommonAsmRoutinesBase* GetAsmRoutines() override { return nullptr; }
  bool HandleFault(uintptr_t, SContext*) override { return false; }

private:
  StubBlockCache m_cache;
};

void TestBlockCache()
{
  PowerPC::CPUContext context(0);
  StubJit jit(context);
  CHECK_EQ(jit.Init(), true);
  StubBlockCache& cache = jit.Cache();

  // Nothing to find, nothing to drop.
  CHECK_EQ(cache.GetBlockCount(), size_t{0});
  context.GetPPCState().pc = 0x1010;
  CHECK_EQ(cache.Dispatch() == nullptr, true);
  cache.InvalidateICache(0, 0xffffffff);
  cache.InvalidateICacheLine(0x1000);
  CHECK_EQ(cache.GetBlockCount(), size_t{0});

  // A block of two words at 0x1010 is found there, and only an overlapping invalidation drops it.
  PPCAnalyst::CodeBlock code_block;
  code_block.m_physical_addresses.insert(0x1010, 0x1018);
  code_block.m_num_instructions = 2;
  static u8 entry;
  JitBlock* block = cache.AllocateBlock(0x1010);
  CHECK_EQ(block->physicalAddress, 0x1010u);
  block->normalEntry = &entry;
  cache.FinalizeBlock(*block, false, code_block);
  CHECK_EQ(cache.GetBlockCount(), size_t{1});
  CHECK_EQ(cache.Dispatch() == &entry, true);
  // The assembly dispatchers index this map by (pc >> 2) & 0xffff.
  CHECK_EQ(cache.GetFastBlockMapFallback()[(0x1010 >> 2) & 0xffff] == block, true);

  // The range is [0x1010, 0x1018): only a range that shares a byte with it drops the block.
  cache.InvalidateICache(0x2000, 0x1000);
  cache.InvalidateICache(0x1018, 4);
  cache.InvalidateICache(0x100c, 4);
  CHECK_EQ(cache.GetBlockCount(), size_t{1});
  cache.InvalidateICache(0x1017, 1);
  CHECK_EQ(cache.GetBlockCount(), size_t{0});
  CHECK_EQ(cache.Dispatch() == nullptr, true);

  // A cache line invalidation drops a block in that line.
  block = cache.AllocateBlock(0x1010);
  block->normalEntry = &entry;
  cache.FinalizeBlock(*block, false, code_block);
  cache.InvalidateICacheLine(0x1014);
  CHECK_EQ(cache.GetBlockCount(), size_t{0});

  // Invalidating the target of a link unlinks the source, which can be linked again.
  PPCAnalyst::CodeBlock source_code;
  source_code.m_physical_addresses.insert(0x2000, 0x2004);
  JitBlock* target = cache.AllocateBlock(0x1010);
  target->normalEntry = &entry;
  cache.FinalizeBlock(*target, true, code_block);
  JitBlock* source = cache.AllocateBlock(0x2000);
  source->normalEntry = &entry;
  source->linkData.push_back({});
  source->linkData[0].exitAddress = 0x1010;
  cache.FinalizeBlock(*source, true, source_code);
  CHECK_EQ(cache.links.size(), size_t{1});
  CHECK_EQ(source->linkData[0].linkStatus, true);
  cache.InvalidateICache(0x1010, 4);
  CHECK_EQ(cache.links.size(), size_t{2});
  CHECK_EQ(cache.links.back().first, 0x1010u);
  CHECK_EQ(cache.links.back().second == nullptr, true);
  CHECK_EQ(source->linkData[0].linkStatus, false);

  // Clear drops what is left.
  block = cache.AllocateBlock(0x1010);
  block->normalEntry = &entry;
  cache.FinalizeBlock(*block, false, code_block);
  jit.ClearCache();
  CHECK_EQ(cache.GetBlockCount(), size_t{0});
  CHECK_EQ(cache.Dispatch() == nullptr, true);
}

// Ranges that end at 4 GiB: the last page, the last word, and a block that wraps around to address 0
void TestTopOfAddressSpace()
{
  PowerPC::CPUContext context(0);
  StubJit jit(context);
  CHECK_EQ(jit.Init(), true);
  StubBlockCache& cache = jit.Cache();
  static u8 entry;

  constexpr u64 END = u64{1} << 32;
  // [0xfffffff8, 4 GiB) and, wrapped, [0, 4)
  const auto add_block = [&](u32 address, bool wraps)
  {
    PPCAnalyst::CodeBlock code_block;
    code_block.m_physical_addresses.insert(address, END);
    if (wraps)
      code_block.m_physical_addresses.insert(0, 4);
    JitBlock* block = cache.AllocateBlock(address);
    block->normalEntry = &entry;
    cache.FinalizeBlock(*block, false, code_block);
  };
  const auto dropped = [&](void (*invalidate)(StubBlockCache&), u32 address, bool wraps)
  {
    add_block(address, wraps);
    invalidate(cache);
    const bool gone = cache.GetBlockCount() == 0;
    jit.ClearCache();
    return gone;
  };

  CHECK_EQ(dropped([](StubBlockCache& c) { c.InvalidateICache(0xffff8000, 0x8000); }, 0xffff8000,
                   false),
           true);
  CHECK_EQ(dropped([](StubBlockCache& c) { c.InvalidateICache(0xfffffffc, 4); }, 0xfffffff8,
                   false),
           true);
  CHECK_EQ(dropped([](StubBlockCache& c) { c.InvalidateICacheLine(0xfffffffc); }, 0xfffffff8,
                   false),
           true);
  CHECK_EQ(dropped([](StubBlockCache& c) { c.InvalidateICache(0, 0xffffffff); }, 0xfffffff8,
                   false),
           true);
  CHECK_EQ(dropped([](StubBlockCache& c) { c.InvalidateICache(0, 4); }, 0xfffffff8, true), true);
  // The part of a range past 4 GiB is ignored
  CHECK_EQ(dropped([](StubBlockCache& c) { c.InvalidateICache(0xfffffff0, 0x100); }, 0xfffffff8,
                   false),
           true);
  // The words before the block are not its own
  CHECK_EQ(dropped([](StubBlockCache& c) { c.InvalidateICache(0xffffffe0, 0x18); }, 0xfffffff8,
                   false),
           false);
  CHECK_EQ(dropped([](StubBlockCache& c) { c.InvalidateICache(0x4, 0xfffffff4); }, 0xfffffff8,
                   true),
           false);
  CHECK_EQ(dropped([](StubBlockCache& c) { c.InvalidateICache(0x4, 0xfffffffc); }, 0xfffffff8,
                   true),
           true);
}

// Which pages ProtectCode reports as read-only: every page that shares a byte with the range, no
// more, whatever else shares their 32-bit word of the table.
void TestProtectCode()
{
  using PowerPC::IsCodeReadOnly;
  using PowerPC::ProtectCode;
  constexpr int RX = PROT_READ | PROT_EXEC;
  constexpr int RWX = PROT_READ | PROT_WRITE | PROT_EXEC;

  CHECK_EQ(IsCodeReadOnly(0x1000), false);  // nothing was reported

  ProtectCode(0x1000, 0x2000, RX);
  CHECK_EQ(IsCodeReadOnly(0xfff), false);
  CHECK_EQ(IsCodeReadOnly(0x1000), true);
  CHECK_EQ(IsCodeReadOnly(0x2fff), true);
  CHECK_EQ(IsCodeReadOnly(0x3000), false);

  // A range that starts and ends inside pages covers both of them
  ProtectCode(0x5800, 0x1000, PROT_EXEC);
  CHECK_EQ(IsCodeReadOnly(0x4fff), false);
  CHECK_EQ(IsCodeReadOnly(0x5000), true);
  CHECK_EQ(IsCodeReadOnly(0x6fff), true);
  CHECK_EQ(IsCodeReadOnly(0x7000), false);

  // A writable page is not read-only, and its neighbours stay as they were
  ProtectCode(0x2000, 0x1000, RWX);
  CHECK_EQ(IsCodeReadOnly(0x1000), true);
  CHECK_EQ(IsCodeReadOnly(0x2000), false);
  CHECK_EQ(IsCodeReadOnly(0x6000), true);
  ProtectCode(0x2000, 0x1000, RX);
  CHECK_EQ(IsCodeReadOnly(0x2000), true);

  // PROT_NONE, which is what munmap reports, forgets
  ProtectCode(0x1000, 0x1000, PROT_NONE);
  CHECK_EQ(IsCodeReadOnly(0x1000), false);
  CHECK_EQ(IsCodeReadOnly(0x2000), true);

  ProtectCode(0x2000, 0, PROT_NONE);  // an empty range changes nothing
  CHECK_EQ(IsCodeReadOnly(0x2000), true);

  // The last page, and a range past the top that ignores what is beyond and does not wrap to 0
  ProtectCode(0xffffffff, 1, RX);
  CHECK_EQ(IsCodeReadOnly(0xfffff000), true);
  CHECK_EQ(IsCodeReadOnly(0xffffefff), false);
  ProtectCode(0xffff8000, 0x10000, RX);
  CHECK_EQ(IsCodeReadOnly(0xffff8000), true);
  CHECK_EQ(IsCodeReadOnly(0xffff7fff), false);
  CHECK_EQ(IsCodeReadOnly(0), false);
  ProtectCode(0, 0xffffffff, PROT_NONE);
  ProtectCode(0xffffffff, 1, PROT_NONE);
  CHECK_EQ(IsCodeReadOnly(0xffffffff), false);
  CHECK_EQ(IsCodeReadOnly(0x2000), false);
}

// The counts are per word, saturate, are forgotten by a range that touches the word's bytes, and
// stay within MAX_PAGES tables whatever is counted and forgotten.
void TestColdHits()
{
  ColdHits hits;
  CHECK_EQ(hits.Hit(0x1000), 1u);
  CHECK_EQ(hits.Hit(0x1000), 2u);
  CHECK_EQ(hits.Hit(0x1004), 1u);
  CHECK_EQ(hits.Hit(0x1ffc), 1u);
  hits.Forget(0x1002, 1);  // a byte of the word at 0x1000
  CHECK_EQ(hits.Hit(0x1000), 1u);
  CHECK_EQ(hits.Hit(0x1004), 2u);
  hits.Forget(0x1000, 0);
  CHECK_EQ(hits.Hit(0x1004), 3u);
  hits.Forget(0x1004, 0x1000);  // to the next page's first word
  CHECK_EQ(hits.Hit(0x1004), 1u);
  CHECK_EQ(hits.Hit(0x1ffc), 1u);
  CHECK_EQ(hits.Hit(0x1000), 2u);
  hits.Forget(0x0ffc, 8);  // the last word before the page, and its first
  CHECK_EQ(hits.Hit(0x1000), 1u);

  for (int i = 0; i < 300; i++)
    hits.Hit(0x2000);
  CHECK_EQ(hits.Hit(0x2000), 255u);

  // Every page of the range is forgotten, and a table that is emptied entirely goes
  hits.Clear();
  for (u32 page = 0; page < 8; page++)
    hits.Hit(page << 12);
  CHECK_EQ(hits.PageCount(), size_t{8});
  hits.Forget(0x1000, 0x3000);
  CHECK_EQ(hits.PageCount(), size_t{5});
  CHECK_EQ(hits.Hit(0x1000), 1u);
  CHECK_EQ(hits.Hit(0x3000), 1u);
  CHECK_EQ(hits.Hit(0x4000), 2u);
  // A range wider than the tables that exist walks them, and the top of the address space
  hits.Forget(0, 0xffffffff);
  CHECK_EQ(hits.PageCount(), size_t{0});
  CHECK_EQ(hits.Hit(0x4000), 1u);
  hits.Forget(0, 0xffffffff);
  hits.Hit(0xfffff000);
  hits.Hit(0xfffffffc);
  hits.Forget(0xfffffffc, 0xffffffff);
  CHECK_EQ(hits.Hit(0xfffffffc), 1u);
  CHECK_EQ(hits.Hit(0xfffff000), 2u);

  // A program with more than 4 MiB of code is counted like a small one
  hits.Clear();
  for (u32 page = 0; page < 4096; page++)
    CHECK_EQ(hits.Hit(page << 12), 1u);
  for (u32 page = 0; page < 4096; page++)
    CHECK_EQ(hits.Hit(page << 12), 2u);

  // Bounded: a page that cannot get a table counts as saturated and costs no other count
  hits.Clear();
  for (u32 page = 0; page < ColdHits::MAX_PAGES; page++)
    CHECK_EQ(hits.Hit(page << 12), 1u);
  CHECK_EQ(hits.Peek(ColdHits::MAX_PAGES << 12), ColdHits::SATURATED);
  for (u32 page = ColdHits::MAX_PAGES; page < 5 * ColdHits::MAX_PAGES; page++)
  {
    CHECK_EQ(hits.Hit(page << 12), ColdHits::SATURATED);
    CHECK_EQ(hits.PageCount(), ColdHits::MAX_PAGES);
  }
  CHECK_EQ(hits.Hit(0), 2u);
  CHECK_EQ(hits.Peek((ColdHits::MAX_PAGES - 1) << 12), 1u);
  // Forgetting a table makes room for the next page
  hits.Forget(0, 0x1000);
  CHECK_EQ(hits.Hit(ColdHits::MAX_PAGES << 12), 1u);
}
}  // namespace

int main()
{
  TestBlockCache();
  TestTopOfAddressSpace();
  TestProtectCode();
  TestColdHits();
  if (s_failures != 0)
  {
    std::fprintf(stderr, "%d check(s) failed\n", s_failures);
    return 1;
  }
  std::puts("ok");
  return 0;
}
