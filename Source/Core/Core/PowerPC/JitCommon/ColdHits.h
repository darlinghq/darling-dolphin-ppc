// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <unordered_map>

#include "Common/CommonTypes.h"

// How often each guest address was entered as a block start without a block to run, for a JIT that
// interprets a block's first hits and translates it only after that. Only a heuristic: forgetting a
// count never changes what the guest does, it only delays the translation.
//
// The memory is bounded: a count is a byte, kept in a 1 KiB table for each 4 KiB page that had a
// hit, allocated on the first hit, with at most MAX_PAGES tables. That is a quarter of the size of
// the code entered, at most 16 MiB (plus the map's own overhead) for 64 MiB of code, in each JIT
// that counts. A start on a page that cannot get a table counts as SATURATED, so it is translated at
// once and no other count is lost.
class ColdHits
{
public:
  static constexpr size_t MAX_PAGES = 16384;
  static constexpr unsigned SATURATED = 255;

  // Counts a hit at `address` and returns the hits so far (saturating at SATURATED)
  unsigned Hit(u32 address)
  {
    auto it = m_pages.find(address >> PAGE_BITS);
    if (it == m_pages.end())
    {
      if (m_pages.size() >= MAX_PAGES)
        return SATURATED;
      it = m_pages.try_emplace(address >> PAGE_BITS).first;
    }
    u8& hits = it->second[(address & PAGE_MASK) >> 2];
    if (hits != SATURATED)
      hits++;
    return hits;
  }

  // The hits so far at `address`, without counting one
  unsigned Peek(u32 address) const
  {
    const auto it = m_pages.find(address >> PAGE_BITS);
    if (it == m_pages.end())
      return m_pages.size() >= MAX_PAGES ? SATURATED : 0;
    return it->second[(address & PAGE_MASK) >> 2];
  }

  // Forgets the counts of the words that share a byte with [address, address + length)
  void Forget(u32 address, u32 length)
  {
    if (m_pages.empty() || length == 0)
      return;
    const u64 first = address & ~u64{3};
    const u64 last = std::min((u64{address} + length + 3) & ~u64{3}, u64{1} << 32);  // exclusive
    const u64 first_page = first >> PAGE_BITS;
    const u64 last_page = (last - 1) >> PAGE_BITS;
    if (last_page - first_page + 1 > m_pages.size())
    {
      for (auto it = m_pages.begin(); it != m_pages.end();)
        it = ForgetInPage(it, first, last) ? m_pages.erase(it) : std::next(it);
      return;
    }
    for (u64 page = first_page; page <= last_page; page++)
    {
      const auto it = m_pages.find(static_cast<u32>(page));
      if (it != m_pages.end() && ForgetInPage(it, first, last))
        m_pages.erase(it);
    }
  }

  void Clear() { m_pages.clear(); }
  size_t PageCount() const { return m_pages.size(); }

private:
  static constexpr u32 PAGE_BITS = 12;
  static constexpr u32 PAGE_MASK = (1u << PAGE_BITS) - 1;
  using Page = std::array<u8, (1u << PAGE_BITS) / 4>;
  using Pages = std::unordered_map<u32, Page>;

  // Zeroes the counts of [first, last) in the page; true if that is the whole page
  static bool ForgetInPage(Pages::iterator it, u64 first, u64 last)
  {
    const u64 page_start = u64{it->first} << PAGE_BITS;
    const u64 lo = std::max(first, page_start);
    const u64 hi = std::min(last, page_start + (1u << PAGE_BITS));
    if (lo >= hi)
      return false;
    std::fill(it->second.begin() + (lo - page_start) / 4, it->second.begin() + (hi - page_start) / 4,
              u8{0});
    return lo == page_start && hi == page_start + (1u << PAGE_BITS);
  }

  Pages m_pages;
};
