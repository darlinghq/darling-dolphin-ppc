// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "Common/CommonTypes.h"

namespace PowerPC
{
// Which of the guest's 4 KiB pages are known to be read-only, for the whole process: a block
// translated only from such pages needs no check that its code changed, because changing them takes
// an mprotect, which invalidates (plan section 3). A page nothing was reported for is unknown, and
// blocks from it are verified.
//
// `prot` is what the guest's mmap or mprotect gave the pages (PROT_READ, PROT_WRITE, PROT_EXEC).
// A page with PROT_WRITE is writable, one without it is read-only, and PROT_NONE (what munmap
// reports) is unknown again. Every page that shares a byte with [address, address + length) changes,
// and the part of the range past 4 GiB is ignored. Safe to call from any thread.
void ProtectCode(u32 address, u32 length, int prot);

// True if the page of `address` is known to be read-only
bool IsCodeReadOnly(u32 address);

// What a core has translated so far, and how often it has cleared its cache (the counts are not
// reset by clearing): how many blocks, how many of them verify their code at entry
struct TranslationCounts
{
  u64 blocks = 0;
  u64 verified_blocks = 0;
  u64 cache_clears = 0;
  // Indirect branch exits that stopped using their target cache (JitBaseBlockCache)
  u64 megamorphic_exits = 0;
};
}  // namespace PowerPC
