// Copyright 2010 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "Common/CommonTypes.h"

alignas(16) extern const u8 pbswapShuffle1x4[16];
alignas(16) extern const u8 pbswapShuffle2x4[16];

struct CommonAsmRoutinesBase
{
  const u8* enter_code;

  const u8* dispatcher_mispredicted_blr;
  const u8* dispatcher;
  const u8* dispatcher_no_timing_check;
  const u8* dispatcher_no_check;
  const u8* dispatcher_exit;

  const u8* do_timing;
  // Where an indirect exit goes when its slot does not hold the target (JitBaseBlockCache::IndirectSlot)
  const u8* indirect_miss;

  const u8* frsqrte;
  const u8* fres;
  const u8* mfcr;
  const u8* cdts;
  const u8* cstd;
  const u8* fprf_single;
  const u8* fprf_double;
  const u8* fmadds_eft;
  const u8* ps_madd_eft;
};
