// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

// PowerPC instruction encodings for the tests that build guest code

#pragma once

#include "Common/CommonTypes.h"

// Each test file gets its own copy: a name such as sync() must not meet the C library's
namespace
{
constexpr u32 D(u32 op, u32 rd, u32 ra, s32 d)
{
  return (op << 26) | (rd << 21) | (ra << 16) | (u32(d) & 0xffff);
}
constexpr u32 X(u32 xo, u32 rd, u32 ra, u32 rb, bool rc = false)
{
  return (31u << 26) | (rd << 21) | (ra << 16) | (rb << 11) | (xo << 1) | u32(rc);
}
constexpr u32 SPRField(u32 spr)
{
  return ((spr & 0x1f) << 16) | (((spr >> 5) & 0x1f) << 11);
}
constexpr u32 addi(u32 rd, u32 ra, s32 simm) { return D(14, rd, ra, simm); }
constexpr u32 addis(u32 rd, u32 ra, s32 simm) { return D(15, rd, ra, simm); }
constexpr u32 li(u32 rd, s32 simm) { return addi(rd, 0, simm); }
constexpr u32 add(u32 rd, u32 ra, u32 rb) { return X(266, rd, ra, rb); }
constexpr u32 divw(u32 rd, u32 ra, u32 rb) { return X(491, rd, ra, rb); }
constexpr u32 ori(u32 ra, u32 rs, u32 uimm) { return D(24, rs, ra, s32(uimm)); }
constexpr u32 mfcr(u32 rd) { return X(19, rd, 0, 0); }
constexpr u32 cmpwi(u32 crf, u32 ra, s32 simm) { return D(11, crf << 2, ra, simm); }
constexpr u32 cmplwi(u32 crf, u32 ra, u32 uimm) { return D(10, crf << 2, ra, s32(uimm)); }
constexpr u32 lwz(u32 rd, s32 d, u32 ra) { return D(32, rd, ra, d); }
constexpr u32 lwzx(u32 rd, u32 ra, u32 rb) { return X(23, rd, ra, rb); }
constexpr u32 lwzu(u32 rd, s32 d, u32 ra) { return D(33, rd, ra, d); }
constexpr u32 lbz(u32 rd, s32 d, u32 ra) { return D(34, rd, ra, d); }
constexpr u32 stw(u32 rs, s32 d, u32 ra) { return D(36, rs, ra, d); }
constexpr u32 stwu(u32 rs, s32 d, u32 ra) { return D(37, rs, ra, d); }
constexpr u32 lfd(u32 fd, s32 d, u32 ra) { return D(50, fd, ra, d); }
constexpr u32 stfd(u32 fs, s32 d, u32 ra) { return D(54, fs, ra, d); }
constexpr u32 lwbrx(u32 rd, u32 ra, u32 rb) { return X(534, rd, ra, rb); }
constexpr u32 stwbrx(u32 rs, u32 ra, u32 rb) { return X(662, rs, ra, rb); }
constexpr u32 lwarx(u32 rd, u32 ra, u32 rb) { return X(20, rd, ra, rb); }
constexpr u32 stwcx(u32 rs, u32 ra, u32 rb) { return X(150, rs, ra, rb, true); }
constexpr u32 dcbz(u32 ra, u32 rb) { return X(1014, 0, ra, rb); }
constexpr u32 icbi(u32 ra, u32 rb) { return X(982, 0, ra, rb); }
constexpr u32 mfspr(u32 rd, u32 spr) { return X(339, rd, 0, 0) | SPRField(spr); }
constexpr u32 mtspr(u32 spr, u32 rs) { return X(467, rs, 0, 0) | SPRField(spr); }
constexpr u32 mftb(u32 rd, u32 tbr) { return X(371, rd, 0, 0) | SPRField(tbr); }
constexpr u32 mfmsr(u32 rd) { return X(83, rd, 0, 0); }
constexpr u32 rlwinm(u32 ra, u32 rs, u32 sh, u32 mb, u32 me)
{
  return (21u << 26) | (rs << 21) | (ra << 16) | (sh << 11) | (mb << 6) | (me << 1);
}
constexpr u32 bdnz(s32 offset) { return (16u << 26) | (16u << 21) | (u32(offset) & 0xfffc); }
constexpr u32 b(s32 offset) { return (18u << 26) | (u32(offset) & 0x3fffffc); }
constexpr u32 bl(s32 offset) { return (18u << 26) | (u32(offset) & 0x3fffffc) | 1; }
constexpr u32 fadd(u32 fd, u32 fa, u32 fb) { return (63u << 26) | (fd << 21) | (fa << 16) | (fb << 11) | (21 << 1); }
constexpr u32 fadds(u32 fd, u32 fa, u32 fb) { return (59u << 26) | (fd << 21) | (fa << 16) | (fb << 11) | (21 << 1); }
constexpr u32 fmuls(u32 fd, u32 fa, u32 fc) { return (59u << 26) | (fd << 21) | (fa << 16) | (fc << 6) | (25 << 1); }
constexpr u32 fmadds(u32 fd, u32 fa, u32 fc, u32 fb)
{
  return (59u << 26) | (fd << 21) | (fa << 16) | (fb << 11) | (fc << 6) | (29 << 1);
}
constexpr u32 fdivs(u32 fd, u32 fa, u32 fb) { return (59u << 26) | (fd << 21) | (fa << 16) | (fb << 11) | (18 << 1); }
constexpr u32 fsqrt(u32 fd, u32 fb) { return (63u << 26) | (fd << 21) | (fb << 11) | (22 << 1); }
constexpr u32 fsqrts(u32 fd, u32 fb) { return (59u << 26) | (fd << 21) | (fb << 11) | (22 << 1); }
constexpr u32 fcmpu(u32 crfd, u32 fa, u32 fb)
{
  return (63u << 26) | (crfd << 23) | (fa << 16) | (fb << 11);
}
constexpr u32 mffs(u32 fd) { return (63u << 26) | (fd << 21) | (583 << 1); }
constexpr u32 bc(u32 bo, u32 bi, s32 offset)
{
  return (16u << 26) | (bo << 21) | (bi << 16) | (u32(offset) & 0xfffc);
}
constexpr u32 bge(s32 offset) { return bc(4, 0, offset); }
constexpr u32 beq(s32 offset) { return bc(12, 2, offset); }
constexpr u32 sync() { return X(598, 0, 0, 0); }
constexpr u32 cmpw(u32 crf, u32 ra, u32 rb) { return X(0, crf << 2, ra, rb); }
constexpr u32 cmplw(u32 crf, u32 ra, u32 rb) { return X(32, crf << 2, ra, rb); }
constexpr u32 isync() { return (19u << 26) | (150 << 1); }
constexpr u32 bne(s32 offset) { return (16u << 26) | (4u << 21) | (2u << 16) | (u32(offset) & 0xfffc); }
constexpr u32 mtfsfi(u32 crfd, u32 imm) { return (63u << 26) | (crfd << 23) | (imm << 12) | (134 << 1); }
constexpr u32 frsp(u32 fd, u32 fb) { return (63u << 26) | (fd << 21) | (fb << 11) | (12 << 1); }
constexpr u32 fctiwz(u32 fd, u32 fb) { return (63u << 26) | (fd << 21) | (fb << 11) | (15 << 1); }
constexpr u32 BLR = 0x4e800020;
constexpr u32 BCTR = 0x4e800420;
constexpr u32 BCTRL = 0x4e800421;
constexpr u32 SC = 0x44000002;
}  // namespace
