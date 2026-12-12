// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

// Group G2 of the differential test: branches, the CR logical instructions, mcrf, mcrxr, mfcr and
// mtcrf. A stream is a tree of items that are laid out in order: forward skips over whole items,
// calls that return with blr, and loops that count down in CTR or in a register. Every branch
// target is inside the stream or its sc, and every loop is bounded, so each stream ends at its sc
// and a Budget outcome means a bug.
//
// r30 and r31 count the loops, r29 holds an address for bcctr or the CTR of a loop, and the
// random instructions write r0 to r27 only. CTR is not touched inside a CTR loop, nor LR inside a
// call, and every bclr or bcctr gets its LR or CTR from the stream itself.

#include "DiffGroups.h"

#include <array>
#include <iterator>
#include <string>

namespace
{
constexpr u32 SPR_LR = 8;
constexpr u32 SPR_CTR = 9;
constexpr u32 SCRATCH = 29;  // an address for bcctr, the count of a CTR loop
constexpr u32 DATA_REGS = 28;
constexpr u32 NO_DECREMENT = 4;  // the BO bit that stops a branch from decrementing CTR

// Every BO, including the ones with reserved bits set. The y bit is a hint.
constexpr std::array<u32, 32> BO_ALL = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10,
                                        11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                                        22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
// The BOs that do not decrement CTR
constexpr std::array<u32, 16> BO_NO_CTR = {4,  5,  6,  7,  12, 13, 14, 15,
                                           20, 21, 22, 23, 28, 29, 30, 31};
// Decrement CTR and branch while it is not 0 (with the condition, for the first four)
constexpr std::array<u32, 6> BO_LOOP = {0, 1, 8, 9, 16, 17};

u32 Spr(u32 spr) { return (spr & 0x1f) << 5 | spr >> 5; }
u32 Addi(u32 rd, u32 ra, u32 imm) { return 14u << 26 | rd << 21 | ra << 16 | (imm & 0xffff); }
u32 Lis(u32 rd, u32 imm) { return 15u << 26 | rd << 21 | (imm & 0xffff); }
u32 Ori(u32 ra, u32 rs, u32 imm) { return 24u << 26 | rs << 21 | ra << 16 | (imm & 0xffff); }
u32 AddicRc(u32 rd, u32 ra, u32 imm) { return 13u << 26 | rd << 21 | ra << 16 | (imm & 0xffff); }
u32 AndiRc(u32 ra, u32 rs, u32 imm) { return 28u << 26 | rs << 21 | ra << 16 | (imm & 0xffff); }
u32 AddRc(u32 rd, u32 ra, u32 rb) { return 31u << 26 | rd << 21 | ra << 16 | rb << 11 | 266u << 1 | 1; }
u32 Cmpwi(u32 crf, u32 ra, u32 imm) { return 11u << 26 | crf << 23 | ra << 16 | (imm & 0xffff); }
u32 Cmplwi(u32 crf, u32 ra, u32 imm) { return 10u << 26 | crf << 23 | ra << 16 | (imm & 0xffff); }
u32 Cmpw(u32 crf, u32 ra, u32 rb) { return 31u << 26 | crf << 23 | ra << 16 | rb << 11; }
u32 Cmplw(u32 crf, u32 ra, u32 rb) { return 31u << 26 | crf << 23 | ra << 16 | rb << 11 | 32u << 1; }
u32 Mtspr(u32 spr, u32 rs) { return 31u << 26 | rs << 21 | Spr(spr) << 11 | 467u << 1; }
u32 Mfspr(u32 rd, u32 spr) { return 31u << 26 | rd << 21 | Spr(spr) << 11 | 339u << 1; }
u32 Mtcrf(u32 crm, u32 rs) { return 31u << 26 | rs << 21 | crm << 12 | 144u << 1; }
u32 Rlwinm(u32 ra, u32 rs, u32 sh, u32 mb, u32 me)
{
  return 21u << 26 | rs << 21 | ra << 16 | sh << 11 | mb << 6 | me << 1;
}
u32 Add(u32 rd, u32 ra, u32 rb) { return 31u << 26 | rd << 21 | ra << 16 | rb << 11 | 266u << 1; }
u32 Mfcr(u32 rd) { return 31u << 26 | rd << 21 | 19u << 1; }
u32 Mcrxr(u32 crfd) { return 31u << 26 | crfd << 23 | 512u << 1; }
u32 Mcrf(u32 crfd, u32 crfs) { return 19u << 26 | crfd << 23 | crfs << 18; }
u32 CrOp(u32 xo, u32 d, u32 a, u32 b) { return 19u << 26 | d << 21 | a << 16 | b << 11 | xo << 1; }
// A branch with its offset in bytes from the instruction itself
u32 B(s32 offset, u32 lk = 0) { return 18u << 26 | (u32(offset) & 0x3fffffc) | lk; }
u32 Bc(u32 bo, u32 bi, s32 offset, u32 lk = 0)
{
  return 16u << 26 | bo << 21 | bi << 16 | (u32(offset) & 0xfffc) | lk;
}
u32 Bclr(u32 bo, u32 bi, u32 lk = 0) { return 19u << 26 | bo << 21 | bi << 16 | 16u << 1 | lk; }
u32 Bcctr(u32 bo, u32 bi, u32 lk = 0) { return 19u << 26 | bo << 21 | bi << 16 | 528u << 1 | lk; }

// The xo of the eight CR logical instructions
constexpr std::array<u32, 8> CR_OPS = {257, 129, 289, 225, 33, 449, 417, 193};

struct Context
{
  bool ctr_locked = false;  // inside a CTR loop: CTR is not touched
  bool lr_locked = false;   // inside a call: LR is not touched
  u32 reg_loops = 0;        // register loops around: the counters r31, r30 are taken
  u32 depth = 0;
};

class BranchStream
{
public:
  BranchStream(std::mt19937_64& rng) : m_rng(rng) {}

  std::vector<u32> words;

  void Item(const Context& ctx)
  {
    const u32 pick = m_rng() % 100;
    if (ctx.depth >= 3 || pick < 55)
      return Plain(ctx);
    if (pick < 65)
      return SkipConditional(ctx);
    if (pick < 70)
      return SkipUnconditional(ctx);
    if (pick < 76)
      return ctx.ctr_locked ? Plain(ctx) : SkipIndirect(ctx);
    if (pick < 84)
      return ctx.lr_locked ? Plain(ctx) : Call(ctx);
    if (pick < 91)
      return ctx.ctr_locked ? Plain(ctx) : CtrLoop(ctx);
    if (pick < 95)
      return ctx.reg_loops < 2 ? RegLoop(ctx) : Plain(ctx);
    if (pick < 98)
      return IndirectCalls(ctx);
    // bcl 20,31,$+4: the way to read the pc
    return ctx.lr_locked ? Plain(ctx) : words.push_back(Bc(20, 31, 4, 1));
  }

private:
  u32 Data() { return m_rng() % DATA_REGS; }
  u32 Source() { return m_rng() % 32; }
  u32 Bit() { return m_rng() % 32; }
  u32 Imm() { return m_rng() & 3 ? u32(m_rng()) & 0xffff : (0x7fff + m_rng() % 3) & 0xffff; }

  void Items(const Context& ctx, u32 count)
  {
    Context inner = ctx;
    inner.depth++;
    for (u32 i = 0; i < count; i++)
      Item(inner);
  }

  template <size_t N>
  u32 Pick(const std::array<u32, N>& values)
  {
    return values[m_rng() % N];
  }

  // A BO for a branch that is not a loop closer: any, unless CTR must not change
  u32 PickBo(const Context& ctx) { return ctx.ctr_locked ? Pick(BO_NO_CTR) : Pick(BO_ALL); }
  u32 PickLk(const Context& ctx) { return !ctx.lr_locked && m_rng() % 5 == 0; }

  void Plain(const Context& ctx)
  {
    const u32 pick = m_rng() % 100;
    if (pick < 40)
    {
      const u32 a = Bit();
      // crset, crclr and crmove forms need both sources to be the same bit
      const u32 b = m_rng() % 8 == 0 ? a : Bit();
      words.push_back(CrOp(Pick(CR_OPS), Bit(), a, b));
    }
    else if (pick < 48)
      words.push_back(Mcrf(m_rng() % 8, m_rng() % 8));
    else if (pick < 53)
      words.push_back(Mcrxr(m_rng() % 8));
    else if (pick < 59)
      words.push_back(Mfcr(Data()));
    else if (pick < 67)
    {
      static constexpr std::array<u32, 5> CRM = {0, 0xff, 0x80, 0x01, 0x3c};
      words.push_back(Mtcrf(m_rng() % 3 == 0 ? Pick(CRM) : m_rng() & 0xff, Source()));
    }
    else if (pick < 83)
    {
      const u32 crf = m_rng() % 8;
      switch (m_rng() % 4)
      {
      case 0: words.push_back(Cmpwi(crf, Source(), Imm())); break;
      case 1: words.push_back(Cmplwi(crf, Source(), Imm())); break;
      case 2: words.push_back(Cmpw(crf, Source(), Source())); break;
      default: words.push_back(Cmplw(crf, Source(), Source())); break;
      }
    }
    else if (pick < 91)
    {
      switch (m_rng() % 3)
      {
      case 0: words.push_back(Addi(Data(), m_rng() % 4 ? Source() : 0, Imm())); break;
      case 1: words.push_back(Ori(Data(), Source(), Imm())); break;
      default: words.push_back(Lis(Data(), Imm())); break;
      }
    }
    else if (pick < 96)
    {
      switch (m_rng() % 3)
      {
      case 0: words.push_back(AddRc(Data(), Source(), Source())); break;
      case 1: words.push_back(AddicRc(Data(), Source(), Imm())); break;
      default: words.push_back(AndiRc(Data(), Source(), Imm())); break;
      }
    }
    else if (pick < 98)
      words.push_back(Mfspr(Data(), m_rng() & 1 ? SPR_LR : SPR_CTR));
    else if (m_rng() & 1)
    {
      // Writing LR or CTR is fine where nothing waits on it
      if (!ctx.lr_locked && m_rng() & 1)
        words.push_back(Mtspr(SPR_LR, Source()));
      else if (!ctx.ctr_locked)
        words.push_back(Mtspr(SPR_CTR, Source()));
      else
        words.push_back(Mfcr(Data()));
    }
    else
      words.push_back(Mfcr(Data()));
  }

  // A branch over the items that follow it
  void SkipConditional(const Context& ctx)
  {
    const size_t at = words.size();
    words.push_back(0);
    const u32 bo = PickBo(ctx), bi = Bit(), lk = PickLk(ctx);
    Items(ctx, 1 + m_rng() % 3);
    words[at] = Bc(bo, bi, s32(words.size() - at) * 4, lk);
  }

  void SkipUnconditional(const Context& ctx)
  {
    const size_t at = words.size();
    words.push_back(0);
    const u32 lk = PickLk(ctx);
    Items(ctx, 1 + m_rng() % 3);
    words[at] = B(s32(words.size() - at) * 4, lk);
  }

  // The same through CTR: lis, ori, mtctr, then bcctr (any BO). The low bits of
  // the address are not part of the target.
  void SkipIndirect(const Context& ctx)
  {
    const size_t at = words.size();
    words.insert(words.end(), 4, 0);
    const u32 bo = Pick(BO_ALL), bi = Bit(), lk = PickLk(ctx);
    Items(ctx, 1 + m_rng() % 3);
    const u32 target = CODE_ADDRESS + u32(words.size()) * 4 + m_rng() % 4;
    words[at] = Lis(SCRATCH, target >> 16);
    words[at + 1] = Ori(SCRATCH, SCRATCH, target & 0xffff);
    words[at + 2] = Mtspr(SPR_CTR, SCRATCH);
    words[at + 3] = Bcctr(bo, bi, lk);
  }

  // bl (or a conditional branch with LK) over `b end` into a body that returns with bclr, which
  // may or may not be taken
  void Call(const Context& ctx)
  {
    const size_t at = words.size();
    if (m_rng() % 10 < 7)
      words.push_back(B(8, 1));
    else
      words.push_back(Bc(PickBo(ctx), Bit(), 8, 1));
    words.push_back(0);
    Context body = ctx;
    body.lr_locked = true;
    Items(body, m_rng() % 4);
    words.push_back(Bclr(PickBo(ctx), Bit(), m_rng() % 4 == 0));
    words[at + 1] = B(s32(words.size() - (at + 1)) * 4);
  }

  void CtrLoop(const Context& ctx)
  {
    words.push_back(Addi(SCRATCH, 0, 1 + m_rng() % 4));
    words.push_back(Mtspr(SPR_CTR, SCRATCH));
    const size_t start = words.size();
    Context body = ctx;
    body.ctr_locked = true;
    // An empty body is a branch to itself
    Items(body, m_rng() % 4);
    words.push_back(Bc(Pick(BO_LOOP), Bit(), s32(start - words.size()) * 4));
  }

  void RegLoop(const Context& ctx)
  {
    RegLoop(ctx, [this](const Context& body) { Items(body, m_rng() % 4); });
  }

  template <typename EmitBody>
  void RegLoop(const Context& ctx, EmitBody emit_body)
  {
    const u32 counter = 31 - ctx.reg_loops;
    words.push_back(Addi(counter, 0, 1 + m_rng() % 4));
    const size_t start = words.size();
    Context body = ctx;
    body.reg_loops++;
    emit_body(body);
    const u32 hint = m_rng() & 1;
    if (m_rng() & 1)
    {
      words.push_back(AddicRc(counter, counter, u32(-1)));
      words.push_back(Bc(4 | hint, 2, s32(start - words.size()) * 4));  // bne cr0
    }
    else
    {
      const u32 crf = m_rng() % 8;
      words.push_back(Addi(counter, counter, u32(-1)));
      words.push_back(Cmpwi(crf, counter, 0));
      // bgt or bne: the count is not below 0 here
      words.push_back(m_rng() & 1 ? Bc(12 | hint, crf * 4 + 1, s32(start - words.size()) * 4) :
                                    Bc(4 | hint, crf * 4 + 2, s32(start - words.size()) * 4));
    }
  }

  // A function that ends in bclr, which may be conditional, then the unconditional one
  void Function(const Context& ctx)
  {
    Context body = ctx;
    body.lr_locked = true;
    body.reg_loops++;
    Items(body, m_rng() % 3);
    words.push_back(Bclr(PickBo(ctx), Bit()));
    words.push_back(Bclr(20, 0));
  }

  // A loop that calls a function through bcctrl on each trip: always the same one, or two in turn
  // (by the low bit of the counter), so that a core that remembers the last target of a call sees
  // it hit and miss. The functions are padded to the same power-of-two size, to be one add apart.
  void IndirectCalls(const Context& ctx)
  {
    if (ctx.reg_loops >= 2 || ctx.lr_locked || ctx.ctr_locked)
      return Plain(ctx);
    const size_t skip = words.size();
    words.push_back(0);
    const size_t first = words.size();
    Function(ctx);
    u32 shift = 2;
    while ((1u << shift) < (words.size() - first) * 4)
      shift++;
    const bool two = m_rng() & 1;
    if (two)
    {
      words.resize(first + (1u << shift) / 4, 0x60000000);  // nop
      Function(ctx);
    }
    words[skip] = B(s32(words.size() - skip) * 4);

    const u32 target = CODE_ADDRESS + u32(first) * 4 + m_rng() % 4;
    const u32 bo = m_rng() % 4 == 0 ? Pick(BO_NO_CTR) : 20;
    const u32 bi = Bit();
    const u32 counter = 31 - ctx.reg_loops;
    RegLoop(ctx, [&](const Context&) {
      words.push_back(Lis(SCRATCH, target >> 16));
      words.push_back(Ori(SCRATCH, SCRATCH, target & 0xffff));
      if (two)
      {
        words.push_back(Rlwinm(28, counter, shift, 31 - shift, 31 - shift));
        words.push_back(Add(SCRATCH, SCRATCH, 28));
      }
      words.push_back(Mtspr(SPR_CTR, SCRATCH));
      words.push_back(Bcctr(bo, bi, 1));
    });
  }

  std::mt19937_64& m_rng;
};

std::vector<u32> GenerateBranch(std::mt19937_64& rng, u32 length, const GenOptions&)
{
  BranchStream stream(rng);
  while (stream.words.size() < length)
    stream.Item({});
  return std::move(stream.words);
}

// What a targeted case starts with: CR from r3, CTR from r4, LR from r7, then the branch under
// test, which skips two addi on r5 and r6 when it is taken
constexpr u32 R_CR = 3, R_CTR = 4, R_LR = 7;

Case Targeted(std::string name, std::vector<u32> stream, u32 cr, u32 ctr, u32 lr = 0)
{
  Case c;
  c.name = std::move(name);
  c.stream = std::move(stream);
  c.gprs = {{R_CR, cr}, {R_CTR, ctr}, {R_LR, lr}};
  return c;
}

std::string Describe(const char* what, u32 bo, u32 bi, u32 lk, bool cond, u32 ctr)
{
  return std::string(what) + (lk ? "l" : "") + " bo " + std::to_string(bo) + " bi " +
         std::to_string(bi) + (cond ? " set" : " clear") + " ctr " + std::to_string(ctr);
}

// A CR with only bit bi set, or with every bit but that one set, so that a branch on the wrong bit
// differs from the branch on the right one
u32 CrFor(u32 bi, bool cond) { return cond ? 1u << (31 - bi) : ~(1u << (31 - bi)); }

std::vector<Case> BranchEdgeCases()
{
  constexpr std::array<u32, 4> CTRS = {0, 1, 2, 0xffffffff};
  constexpr std::array<u32, 8> SOME_BITS = {0, 1, 2, 3, 4, 17, 30, 31};
  constexpr s32 SKIP = 3 * 4;  // from the branch over the two addi to the end
  const u32 addi_r5 = Addi(5, 5, 1), addi_r6 = Addi(6, 6, 1);
  std::vector<Case> cases;

  for (const u32 lk : {0u, 1u})
  {
    for (const u32 bo : BO_ALL)
    {
      for (u32 bi = 0; bi < 32; bi++)
      {
        for (const bool cond : {false, true})
        {
          for (const u32 ctr : CTRS)
          {
            cases.push_back(Targeted(Describe("bc", bo, bi, lk, cond, ctr),
                                     {Mtcrf(0xff, R_CR), Mtspr(SPR_CTR, R_CTR),
                                      Bc(bo, bi, SKIP, lk), addi_r5, addi_r6},
                                     CrFor(bi, cond), ctr));
          }
        }
      }
    }
    // bclr to the end of the stream, with the low bits of LR set or clear
    for (const u32 bo : BO_ALL)
    {
      for (const u32 bi : SOME_BITS)
      {
        for (const bool cond : {false, true})
        {
          for (const u32 ctr : CTRS)
          {
            const u32 lr = CODE_ADDRESS + 6 * 4 + (ctr & 3);
            cases.push_back(Targeted(Describe("bclr", bo, bi, lk, cond, ctr),
                                     {Mtcrf(0xff, R_CR), Mtspr(SPR_CTR, R_CTR),
                                      Mtspr(SPR_LR, R_LR), Bclr(bo, bi, lk), addi_r5, addi_r6},
                                     CrFor(bi, cond), ctr, lr));
          }
        }
      }
    }
    // bcctr: CTR is the target, and BO never decrements it
    for (const u32 bo : BO_ALL)
    {
      for (u32 bi = 0; bi < 32; bi++)
      {
        for (const bool cond : {false, true})
        {
          for (const u32 low : {0u, 3u})
          {
            cases.push_back(Targeted(Describe("bcctr", bo, bi, lk, cond, low),
                                     {Mtcrf(0xff, R_CR), Mtspr(SPR_CTR, R_CTR),
                                      Bcctr(bo, bi, lk), addi_r5, addi_r6},
                                     CrFor(bi, cond), CODE_ADDRESS + 5 * 4 + low));
          }
        }
      }
    }
  }

  // A CR field that only the branch has read when mfcr follows: for a BO that decrements CTR and
  // tests a CR bit, the CTR test can skip the first read, and a core that loads the field there
  // has nothing in its register when the branch falls through. The CR is the random initial one.
  for (const u32 bo : {0u, 1u, 2u, 3u, 8u, 9u, 10u, 11u})
  {
    for (u32 bi = 0; bi < 32; bi++)
    {
      for (const u32 ctr : {0u, 1u, 2u})
      {
        cases.push_back(Targeted(Describe("bc then mfcr", bo, bi, 0, false, ctr),
                                 {Mtspr(SPR_CTR, R_CTR), Bc(bo, bi, 8), Mfcr(5)}, 0, ctr));
        cases.push_back(Targeted(Describe("bclr then mfcr", bo, bi, 0, false, ctr),
                                 {Mtspr(SPR_CTR, R_CTR), Mtspr(SPR_LR, R_LR), Bclr(bo, bi), Mfcr(5)},
                                 0, ctr, CODE_ADDRESS + 4 * 4));
      }
    }
  }

  // b and bl over 0 to 3 instructions, then bl to the next instruction
  for (const u32 lk : {0u, 1u})
  {
    for (u32 skip = 0; skip < 4; skip++)
    {
      std::vector<u32> stream = {B(s32(skip + 1) * 4, lk)};
      for (u32 i = 0; i < skip; i++)
        stream.push_back(Addi(5 + i, 5 + i, 1));
      stream.push_back(addi_r6);
      cases.push_back(Targeted(std::string("b") + (lk ? "l" : "") + " over " + std::to_string(skip),
                               std::move(stream), 0, 0));
    }
  }

  // One bcctrl site is not enough to tell a core that remembers its target from one that does not:
  // calls to the same function again and again, then to the other, and back. The first function
  // adds 1 to r5, the second returns one word further than its call.
  for (const std::vector<u32> targets : {std::vector<u32>{0, 0, 0}, {0, 0, 1, 1, 0},
                                         {1, 0, 1, 0, 1, 0}, {1, 1, 1, 0, 0, 0, 1, 0}})
  {
    std::vector<u32> stream = {B(8 * 4), addi_r5, Bclr(20, 0), Mfspr(7, SPR_LR), Addi(7, 7, 4),
                               Mtspr(SPR_LR, 7), Mfspr(7, SPR_LR), Bclr(20, 0)};
    for (const u32 which : targets)
    {
      const u32 target = CODE_ADDRESS + (which ? 3 : 1) * 4;
      stream.push_back(Lis(SCRATCH, target >> 16));
      stream.push_back(Ori(SCRATCH, SCRATCH, target & 0xffff));
      stream.push_back(Mtspr(SPR_CTR, SCRATCH));
      stream.push_back(Bcctr(20, 0, 1));
      stream.push_back(addi_r6);
    }
    std::string name = "bcctrl sequence";
    for (const u32 which : targets)
      name += " " + std::to_string(which);
    cases.push_back(Targeted(name, std::move(stream), 0, 0));
  }

  // Loops that close on every BO that decrements, with the condition false at the first test or
  // not, and counts that end at once or after a few trips
  for (const u32 bo : BO_LOOP)
  {
    for (const bool cond : {false, true})
    {
      for (const u32 ctr : {1u, 2u, 3u, 5u})
      {
        const u32 bi = 6;
        cases.push_back(Targeted(Describe("loop", bo, bi, 0, cond, ctr),
                                 {Mtcrf(0xff, R_CR), Mtspr(SPR_CTR, R_CTR), addi_r5,
                                  Bc(bo, bi, -4)},
                                 CrFor(bi, cond), ctr));
      }
    }
  }
  return cases;
}

// A second source of CR cases: logical operations on every pair of bits, mcrf, mcrxr, mfcr, mtcrf
std::vector<Case> CrEdgeCases()
{
  constexpr u32 BACKGROUND = 0x6c5a3e91;
  std::vector<Case> cases;
  // Each (op, A, B) once, with a CR where A and B have one of their four value pairs, and the other
  // bits are junk. D is A, B or one of two other bits.
  for (u32 op = 0; op < CR_OPS.size(); op++)
  {
    for (u32 a = 0; a < 32; a++)
    {
      for (u32 b = 0; b < 32; b++)
      {
        const u32 combo = (a + b + op) % 4;
        u32 cr = BACKGROUND;
        const auto put = [&](u32 bit, u32 value) {
          cr = (cr & ~(1u << (31 - bit))) | value << (31 - bit);
        };
        put(a, combo & 1);
        if (a != b)
          put(b, combo >> 1);
        const u32 d = combo == 0 ? a : combo == 1 ? b : (a * 5 + b * 3 + op * 7 + combo) % 32;
        cases.push_back(Targeted("crop " + std::to_string(CR_OPS[op]) + " d " + std::to_string(d) +
                                     " a " + std::to_string(a) + " b " + std::to_string(b),
                                 {Mtcrf(0xff, R_CR), CrOp(CR_OPS[op], d, a, b)}, cr, 0));
      }
    }
  }
  for (u32 crm = 0; crm < 256; crm++)
  {
    for (const u32 value : {0u, 0xffffffffu, BACKGROUND})
    {
      Case c = Targeted("mtcrf " + std::to_string(crm), {Mtcrf(crm, 8), Mfcr(9)}, BACKGROUND, 0);
      c.gprs.emplace_back(8, value);
      cases.push_back(std::move(c));
    }
  }
  for (u32 d = 0; d < 8; d++)
  {
    for (u32 s = 0; s < 8; s++)
    {
      for (const u32 cr : {BACKGROUND, 0xffffffffu, ~BACKGROUND})
        cases.push_back(Targeted("mcrf " + std::to_string(d) + "," + std::to_string(s),
                                 {Mtcrf(0xff, R_CR), Mcrf(d, s), Mfcr(9)}, cr, 0));
    }
    for (u32 ca = 0; ca < 2; ca++)
    {
      for (u32 so_ov = 0; so_ov < 4; so_ov++)
      {
        Case c = Targeted("mcrxr " + std::to_string(d), {Mtcrf(0xff, R_CR), Mcrxr(d), Mfcr(9)},
                          BACKGROUND, 0);
        c.preset_xer = true;
        c.xer_ca = ca;
        c.xer_so_ov = so_ov;
        cases.push_back(std::move(c));
      }
    }
  }
  // mcrxr clears XER[SO], and a compare or record form after it copies SO into its own CR field.
  // With SO set before mcrxr, a core that runs the second instruction first sees SO set.
  const std::pair<const char*, u32> so_readers[] = {
      {"cmpwi", Cmpwi(4, 6, 0x8001)}, {"cmplwi", Cmplwi(4, 6, 1)}, {"cmpw", Cmpw(4, 6, 8)},
      {"cmplw", Cmplw(4, 6, 8)},      {"add.", AddRc(10, 6, 8)},   {"andi.", AndiRc(10, 6, 0xff)}};
  for (const auto& [name, reader] : so_readers)
  {
    for (u32 so_ov = 0; so_ov < 4; so_ov++)
    {
      Case c = Targeted(std::string("mcrxr then ") + name,
                        {Mtcrf(0xff, R_CR), Mcrxr(5), reader, Mfcr(9)}, BACKGROUND, 0);
      c.gprs.emplace_back(6, 0x1234);
      c.gprs.emplace_back(8, 0x1234);
      c.preset_xer = true;
      c.xer_so_ov = so_ov;
      cases.push_back(std::move(c));
    }
  }
  return cases;
}

std::vector<Case> AllEdgeCases()
{
  std::vector<Case> cases = BranchEdgeCases();
  std::vector<Case> cr = CrEdgeCases();
  cases.insert(cases.end(), std::make_move_iterator(cr.begin()), std::make_move_iterator(cr.end()));
  return cases;
}
}  // namespace

const Group BRANCH_GROUP = {"branch", GenerateBranch, AllEdgeCases, true};
