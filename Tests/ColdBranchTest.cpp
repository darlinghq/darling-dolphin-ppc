// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

// A block that ends in an unconditional branch which the analyzer did not follow, such as the
// `bcl 20,31,next` that position independent code uses to learn its own address, must leave the
// JIT's register caches empty: the caches are not reset for the next block, which is compiled from
// whatever the previous block left in them. A CR field left "loaded" is then read by the next
// block from a host register that nothing wrote.
//
// The analyzer follows at most two branches per block, so `bl HELPER` (whose blr it follows as the
// return) uses them up and the branch under test ends the block, whatever the interpreted hits are.
// Every row runs the same function on the interpreter and on the JIT, which interprets each start
// `hits` times and then translates it, and requires the whole state to be equal after every call,
// for each branch kind and for the state that the code after the branch reads.

#include <cstdio>
#include <string>
#include <vector>

#include "Common/CommonTypes.h"
#include "Core/PowerPC/CPUContext.h"
#include "Core/PowerPC/CoreType.h"
#include "Core/PowerPC/Host.h"

#include "PPCEncoding.h"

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

constexpr u32 MEMORY_SIZE = 0x10000;
constexpr u32 CODE = 0x1000;      // the sc that ends a call; the function returns here
constexpr u32 FUNCTION = 0x1100;  // the code under test
constexpr u32 HELPER = 0x1400;    // `blr`, called from the function

constexpr u32 SPR_XER = 1;
constexpr u32 SPR_LR = 8;

constexpr u32 bcl(u32 bo, u32 bi, s32 offset)
{
  return bc(bo, bi, offset) | 1;
}
constexpr u32 addic(u32 rd, u32 ra, s32 simm) { return D(12, rd, ra, simm); }
constexpr u32 addze(u32 rd, u32 ra) { return X(202, rd, ra, 0); }
constexpr u32 mr(u32 ra, u32 rs) { return ori(ra, rs, 0); }
constexpr u32 crand(u32 bd, u32 ba, u32 bb)
{
  return (19u << 26) | (bd << 21) | (ba << 16) | (bb << 11) | (257 << 1);
}
constexpr u32 mflr(u32 rd) { return mfspr(rd, SPR_LR); }
constexpr u32 mfxer(u32 rd) { return mfspr(rd, SPR_XER); }

class TestHost final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32) override
  {
    ppc_state.npc = ppc_state.pc;
    context->Stop();
  }
  void Exception(PowerPC::PowerPCState& ppc_state) override
  {
    exceptions++;
    ppc_state.Exceptions = 0;
    context->Stop();
  }
  u64 TimeBase() override { return 0; }

  PowerPC::CPUContext* context = nullptr;
  int exceptions = 0;
};

struct Machine
{
  Machine(PowerPC::CoreType core, u32 hits)
      : memory(MEMORY_SIZE), context(reinterpret_cast<uintptr_t>(memory.data()), core),
        state(context.GetPPCState())
  {
    CHECK_EQ(context.SetInterpretedHits(hits), true);
    host.context = &context;
    context.SetHost(&host);
    context.GetMMU().Write<u32>(SC, CODE);
      }

  void Load(const std::vector<u32>& code, u32 helper)
  {
    context.GetMMU().Write<u32>(helper, HELPER);
    for (size_t i = 0; i < code.size(); i++)
      context.GetMMU().Write<u32>(code[i], FUNCTION + u32(i) * 4);
    context.InvalidateCode(FUNCTION, u32(code.size()) * 4);
    context.InvalidateCode(HELPER, 4);
  }

  // Calls the code at `address` with r3 = `arg`, r31 = `r31` and CR = `cr`, and the other state the
  // same every time, and returns true when the code returned to CODE
  bool Call(u32 address, u32 arg, u32 cr = 0, u32 r31 = 0)
  {
    for (u32& gpr : state.gpr)
      gpr = 0;
    state.gpr[3] = arg;
    state.gpr[31] = r31;
    state.gpr[1] = MEMORY_SIZE - 0x100;
    state.cr.Set(cr);
    state.xer_ca = 0;
    state.xer_so_ov = 0;
    state.spr[SPR_LR] = CODE;
    state.ps[2].SetPS0(1.5);
    state.ps[3].SetPS0(2.25);
    state.pc = address;
    state.npc = address;
    return context.Run(host, 10000) == PowerPC::RunEnd::Stop && state.pc == CODE;
  }

  std::vector<u8> memory;
  PowerPC::CPUContext context;
  PowerPC::PowerPCState& state;
  TestHost host;
};

// What differs between the interpreter's state and the JIT's, empty if nothing does
std::string Diff(const PowerPC::PowerPCState& want, const PowerPC::PowerPCState& got)
{
  std::string out;
  const auto check = [&](const char* name, int index, u64 w, u64 g) {
    if (w == g)
      return;
    char line[128];
    std::snprintf(line, sizeof line, " %s%s%d want %llx got %llx", name, index < 0 ? "" : "#",
                  index < 0 ? 0 : index, static_cast<unsigned long long>(w),
                  static_cast<unsigned long long>(g));
    out += line;
  };
  for (int i = 0; i < 32; i++)
    check("r", i, want.gpr[i], got.gpr[i]);
  for (int i = 0; i < 32; i++)
    check("f", i, want.ps[i].PS0AsU64(), got.ps[i].PS0AsU64());
  check("cr", -1, want.cr.Get(), got.cr.Get());
  check("lr", -1, want.spr[SPR_LR], got.spr[SPR_LR]);
  check("ctr", -1, want.spr[SPR_CTR], got.spr[SPR_CTR]);
  check("xer_ca", -1, want.xer_ca, got.xer_ca);
  check("xer_so_ov", -1, want.xer_so_ov, got.xer_so_ov);
  check("fpscr", -1, want.fpscr.Hex, got.fpscr.Hex);
  return out;
}

// What the code under test does: `setup`, a call of the helper (which uses up the analyzer's two
// follows), the branch, and `after`, which reads what `setup` made. With `cr_field` of 0 to 7, the
// setup makes that field by a compare of r3 against zero and the function leaves the CR in r4.
// The helper is a blr whose BI names `helper_bi`: the analyzer counts an unconditional branch as a
// read of the field its BI names, though the code it makes never reads one, and it does not even
// make code for the blr that it follows as the return.
struct Row
{
  std::string name;
  u32 helper;
  std::vector<u32> setup;
  u32 branch;
  std::vector<u32> after;
  int cr_field;
};

constexpr u32 BLR_BI(u32 bi) { return BLR | (bi << 16); }

// `held` GPRs that the setup makes before the compare and stores after it, so that they hold host
// registers of the JIT when the compare's field gets one: which host register a field gets
// decides whether the code that wrongly reads it finds the right value by luck
std::vector<u32> CompareHolding(u32 field, u32 held)
{
  std::vector<u32> setup;
  for (u32 i = 0; i < held; i++)
    setup.push_back(addi(10 + i, 3, s32(i) + 1));
  setup.push_back(cmpwi(field, 3, 0));
  for (u32 i = 0; i < held; i++)
    setup.push_back(stw(10 + i, s32(i) * 4, 1));
  return setup;
}

std::vector<Row> MakeRows()
{
  std::vector<Row> rows;
  struct Kind
  {
    const char* name;
    u32 branch;
  };
  // bl and b go through JitArm64::bx, whose flush at the end of the block is a full one
  const Kind kinds[] = {{"bcl 20,31", bcl(20, 31, 4)}, {"bl", bl(4)}, {"b", b(4)}};
  for (const Kind& kind : kinds)
  {
    for (u32 field = 0; field < 8; field++)
    {
      for (u32 held = 0; held < 4; held++)
      {
        rows.push_back({std::string(kind.name) + " cr" + std::to_string(field) + " held " +
                            std::to_string(held),
                        BLR_BI(field * 4),
                        CompareHolding(field, held),
                        kind.branch,
                        {bc(4, field * 4 + 2, 8), li(5, 1), mfcr(4)},
                        int(field)});
      }
    }
    // two fields, one of them read by the helper's return, and the CR logic that reads both
    rows.push_back({std::string(kind.name) + " crand cr1 cr2", BLR_BI(4),
                    {cmpwi(1, 3, 0), cmpwi(2, 3, 7)}, kind.branch, {crand(2, 6, 10), mfcr(4)}, -1});
    // the state other than CR that the code after the branch reads
    rows.push_back({std::string(kind.name) + " carry", BLR, {addic(9, 3, -1)}, kind.branch,
                    {addze(7, 8), mfxer(6)}, -1});
    rows.push_back({std::string(kind.name) + " lr", BLR, {li(14, 7)}, kind.branch,
                    {mflr(5), mfcr(4)}, -1});
    rows.push_back({std::string(kind.name) + " gprs", BLR,
                    {addi(14, 3, 1), addi(15, 3, 2), mr(16, 14)}, kind.branch,
                    {add(7, 14, 15), add(8, 16, 7)}, -1});
    rows.push_back({std::string(kind.name) + " fprs", BLR, {fadd(1, 2, 3), fmul(4, 2, 3)},
                    kind.branch, {fadd(5, 1, 4), mffs(6)}, -1});
  }
  return rows;
}

// Calls `row` on the interpreter and on the JIT `hits` + 3 times, with a result of each kind
// (less, equal, greater) for the compare, and requires the same state after every call
void RunRow(const Row& row, u32 hits)
{
  // r31 keeps the return address, which the branch under test overwrites when it links
  std::vector<u32> code = {mflr(31)};
  code.insert(code.end(), row.setup.begin(), row.setup.end());
  code.push_back(bl(s32(HELPER - (FUNCTION + u32(code.size()) * 4))));
  code.push_back(row.branch);
  code.insert(code.end(), row.after.begin(), row.after.end());
  code.push_back(mtspr(SPR_LR, 31));
  code.push_back(BLR);

  Machine reference(PowerPC::CoreType::Interpreter, 0);
  Machine jit(PowerPC::CoreType::JIT, hits);
  for (Machine* m : {&reference, &jit})
    m->Load(code, row.helper);
  // The helper's start has to be as hot as the setting asks, or the analyzer does not follow the
  // call and the branch under test is no longer the branch that ends the block
  for (u32 i = 0; i < hits; i++)
  {
    CHECK_EQ(reference.Call(HELPER, 0), true);
    CHECK_EQ(jit.Call(HELPER, 0), true);
  }

  const u32 args[] = {u32(-5), 0, 7};
  for (u32 call = 0; call < hits + 3; call++)
  {
    const u32 arg = args[call % 3];
    CHECK_EQ(reference.Call(FUNCTION, arg), true);
    CHECK_EQ(jit.Call(FUNCTION, arg), true);
    const std::string diff = Diff(reference.state, jit.state);
    if (!diff.empty())
    {
      std::fprintf(stderr, "%s, hits %u, call %u (r3 %d):%s\n", row.name.c_str(), hits, call,
                   int(arg), diff.c_str());
      s_failures++;
    }
    if (row.cr_field >= 0)
    {
      // the field of a compare against zero: 8 less, 4 greater, 2 equal, and the others zero
      const u32 nibble = int(arg) < 0 ? 8 : int(arg) > 0 ? 4 : 2;
      CHECK_EQ(reference.state.gpr[4], nibble << (28 - 4 * row.cr_field));
      CHECK_EQ(jit.state.gpr[4], nibble << (28 - 4 * row.cr_field));
    }
  }
  // The block after the branch was compiled when the first was, and every entry runs that code, not
  // only the one that follows the first block, which leaves the field in the host register that the
  // code wrongly reads. Enter it from elsewhere, with a CR that the first block did not make.
  const u32 after_branch = FUNCTION + (1 + u32(row.setup.size()) + 2) * 4;
  for (const u32 cr : {u32(0x12345678), u32(0xa5c3e1f0), u32(0x0f1e2d3c)})
  {
    CHECK_EQ(reference.Call(after_branch, 5, cr, CODE), true);
    CHECK_EQ(jit.Call(after_branch, 5, cr, CODE), true);
    const std::string diff = Diff(reference.state, jit.state);
    if (!diff.empty())
    {
      std::fprintf(stderr, "%s, hits %u, entered after the branch with cr %08x:%s\n",
                   row.name.c_str(), hits, cr, diff.c_str());
      s_failures++;
    }
  }
  // the JIT really translated the function, or the row says nothing about it
  CHECK_EQ(jit.context.GetTranslationCounts().blocks >= 2, true);
}

void TestColdBranchExit()
{
  for (const Row& row : MakeRows())
  {
    for (const u32 hits : {u32(0), u32(1), u32(2), u32(3), u32(5)})
      RunRow(row, hits);
  }
}
}  // namespace

int main()
{
  TestColdBranchExit();
  if (s_failures != 0)
  {
    std::fprintf(stderr, "%d check(s) failed\n", s_failures);
    return 1;
  }
  std::puts("ok");
  return 0;
}
