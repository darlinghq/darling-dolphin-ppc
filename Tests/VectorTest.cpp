// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

#include "Core/PowerPC/CPUContext.h"
#include "Core/PowerPC/Host.h"
#include "Core/PowerPC/HostFault.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"

namespace
{
int failures;
#define CHECK(x) do { if (!(x)) { std::printf("%s:%d: %s\n", __FILE__, __LINE__, #x); ++failures; } } while (0)

constexpr u32 VX(u32 op, u32 vd, u32 va, u32 vb)
{
  return (4u<<26)|(vd<<21)|(va<<16)|(vb<<11)|op;
}
constexpr u32 VA(u32 op, u32 vd, u32 va, u32 vb, u32 vc)
{
  return (4u<<26)|(vd<<21)|(va<<16)|(vb<<11)|(vc<<6)|op;
}
constexpr u32 XV(u32 op, u32 vd, u32 ra, u32 rb)
{
  return (31u<<26)|(vd<<21)|(ra<<16)|(rb<<11)|(op<<1);
}
constexpr u32 X(u32 op, u32 rd, u32 ra, u32 rb)
{
  return (31u<<26)|(rd<<21)|(ra<<16)|(rb<<11)|(op<<1);
}
constexpr u32 ADDI(u32 rd, u32 ra, s32 value)
{
  return (14u << 26) | (rd << 21) | (ra << 16) | (static_cast<u32>(value) & 0xffff);
}
constexpr u32 FADD(u32 fd, u32 fa, u32 fb)
{
  return (63u << 26) | (fd << 21) | (fa << 16) | (fb << 11) | (21 << 1);
}
constexpr u32 B(s32 displacement)
{
  return (18u << 26) | (static_cast<u32>(displacement) & 0x03fffffcu);
}
constexpr u32 SPRField(u32 spr) { return ((spr&31)<<16)|(((spr>>5)&31)<<11); }
constexpr u32 SC = 0x44000002;

void HostFaultHandler(int signal, siginfo_t* info, void* context)
{
  if (!PowerPC::HandleHostFault(info->si_addr, context))
    std::signal(signal, SIG_DFL);
}

// What a program can see of the processor.
struct Registers
{
  Registers(const PowerPC::PowerPCState& state)
      : pc(state.pc), cr(state.cr.Get()), dar(state.spr[SPR_DAR]), exceptions(state.Exceptions),
        vrsave(state.spr[256])
  {
    std::copy_n(std::begin(state.gpr), gpr.size(), gpr.begin());
    for (size_t v = 0; v < vr.size(); ++v)
      for (size_t i = 0; i < 4; ++i)
        vr[v][i] = state.vr[v].Get<u32>(i);
  }
  bool operator==(const Registers&) const = default;

  u32 pc, cr, dar, exceptions, vrsave;
  std::array<u32, 32> gpr;
  std::array<std::array<u32, 4>, 32> vr;
};

class Host final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState&, u32) override { context->Stop(); }
  void Exception(PowerPC::PowerPCState& state) override
  {
    ++exceptions;
    exception_bits = state.Exceptions;
    if (record_faults)
      faults.emplace_back(state);
    state.Exceptions = 0;
    state.npc = state.pc + 4;
  }
  u64 TimeBase() override { return 0; }
  PowerPC::CPUContext* context{};
  int exceptions{};
  u32 exception_bits{};
  bool record_faults{};
  std::vector<Registers> faults;
};

struct Machine
{
  explicit Machine(PowerPC::CoreType core, bool altivec)
      : memory(0x10000), context(reinterpret_cast<uintptr_t>(memory.data()), core,
                                PowerPC::CPUContext::DEFAULT_CODE_SIZE, altivec),
        state(context.GetPPCState()), mmu(context.GetMMU())
  {
    host.context=&context;
    context.SetHost(&host);
    CHECK(context.SetInterpretedHits(0));
  }
  void Run(const std::vector<u32>& words)
  {
    u32 pc=0x1000;
    for(u32 word:words){mmu.Write<u32>(word,pc);pc+=4;}
    mmu.Write<u32>(SC,pc);
    state.pc=0x1000;
    context.Run(host,1000);
  }
  std::vector<u8> memory;
  PowerPC::CPUContext context;
  PowerPC::PowerPCState& state;
  PowerPC::MMU& mmu;
  Host host;
};

void FillBytes(PowerPC::VectorRegister& v, u8 first)
{
  for(size_t i=0;i<16;++i)v.Set<u8>(i,u8(first+i));
}

void TestOff(PowerPC::CoreType core)
{
  Machine m(core,false);
  m.Run({VX(128,3,1,2)});
  CHECK(m.host.exceptions==1);
  CHECK(m.host.exception_bits&EXCEPTION_PROGRAM);
  CHECK(!m.state.vector_used);
}

void TestIntegerAndFormatting(PowerPC::CoreType core)
{
  Machine m(core,true);
  FillBytes(m.state.vr[1],0);
  FillBytes(m.state.vr[2],16);
  for(size_t i=0;i<4;++i){m.state.vr[4].Set<u32>(i,0xffffffff);m.state.vr[5].Set<u32>(i,1);}
  m.state.vr[6].Set<u8>(0,127);m.state.vr[7].Set<u8>(0,1);
  for(size_t i=0;i<16;++i)m.state.vr[8].Set<u8>(i,u8(31-i));
  m.Run({VX(128,3,4,5), VX(768,9,6,7), VX(134|0x400,10,3,5), VA(43,11,1,2,8),
         VA(44,12,1,2,0), VX(12,13,1,2), VX(14,14,13,13), VX(780,15,31,0),
         VA(34,16,4,5,5)});
  CHECK(m.state.vr[3].Get<u32>(0)==0);
  CHECK(m.state.vr[9].Get<u8>(0)==127);
  CHECK(m.state.vscr&1);
  CHECK(m.state.cr.GetField(6)==2);
  for(size_t i=0;i<16;++i)CHECK(m.state.vr[11].Get<u8>(i)==u8(31-i));
  CHECK(m.state.vr[12].Get<u8>(0)==m.state.vr[1].Get<u8>(0));
  CHECK(m.state.vr[13].Get<u8>(0)==m.state.vr[1].Get<u8>(0));
  CHECK(m.state.vr[15].Get<u8>(7)==0xff);
}

void TestMemoryAndControl(PowerPC::CoreType core)
{
  Machine m(core,true);
  for(size_t i=0;i<32;++i)m.memory[0x4000+i]=u8(0x80+i);
  m.state.gpr[3]=0x4007;
  m.state.gpr[4]=0x5003;
  m.state.spr[256]=0x12345678;
  m.Run({XV(103,1,0,3), XV(231,1,0,4), XV(6,2,0,3), X(339,5,0,0)|SPRField(256),
         X(467,5,0,0)|SPRField(256), XV(342,0,3,4)});
  for(size_t i=0;i<16;++i)
  {
    CHECK(m.state.vr[1].Get<u8>(i)==u8(0x80+i));
    CHECK(m.memory[0x5000+i]==u8(0x80+i));
    CHECK(m.state.vr[2].Get<u8>(i)==u8(7+i));
  }
  CHECK(m.state.gpr[5]==0x12345678);
  CHECK(m.state.spr[256]==0x12345678);
}

void TestFloating(PowerPC::CoreType core)
{
  Machine m(core,true);
  for(size_t i=0;i<4;++i)
  {
    m.state.vr[1].Set<u32>(i,std::bit_cast<u32>(1.5f));
    m.state.vr[2].Set<u32>(i,std::bit_cast<u32>(2.0f));
    m.state.vr[3].Set<u32>(i,std::bit_cast<u32>(0.5f));
  }
  m.Run({VX(10,4,1,2),VA(46,5,1,2,3),VX(198|0x400,6,4,4)});
  CHECK(std::bit_cast<float>(m.state.vr[4].Get<u32>(0))==3.5f);
  CHECK(std::bit_cast<float>(m.state.vr[5].Get<u32>(0))==2.75f);
  CHECK(m.state.cr.GetField(6)==8);

  m.state.vr[2].Set<u32>(0,1);
  m.state.vr[3].Set<u32>(0,0);
  m.state.vscr=0;
  m.Run({VX(10,4,2,3)});
  CHECK(m.state.vr[4].Get<u32>(0)==1);
  m.state.vscr=0x10000;
  m.Run({VX(10,4,2,3)});
  CHECK(m.state.vr[4].Get<u32>(0)==0);
}

void TestQemu7400Smoke(PowerPC::CoreType core)
{
  static constexpr u8 a[16] = {0,   1,   127, 128, 255, 16,  32, 64,
                               126, 127, 128, 129, 254, 255, 85, 170};
  static constexpr u8 b[16] = {1, 255, 1,   255, 1, 112, 224, 192,
                               2, 2,   254, 254, 2, 2,   170, 85};
  static constexpr u8 add[16] = {1,   0,   128, 127, 0,   128, 0,   0,
                                 128, 129, 126, 127, 0,   1,   255, 255};
  static constexpr u8 sat[16] = {1,   0,   127, 128, 0,   127, 0,   0,
                                 127, 127, 128, 128, 0,   1,   255, 255};
  Machine m(core, true);
  for (size_t i = 0; i < 16; ++i)
  {
    m.state.vr[1].Set<u8>(i, a[i]);
    m.state.vr[2].Set<u8>(i, b[i]);
  }
  m.Run({VX(0, 3, 1, 2), VX(768, 4, 1, 2), VX(6 | 0x400, 5, 1, 2),
         VX(1540, 6, 0, 0)});
  for (size_t i = 0; i < 16; ++i)
  {
    CHECK(m.state.vr[3].Get<u8>(i) == add[i]);
    CHECK(m.state.vr[4].Get<u8>(i) == sat[i]);
    CHECK(m.state.vr[5].Get<u8>(i) == 0);
  }
  CHECK(m.state.vr[6].Get<u32>(3) == 1);
  CHECK(m.state.cr.GetField(6) == 2);
}

void TestReviewCases(PowerPC::CoreType core)
{
  CHECK(VX(6 | 0x400, 5, 1, 2) == 0x10a11406);
  Machine m(core, true);

  m.state.vr[1].Set<u32>(0, 0x8197af6d);
  m.Run({VX(782, 3, 1, 1)});
  CHECK(m.state.vr[3].Get<u16>(0) == 0xcaad);

  m.state.vr[1].Set<u32>(0, std::bit_cast<u32>(2.0f));
  m.state.vr[2].Set<u32>(0, std::bit_cast<u32>(1.0f));
  m.Run({VX(966 | 0x400, 3, 1, 2)});
  CHECK(m.state.vr[3].Get<u32>(0) == 0x80000000);
  CHECK(m.state.cr.GetField(6) == 0);
  m.state.vr[1].Set<u32>(0, 0x7fc12345);
  m.Run({VX(966 | 0x400, 3, 1, 2)});
  CHECK(m.state.vr[3].Get<u32>(0) == 0xc0000000);
  CHECK(m.state.cr.GetField(6) == 0);

  for (size_t i = 0; i < 4; ++i)
  {
    m.state.vr[1].Set<u32>(i, 0);
    m.state.vr[2].Set<u32>(i, 0x80000000);
    m.state.vr[4].Set<u32>(i, 0x80000000);
  }
  m.state.vscr = 0;
  m.Run({VA(39, 3, 1, 1, 4), VX(1544, 5, 1, 2)});
  CHECK(m.state.vr[3].Get<u32>(0) == 0x80000000);
  CHECK(m.state.vr[5].Get<u32>(0) == 0x80000000);
  CHECK((m.state.vscr & 1) == 0);

  m.state.vr[1].Set<u32>(0, 1);
  m.state.vr[2].Set<u32>(0, 0xbf800000);
  m.state.vr[4].Set<u32>(0, 0xff800000);
  m.Run({VA(41, 3, 1, 2, 4), VX(1800, 5, 1, 4)});
  CHECK(m.state.vr[3].Get<u32>(0) == 0xff800000);
  CHECK(m.state.vr[5].Get<u32>(0) == 0xff800001);
}

void TestVectorFloatModeAndNaNs(PowerPC::CoreType core)
{
  for (u32 rn = 0; rn < 4; ++rn)
  {
    for (u32 ni = 0; ni < 2; ++ni)
    {
      for (u32 nj = 0; nj < 2; ++nj)
      {
        Machine m(core, true);
        m.state.fpscr.RN = static_cast<Common::FPU::RoundMode>(rn);
        m.state.fpscr.NI = ni;
        PowerPC::RoundingModeUpdated(m.state);
        m.state.vscr = nj ? 0x10000 : 0;
        m.state.vr[1].Set<u32>(0, 0x3f800000);
        m.state.vr[2].Set<u32>(0, 0x33800000);
        m.state.vr[1].Set<u32>(1, 0);
        m.state.vr[2].Set<u32>(1, 1);
        m.Run({VX(10, 3, 1, 2)});
        CHECK(m.state.vr[3].Get<u32>(0) == 0x3f800000);
        CHECK(m.state.vr[3].Get<u32>(1) == (nj ? 0u : 1u));
        m.Run({VX(710 | 0x400, 4, 2, 1)});
        CHECK(m.state.vr[4].Get<u32>(1) == (nj ? 0u : UINT32_MAX));
        CHECK(m.state.cr.GetField(6) == (nj ? 2u : 0u));
      }
    }
  }

  Machine m(core, true);
  m.state.vr[1].Set<u32>(0, 0xffc12345);
  m.state.vr[2].Set<u32>(0, 0x7fc54321);
  m.state.vr[4].Set<u32>(0, 0x3f800000);
  m.Run({VX(10, 3, 1, 2), VX(1034, 5, 1, 2), VA(47, 6, 1, 2, 4)});
  CHECK(m.state.vr[3].Get<u32>(0) == 0xffc12345);
  CHECK(m.state.vr[5].Get<u32>(0) == 0xffc12345);
  CHECK(m.state.vr[6].Get<u32>(0) == 0xffc12345);
  m.state.vr[1].Set<u32>(0, 0x3f800000);
  m.state.vr[2].Set<u32>(0, 0x7f812345);
  m.Run({VX(74, 3, 1, 2)});
  CHECK(m.state.vr[3].Get<u32>(0) == 0x7fc12345);
}

void TestVectorFloatModeRestoration(PowerPC::CoreType core)
{
  const auto set_inputs = [](PowerPC::PowerPCState& state) {
    state.ps[0].SetPS0(std::bit_cast<u64>(1.0));
    state.ps[1].SetPS0(std::bit_cast<u64>(0x1p-53));
    state.ps[2].SetPS0(std::bit_cast<u64>(0x0.0000000000001p-1022));
    state.ps[3].SetPS0(std::bit_cast<u64>(0.0));
    state.vr[1].Set<u32>(0, 0x3f800000);
    state.vr[2].Set<u32>(0, 0x33800000);
  };
  const auto scalar_result = [&](u32 rn, u32 ni) {
    Machine reference(core, true);
    reference.state.fpscr.RN = static_cast<Common::FPU::RoundMode>(rn);
    reference.state.fpscr.NI = ni;
    PowerPC::RoundingModeUpdated(reference.state);
    set_inputs(reference.state);
    reference.Run({FADD(4, 0, 1), FADD(5, 2, 3)});
    return std::array{reference.state.ps[4].PS0AsU64(), reference.state.ps[5].PS0AsU64()};
  };
  const auto check_result = [](const Machine& machine, const std::array<u64, 2>& expected,
                               const char* path, u32 rn, u32 ni, u32 nj) {
    if (machine.state.ps[4].PS0AsU64() != expected[0] ||
        machine.state.ps[5].PS0AsU64() != expected[1])
      std::printf("mode restore %s RN=%u NI=%u NJ=%u got %016llx/%016llx expected %016llx/%016llx\n",
                  path, rn, ni, nj,
                  static_cast<unsigned long long>(machine.state.ps[4].PS0AsU64()),
                  static_cast<unsigned long long>(machine.state.ps[5].PS0AsU64()),
                  static_cast<unsigned long long>(expected[0]),
                  static_cast<unsigned long long>(expected[1]));
    CHECK(machine.state.ps[4].PS0AsU64() == expected[0]);
    CHECK(machine.state.ps[5].PS0AsU64() == expected[1]);
  };

  for (u32 rn = 0; rn < 4; ++rn)
  {
    for (u32 ni = 0; ni < 2; ++ni)
    {
      const auto expected = scalar_result(rn, ni);
      for (u32 nj = 0; nj < 2; ++nj)
      {
        const auto prepare = [&](Machine& machine) {
          machine.state.fpscr.RN = static_cast<Common::FPU::RoundMode>(rn);
          machine.state.fpscr.NI = ni;
          PowerPC::RoundingModeUpdated(machine.state);
          machine.state.vscr = nj ? 0x10000 : 0;
          set_inputs(machine.state);
        };

        Machine direct(core, true);
        prepare(direct);
        direct.Run({VX(10, 3, 1, 2), FADD(4, 0, 1), FADD(5, 2, 3)});
        check_result(direct, expected, "direct", rn, ni, nj);

        Machine branch(core, true);
        prepare(branch);
        branch.Run({VX(10, 3, 1, 2), B(8), VX(128, 6, 1, 2), FADD(4, 0, 1),
                    FADD(5, 2, 3)});
        check_result(branch, expected, "branch", rn, ni, nj);

        Machine fallback(core, true);
        prepare(fallback);
        fallback.Run({VX(10, 3, 1, 2), VX(266, 6, 0, 2), FADD(4, 0, 1), FADD(5, 2, 3)});
        check_result(fallback, expected, "fallback", rn, ni, nj);

        Machine callback(core, true);
        prepare(callback);
        callback.Run({VX(10, 3, 1, 2)});
        callback.Run({FADD(4, 0, 1), FADD(5, 2, 3)});
        check_result(callback, expected, "callback", rn, ni, nj);

        constexpr size_t size = 0x10000;
        constexpr u32 code = 0x1000;
        constexpr u32 target = 0x8000;
        u8* memory = static_cast<u8*>(
            mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        CHECK(memory != MAP_FAILED);
        if (memory == MAP_FAILED)
          continue;
        PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory), core,
                                    PowerPC::CPUContext::DEFAULT_CODE_SIZE, true);
        Host host;
        host.context = &context;
        context.SetHost(&host);
        CHECK(context.SetInterpretedHits(0));
        auto& state = context.GetPPCState();
        auto& mmu = context.GetMMU();
        state.fpscr.RN = static_cast<Common::FPU::RoundMode>(rn);
        state.fpscr.NI = ni;
        PowerPC::RoundingModeUpdated(state);
        state.vscr = nj ? 0x10000 : 0;
        set_inputs(state);
        state.gpr[3] = target;
        const std::array code_words = {VX(10, 3, 1, 2), XV(103, 6, 0, 3), FADD(4, 0, 1),
                                       FADD(5, 2, 3), SC};
        for (size_t i = 0; i < code_words.size(); ++i)
          mmu.Write<u32>(code_words[i], code + static_cast<u32>(i * 4));
        CHECK(munmap(memory + target, 4096) == 0);
        state.pc = code;
        context.Run(host, 100);
        CHECK(host.exceptions == 1);
        CHECK(state.ps[4].PS0AsU64() == expected[0]);
        CHECK(state.ps[5].PS0AsU64() == expected[1]);
        munmap(memory, target);
        munmap(memory + target + 4096, size - target - 4096);
      }
    }
  }
}

void TestLiveFPRsAcrossNativeVector(PowerPC::CoreType core)
{
  Machine m(core, true);
  m.state.ps[0].SetPS0(std::bit_cast<u64>(1.25));
  m.state.ps[1].SetPS0(std::bit_cast<u64>(2.5));
  FillBytes(m.state.vr[1], 0);
  FillBytes(m.state.vr[2], 16);
  for (size_t i = 0; i < 16; ++i)
    m.state.vr[3].Set<u8>(i, static_cast<u8>(31 - i));
  m.Run({FADD(2,0,1),FADD(3,0,1),FADD(4,0,1),FADD(5,0,1),FADD(6,0,1),FADD(7,0,1),
         FADD(8,0,1),FADD(9,0,1),FADD(10,0,1),FADD(11,0,1),FADD(12,0,1),FADD(13,0,1),
         FADD(14,0,1),FADD(15,0,1),VA(42,4,1,2,3),VA(43,5,1,2,3),VX(966|0x400,6,1,2),FADD(16,2,3),
         FADD(17,4,5),FADD(18,6,7),FADD(19,8,9),FADD(20,10,11),FADD(21,12,13),
         FADD(22,14,15)});
  for (size_t i = 16; i <= 22; ++i)
    CHECK(std::bit_cast<double>(m.state.ps[i].PS0AsU64()) == 7.5);
}

void TestVectorFaults(PowerPC::CoreType core)
{
  constexpr size_t size = 0x10000;
  constexpr u32 code = 0x1000;
  constexpr u32 target = 0x8000;
  constexpr u32 load_ops[] = {103, 359, 7, 39, 71};
  constexpr u32 store_ops[] = {231, 487, 135, 167, 199};

  const auto run_fault = [&](u32 op, bool store, bool read_only) {
    u8* memory = static_cast<u8*>(
        mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    CHECK(memory != MAP_FAILED);
    if (memory == MAP_FAILED)
      return;
    std::memset(memory + target, 0x5a, 4096);
    PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory), core,
                                PowerPC::CPUContext::DEFAULT_CODE_SIZE, true);
    auto& state = context.GetPPCState();
    auto& mmu = context.GetMMU();
    Host host;
    host.context = &context;
    context.SetHost(&host);
    CHECK(context.SetInterpretedHits(0));
    mmu.Write<u32>(XV(op, 1, 0, 3), code);
    mmu.Write<u32>(SC, code + 4);
    state.pc = code;
    state.gpr[3] = target + 3;
    FillBytes(state.vr[1], 0x90);
    const PowerPC::VectorRegister before = state.vr[1];
    if (read_only)
      CHECK(mprotect(memory + target, 4096, PROT_READ) == 0);
    else
      CHECK(munmap(memory + target, 4096) == 0);
    context.Run(host, 20);
    CHECK(host.exceptions == 1);
    CHECK((host.exception_bits & EXCEPTION_DSI) != 0);
    CHECK(state.spr[SPR_DAR] >= target && state.spr[SPR_DAR] < target + 16);
    if (!store)
      CHECK(std::memcmp(&before, &state.vr[1], sizeof(before)) == 0);
    if (read_only)
    {
      CHECK(mprotect(memory + target, 4096, PROT_READ | PROT_WRITE) == 0);
      for (size_t i = 0; i < 16; ++i)
        CHECK(memory[target + i] == 0x5a);
    }
    munmap(memory, size);
  };

  for (const u32 op : load_ops)
    run_fault(op, false, false);
  for (const u32 op : store_ops)
  {
    run_fault(op, true, false);
    run_fault(op, true, true);
  }
}

void TestVectorEndAddressFaults(PowerPC::CoreType core)
{
  constexpr u64 four_gib = u64{1} << 32;
  constexpr size_t block = 0x10000;
  void* const probe = mmap(nullptr, block, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  CHECK(probe != MAP_FAILED);
  if (probe == MAP_FAILED)
    return;
  const uintptr_t start = reinterpret_cast<uintptr_t>(probe) & ~(four_gib - 1);
  munmap(probe, block);
  uintptr_t base = 0;
  for (uintptr_t n = 1; n <= 16 && start > n * 2 * four_gib; ++n)
  {
    const uintptr_t candidate = start - n * 2 * four_gib;
    const int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE;
    void* const low = mmap(reinterpret_cast<void*>(candidate), block, PROT_READ | PROT_WRITE,
                           flags, -1, 0);
    void* const top = mmap(reinterpret_cast<void*>(candidate + four_gib - block), block,
                           PROT_NONE, flags, -1, 0);
    if (low == reinterpret_cast<void*>(candidate) &&
        top == reinterpret_cast<void*>(candidate + four_gib - block))
    {
      base = candidate;
      break;
    }
    if (low != MAP_FAILED)
      munmap(low, block);
    if (top != MAP_FAILED)
      munmap(top, block);
  }
  CHECK(base != 0);
  if (base == 0)
    return;

  constexpr u32 load_ops[] = {103, 359, 7, 39, 71};
  constexpr u32 store_ops[] = {231, 487, 135, 167, 199};
  const auto run = [&](u32 op, bool store) {
    PowerPC::CPUContext context(base, core, PowerPC::CPUContext::DEFAULT_CODE_SIZE, true);
    Host host;
    host.context = &context;
    context.SetHost(&host);
    CHECK(context.SetInterpretedHits(0));
    auto& state = context.GetPPCState();
    auto& mmu = context.GetMMU();
    mmu.Write<u32>(XV(op, 1, 0, 3), 0x1000);
    mmu.Write<u32>(SC, 0x1004);
    state.pc = 0x1000;
    state.gpr[3] = 0xffffffff;
    FillBytes(state.vr[1], 0x70);
    const PowerPC::VectorRegister before = state.vr[1];
    context.Run(host, 20);
    CHECK(host.exceptions == 1);
    CHECK((host.exception_bits & EXCEPTION_DSI) != 0);
    CHECK(state.spr[SPR_DAR] >= 0xfffffff0u);
    if (!store)
      CHECK(std::memcmp(&before, &state.vr[1], sizeof(before)) == 0);
  };
  for (const u32 op : load_ops)
    run(op, false);
  for (const u32 op : store_ops)
    run(op, true);

  munmap(reinterpret_cast<void*>(base), block);
  munmap(reinterpret_cast<void*>(base + four_gib - block), block);
}

// The registers an instruction reads have to be known to the translator, or it drops a value that a later instruction
// overwrites: lvsl and lvsr read rA and rB although they do not access memory.
void TestAddressRegistersOfPermuteLoads(PowerPC::CoreType core)
{
  for (const u32 op : {6u, 38u})
  {
    Machine m(core, true);
    m.state.gpr[3] = 0x4002;
    m.state.gpr[4] = 0x20;
    m.Run({ADDI(3, 3, 1), ADDI(4, 4, 2), XV(op, 1, 4, 3), ADDI(3, 0, 9), ADDI(4, 0, 8)});
    CHECK(m.state.vr[1].Get<u8>(0) == (op == 6 ? 5 : 11));
    CHECK(m.state.gpr[3] == 9);
    CHECK(m.state.gpr[4] == 8);
  }
}

// A program in memory of its own whose last 16 KiB cannot be accessed.
struct FaultingMachine
{
  static constexpr size_t SIZE = 0x10000;
  static constexpr u32 CODE = 0x1000;
  static constexpr u32 DATA = 0x8000;
  static constexpr u32 HOLE = 0xc000;

  explicit FaultingMachine(PowerPC::CoreType core)
      : memory(static_cast<u8*>(
            mmap(nullptr, SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0))),
        context(reinterpret_cast<uintptr_t>(memory), core, PowerPC::CPUContext::DEFAULT_CODE_SIZE,
                true),
        state(context.GetPPCState())
  {
    CHECK(memory != MAP_FAILED);
    CHECK(mprotect(memory + HOLE, SIZE - HOLE, PROT_NONE) == 0);
    host.context = &context;
    host.record_faults = true;
    context.SetHost(&host);
    CHECK(context.SetInterpretedHits(0));
  }
  ~FaultingMachine() { munmap(memory, SIZE); }
  FaultingMachine(const FaultingMachine&) = delete;
  FaultingMachine& operator=(const FaultingMachine&) = delete;

  void Run(const std::vector<u32>& words)
  {
    u32 address = CODE;
    for (const u32 word : words)
    {
      context.GetMMU().Write<u32>(word, address);
      address += 4;
    }
    context.GetMMU().Write<u32>(SC, address);
    state.pc = CODE;
    context.Run(host, 1000);
  }
  bool SameAs(const FaultingMachine& other) const
  {
    return Registers(state) == Registers(other.state) && host.faults == other.host.faults &&
           std::memcmp(memory, other.memory, HOLE) == 0;
  }

  u8* memory;
  PowerPC::CPUContext context;
  PowerPC::PowerPCState& state;
  Host host;
};

// A load or store that faults after its address registers were changed, which a later instruction overwrites, shows the
// changed values to the handler.
void TestFaultAfterChangedAddress(PowerPC::CoreType core)
{
  for (const u32 op : {103u, 231u, 7u, 39u, 71u, 135u, 167u, 199u})
  {
    FaultingMachine m(core);
    m.state.gpr[3] = 0xb000;
    m.state.gpr[4] = 0x10;
    m.Run({ADDI(3, 3, 0x1000), ADDI(4, 4, 0x20), VX(6 | 0x400, 2, 1, 1), XV(op, 1, 4, 3), ADDI(3, 0, 9),
           ADDI(4, 0, 8), X(19, 5, 0, 0)});
    CHECK(m.host.faults.size() == 1);
    if (m.host.faults.size() != 1)
      continue;
    const Registers& at_fault = m.host.faults[0];
    CHECK(at_fault.pc == FaultingMachine::CODE + 12);
    CHECK(at_fault.gpr[3] == 0xc000 && at_fault.gpr[4] == 0x30);
    CHECK(((at_fault.cr >> 4) & 15) == 8);
    CHECK(m.state.gpr[3] == 9 && m.state.gpr[4] == 8);
  }
}

// CR6 of a recording compare, read in the block after the one with the compare; an integer compare wrote it before.
void TestCompareResultInNextBlock(PowerPC::CoreType core)
{
  FaultingMachine m(core);
  m.state.vr[2].Set<u8>(0, 1);
  constexpr u32 CMPWI_CR6 = (11u << 26) | (6u << 23) | (3u << 16) | 5;  // cmpwi cr6,r3,5
  m.Run({CMPWI_CR6, VX(6 | 0x400, 3, 1, 1), B(4), X(19, 4, 0, 0), CMPWI_CR6, VX(6 | 0x400, 3, 1, 2),
         B(4), X(19, 5, 0, 0)});
  CHECK(((m.state.gpr[4] >> 4) & 15) == 8);
  CHECK(((m.state.gpr[5] >> 4) & 15) == 0);
}

// Random mixtures of vector and integer instructions, with faults and in several blocks, end in the same state as on the
// interpreter, and every fault shows the same registers.
void TestMixedPrograms(PowerPC::CoreType core)
{
  std::mt19937 random(7400);
  const auto below = [&](u32 n) { return static_cast<u32>(random() % n); };
  size_t faults = 0;
  for (int round = 0; round < 600; ++round)
  {
    // r10 is the base of the data and stays as it is; every index register is masked right before its use
    std::vector<u32> words;
    for (int i = 0; i < 32; ++i)
    {
      const u32 d = 3 + below(4), a = 3 + below(4), b = 3 + below(4);
      const u32 vd = below(6), va = below(6), vb = below(6);
      switch (below(12))
      {
      case 0:
        words.push_back(ADDI(d, below(3) ? a : 0, static_cast<s32>(below(0x4000)) - 0x2000));
        break;
      case 1:
        words.push_back(X(266, d, a, b));  // add
        break;
      case 2:
        words.push_back((31u << 26) | ((below(2) ? 6u : below(8)) << 23) | (a << 16) | (b << 11));  // cmpw
        break;
      case 3:
        words.push_back(X(19, d, 0, 0));  // mfcr
        break;
      case 4:
        words.push_back(XV(below(2) ? 6 : 38, vd, below(3) ? a : 0, b));
        break;
      case 5:
        words.push_back(VX(6 | (below(2) ? 0x400 : 0), vd, va, vb));  // vcmpequb
        break;
      case 6:
        words.push_back(below(2) ? VX(128, vd, va, vb) : VA(43, vd, va, vb, below(6)));  // vadduwm, vperm
        break;
      case 7:
        words.push_back(B(4));  // the next instruction begins a block
        break;
      case 8:
        words.push_back(XV(below(2) ? 342 : 374, 0, a, b));  // dst, dstst
        break;
      default:
      {
        static constexpr std::array ops{103u, 231u, 7u, 39u, 71u, 135u, 167u, 199u};
        words.push_back((21u << 26) | (a << 21) | (b << 16) | (17 << 6) | (31 << 1));  // rlwinm b,a,0,17,31
        words.push_back(XV(ops[below(ops.size())], vd, 10, b));
        break;
      }
      }
    }
    FaultingMachine expected(PowerPC::CoreType::Interpreter);
    FaultingMachine got(core);
    const u32 seed = random();
    for (FaultingMachine* m : {&expected, &got})
    {
      std::mt19937 values(seed);
      for (u32 r = 3; r < 7; ++r)
        m->state.gpr[r] = values();
      m->state.gpr[10] = FaultingMachine::DATA;
      for (u32 v = 0; v < 6; ++v)
        for (size_t i = 0; i < 4; ++i)
          m->state.vr[v].Set<u32>(i, values());
      for (size_t i = FaultingMachine::DATA; i < FaultingMachine::HOLE; ++i)
        m->memory[i] = static_cast<u8>(values() >> 7);
      m->Run(words);
    }
    CHECK(got.SameAs(expected));
    faults += expected.host.faults.size();
  }
  CHECK(faults > 100);
}
}

int main()
{
  struct sigaction action = {};
  action.sa_sigaction = HostFaultHandler;
  action.sa_flags = SA_SIGINFO | SA_NODEFER | SA_ONSTACK;
  sigemptyset(&action.sa_mask);
  sigaction(SIGSEGV, &action, nullptr);
  sigaction(SIGBUS, &action, nullptr);
  const PowerPC::CoreType cores[]={PowerPC::CoreType::Interpreter,PowerPC::CoreType::CachedInterpreter,
#if defined(_M_X86_64) || defined(_M_ARM_64)
                                   PowerPC::CoreType::JIT,
#endif
  };
  for(auto core:cores){TestOff(core);TestIntegerAndFormatting(core);TestMemoryAndControl(core);TestFloating(core);TestQemu7400Smoke(core);TestReviewCases(core);TestVectorFloatModeAndNaNs(core);TestVectorFloatModeRestoration(core);TestLiveFPRsAcrossNativeVector(core);TestVectorFaults(core);TestVectorEndAddressFaults(core);
    TestAddressRegistersOfPermuteLoads(core);TestFaultAfterChangedAddress(core);
    TestCompareResultInNextBlock(core);TestMixedPrograms(core);}
  return failures?1:0;
}
