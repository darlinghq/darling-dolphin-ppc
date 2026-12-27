// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

// Times a few fixed PowerPC kernels on each core and prints one table: guest instructions, wall time
// (best of RUNS), millions of guest instructions per second, the speedup over the interpreter, and
// the blocks the core translated. A block-based core runs each kernel in two modes: its code page
// reported read-only to ProtectCode (the blocks need no verification) and not reported (every block
// verifies its code at entry); the interpreter ignores the report and has one row. The instruction
// counts are the same on every host: each kernel's count is a formula of its iteration count, and
// the interpreter's budget checks it, and the other cores must end in the interpreter's state, before
// anything is timed. Timings under qemu are not meaningful.
//
//   dolphin-ppc-bench [--iterations N] [--core interpreter|cached|jit] [--kernel NAME]
//
// A build with a JIT core defines DOLPHIN_PPC_BENCH_JIT, which adds it to the default cores.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

#include "Common/CommonTypes.h"
#include "Core/PowerPC/CPUContext.h"
#include "Core/PowerPC/CodeProtection.h"
#include "Core/PowerPC/CoreType.h"
#include "Core/PowerPC/Host.h"
#include "Core/PowerPC/PowerPC.h"
#include "PPCEncoding.h"

namespace
{
constexpr int RUNS = 5;
constexpr u32 MEMORY_SIZE = 0x10000;
constexpr u32 CODE = 0x1000;
constexpr u32 FUNCTION = CODE + 0x1000;  // a page of its own, so it can be reported writable
constexpr u32 FP_DATA = 0x3000;
constexpr u32 LOCK = 0x3100;
constexpr u32 SRC = 0x4000;
constexpr u32 DST = 0x6000;
constexpr u32 COPY_WORDS = 1024;

// A kernel's code starts at CODE, the sc at index `stop` ends the run, and `instructions(n)` is what
// the guest runs for the iteration count n in r3 (the sc is not counted). `iterations` turns the
// table's --iterations into the kernel's own count: a pass of the copy loop is COPY_WORDS iterations.
struct Kernel
{
  const char* name;
  std::vector<u32> code;
  size_t stop;
  u64 (*instructions)(u64 n);
  u64 (*iterations)(u64 n);
  // Words outside the kernel's loop: the function the call and icbi loops run, at FUNCTION
  std::vector<u32> function;
  // The function page is reported writable, which makes the blocks that run it verify their code
  bool function_writable = true;
  bool altivec = false;
};

constexpr u32 VX(u32 op, u32 vd, u32 va, u32 vb)
{
  return (4u << 26) | (vd << 21) | (va << 16) | (vb << 11) | op;
}
constexpr u32 VA(u32 op, u32 vd, u32 va, u32 vb, u32 vc)
{
  return (4u << 26) | (vd << 21) | (va << 16) | (vb << 11) | (vc << 6) | op;
}
constexpr u32 XV(u32 op, u32 vd, u32 ra, u32 rb)
{
  return (31u << 26) | (vd << 21) | (ra << 16) | (rb << 11) | (op << 1);
}

Kernel VectorMemcpyLoop()
{
  return {"vmemcpy", {mtspr(SPR_CTR, 3), li(5, SRC), li(6, DST), XV(103, 1, 0, 5),
                       XV(231, 1, 0, 6), bdnz(-8), SC},
          6, [](u64 n) { return 3 + 3 * n; }, [](u64 n) { return n; }, {}, true, true};
}

Kernel VectorSaxpyLoop()
{
  return {"vsaxpy", {mtspr(SPR_CTR, 3), VA(46, 1, 1, 2, 3), bdnz(-4), SC}, 3,
          [](u64 n) { return 1 + 2 * n; }, [](u64 n) { return n; }, {}, true, true};
}

Kernel VectorBlendLoop()
{
  return {"vblend", {mtspr(SPR_CTR, 3), VA(42, 1, 1, 2, 3), bdnz(-4), SC}, 3,
          [](u64 n) { return 1 + 2 * n; }, [](u64 n) { return n; }, {}, true, true};
}

Kernel VectorStrlenLoop()
{
  return {"vstrlen", {mtspr(SPR_CTR, 3), VX(6 | 0x400, 4, 1, 2), bdnz(-4), SC}, 3,
          [](u64 n) { return 1 + 2 * n; }, [](u64 n) { return n; }, {}, true, true};
}

Kernel ScalarMemcpyLoop()
{
  return {"smemcpy", {mtspr(SPR_CTR, 3), li(5, SRC), li(6, DST), lwz(7, 0, 5), stw(7, 0, 6),
                       bdnz(-8), SC},
          6, [](u64 n) { return 3 + 3 * n; }, [](u64 n) { return n; }};
}

Kernel ScalarSaxpyLoop()
{
  return {"ssaxpy", {mtspr(SPR_CTR, 3), li(4, FP_DATA), lfd(1, 0, 4), lfd(2, 8, 4),
                      lfd(3, 16, 4), fmadds(1, 1, 2, 3), bdnz(-4), SC},
          7, [](u64 n) { return 5 + 2 * n; }, [](u64 n) { return n; }};
}

Kernel ScalarBlendLoop()
{
  return {"sblend", {mtspr(SPR_CTR, 3), li(4, 0x5555), li(5, 0x3333), li(6, 0x0f0f),
                      X(28, 7, 4, 6), X(60, 8, 5, 6), X(444, 7, 7, 8), bdnz(-12), SC},
          8, [](u64 n) { return 4 + 4 * n; }, [](u64 n) { return n; }};
}

Kernel ScalarStrlenLoop()
{
  return {"sstrlen", {mtspr(SPR_CTR, 3), li(4, 0x55), li(5, 0x55), cmpw(6, 4, 5), bdnz(-4), SC},
          5, [](u64 n) { return 3 + 2 * n; }, [](u64 n) { return n; }};
}

// sum, rotate, compare, branch: 5 instructions per iteration
Kernel IntegerLoop()
{
  return {"int",
          {mtspr(SPR_CTR, 3), li(4, 0), li(5, 1), add(4, 4, 5), rlwinm(5, 4, 5, 0, 31),
           addi(6, 6, 1), cmpw(0, 4, 6), bdnz(-16), SC},
          8,
          [](u64 n) { return 3 + 5 * n; },
          [](u64 n) { return n; },
          {}};
}

// copies COPY_WORDS words per pass with a load and store that update their pointers
Kernel CopyLoop()
{
  return {"copy",
          {li(5, SRC - 4), li(6, DST - 4), li(7, COPY_WORDS), mtspr(SPR_CTR, 7), lwzu(8, 4, 5),
           stwu(8, 4, 6), bdnz(-8), addi(3, 3, -1), cmpwi(0, 3, 0), bne(-36), SC},
          10,
          [](u64 n) { return n * (4 + 3 * COPY_WORDS + 3); },
          [](u64 n) { return std::max<u64>(1, n / COPY_WORDS); },
          {}};
}

// bl to a two-instruction function and back: 4 instructions per iteration
Kernel CallLoop()
{
  return {"call",
          {mtspr(SPR_CTR, 3), bl(12), bdnz(-4), SC, addi(4, 4, 1), BLR},
          3,
          [](u64 n) { return 1 + 4 * n; },
          [](u64 n) { return n; },
          {}};
}

// rewrites the first word of a function (with the same word), icbis it and calls it, which makes a
// cached core translate it again: 7 instructions per iteration
Kernel IcbiLoop()
{
  const u32 function_word = li(7, 2);
  return {"icbi",
          {mtspr(SPR_CTR, 3), li(6, FUNCTION), addis(4, 0, s32(function_word >> 16)),
           addi(4, 4, s32(function_word & 0xffff)), stw(4, 0, 6), icbi(0, 6), sync(),
           bl(s32(FUNCTION - (CODE + 7 * 4))), bdnz(-16), SC},
          9,
          [](u64 n) { return 4 + 7 * n; },
          [](u64 n) { return n; },
          {function_word, BLR}};
}

// fadd, fsqrt, fadd: 4 instructions per iteration, with f1 = 2.0 and f2 = 1.0
Kernel FloatLoop()
{
  return {"fp",
          {mtspr(SPR_CTR, 3), li(4, FP_DATA), lfd(1, 0, 4), lfd(2, 8, 4), fadd(3, 3, 1),
           fsqrt(4, 3), fadd(5, 4, 2), bdnz(-12), SC},
          8,
          [](u64 n) { return 4 + 4 * n; },
          [](u64 n) { return n; },
          {}};
}

// fadds, fmuls, fmadds, fdivs, fsqrts: 6 instructions per iteration, with f1 = 2.0 and f2 = 1.0
Kernel FloatSingleLoop()
{
  return {"fps",
          {mtspr(SPR_CTR, 3), li(4, FP_DATA), lfd(1, 0, 4), lfd(2, 8, 4), fadds(3, 3, 1),
           fmuls(4, 3, 2), fmadds(5, 4, 1, 2), fdivs(6, 5, 1), fsqrts(7, 6), bdnz(-20), SC},
          10,
          [](u64 n) { return 4 + 6 * n; },
          [](u64 n) { return n; },
          {}};
}

// fcmpu and a branch on it, frsp and fctiwz of an inexact value: 5 instructions per iteration, with
// f1 = 2.0, f2 = 1.0 and f3 = 1/3
Kernel FloatConvLoop()
{
  return {"fpconv",
          {mtspr(SPR_CTR, 3), li(4, FP_DATA), lfd(1, 0, 4), lfd(2, 8, 4), lfd(3, 16, 4),
           fcmpu(0, 1, 2), beq(8), frsp(6, 3), fctiwz(7, 3), bdnz(-16), SC},
          10,
          [](u64 n) { return 5 + 5 * n; },
          [](u64 n) { return n; },
          {}};
}

// A lock taken with lwarx and stwcx. and released with a store, with an isync after the acquire
// (the idiom that decides what an isync costs): 8 instructions per iteration
Kernel IsyncLoop()
{
  return {"isync",
          {mtspr(SPR_CTR, 3), li(7, LOCK), li(5, 1), li(8, 0), lwarx(6, 0, 7), cmpwi(0, 6, 0),
           bne(-8), stwcx(5, 0, 7), bne(-16), isync(), stw(8, 0, 7), bdnz(-28), SC},
          12,
          [](u64 n) { return 4 + 8 * n; },
          [](u64 n) { return n; },
          {}};
}

// mtctr; bctrl to a two-instruction function that returns with blr, so that neither the call nor
// the return is inlined into the loop: 7 instructions per iteration
Kernel IndirectCallLoop()
{
  return {"icall",
          {li(7, FUNCTION), mtspr(SPR_CTR, 7), BCTRL, addi(3, 3, -1), cmpwi(0, 3, 0), bne(-16), SC},
          6,
          [](u64 n) { return 1 + 7 * n; },
          [](u64 n) { return n; },
          {addi(4, 4, 1), BLR},
          false};
}

// A function that calls itself RECURSION_DEPTH times and returns through blr at each level: every
// call site and every return is a different block exit, 8 * 11 + 3 instructions per call
constexpr u32 RECURSION_DEPTH = 8;
Kernel RecursionLoop()
{
  return {"recur",
          {li(1, 0x7800), ori(5, 3, 0), li(3, RECURSION_DEPTH), bl(s32(FUNCTION - (CODE + 3 * 4))),
           addi(5, 5, -1), cmpwi(0, 5, 0), bne(-16), SC},
          7,
          [](u64 n) { return 2 + n * (11 * RECURSION_DEPTH + 8); },
          [](u64 n) { return std::max<u64>(1, n / 8); },
          {cmpwi(0, 3, 0), beq(36), mfspr(0, SPR_LR), stwu(1, -16, 1), stw(0, 20, 1),
           addi(3, 3, -1), bl(-24), lwz(0, 20, 1), addi(1, 1, 16), mtspr(SPR_LR, 0), BLR},
          false};
}

// One bctrl site that cycles through four functions of a table, as a virtual call does: 9
// instructions per iteration
Kernel VtableLoop()
{
  constexpr u32 TABLE = 0x3200;
  return {"vcall",
          {li(8, TABLE), li(10, FUNCTION), stw(10, 0, 8), li(10, FUNCTION + 8), stw(10, 4, 8),
           li(10, FUNCTION + 16), stw(10, 8, 8), li(10, FUNCTION + 24), stw(10, 12, 8),
           rlwinm(9, 3, 2, 28, 29), lwzx(10, 8, 9), mtspr(SPR_CTR, 10), BCTRL, addi(3, 3, -1),
           cmpwi(0, 3, 0), bne(-24), SC},
          16,
          [](u64 n) { return 9 + 9 * n; },
          [](u64 n) { return n; },
          {addi(4, 4, 1), BLR, addi(4, 4, 2), BLR, addi(4, 4, 3), BLR, addi(4, 4, 4), BLR},
          false};
}

class BenchHost final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32) override
  {
    // Only the sc that ends the kernel
    if (ppc_state.pc != stop_pc)
    {
      std::fprintf(stderr, "bench: a kernel made a system call at 0x%x\n", ppc_state.pc);
      std::abort();
    }
    ppc_state.npc = stop_pc;
    context->Stop();
  }

  void Exception(PowerPC::PowerPCState& ppc_state) override
  {
    std::fprintf(stderr, "bench: a kernel raised exceptions 0x%x at 0x%x\n", ppc_state.Exceptions,
                 ppc_state.pc);
    std::abort();
  }

  u64 TimeBase() override { return 0; }

  PowerPC::CPUContext* context = nullptr;
  u32 stop_pc = 0;
};

// A guest memory with a kernel loaded and a context to run it on
struct Machine
{
  Machine(PowerPC::CoreType core, const Kernel& kernel)
      : memory(MEMORY_SIZE), context(reinterpret_cast<uintptr_t>(memory.data()), core,
                                     PowerPC::CPUContext::DEFAULT_CODE_SIZE, kernel.altivec),
        stop_pc(CODE + u32(kernel.stop) * 4)
  {
    host.context = &context;
    host.stop_pc = stop_pc;
    context.SetHost(&host);
    for (size_t i = 0; i < kernel.code.size(); i++)
      context.GetMMU().Write<u32>(kernel.code[i], CODE + u32(i) * 4);
    for (size_t i = 0; i < kernel.function.size(); i++)
      context.GetMMU().Write<u32>(kernel.function[i], FUNCTION + u32(i) * 4);
    for (u32 i = 0; i < COPY_WORDS; i++)
      context.GetMMU().Write<u32>(i * 0x9e3779b9u, SRC + i * 4);
    context.GetMMU().Write<u32>(0x40000000, FP_DATA);      // 2.0
    context.GetMMU().Write<u32>(0x3ff00000, FP_DATA + 8);  // 1.0
    context.GetMMU().Write<u32>(0x3fd55555, FP_DATA + 16);  // 1/3
    context.GetMMU().Write<u32>(0x55555555, FP_DATA + 20);
    context.GetPPCState().pc = CODE;
    for (size_t i = 0; i < 16; ++i)
    {
      context.GetPPCState().vr[1].Set<u8>(i, static_cast<u8>(i));
      context.GetPPCState().vr[2].Set<u8>(i, static_cast<u8>(i + 1));
      context.GetPPCState().vr[3].Set<u8>(i, 0xaa);
    }
  }

  std::vector<u8> memory;
  PowerPC::CPUContext context;
  BenchHost host;
  u32 stop_pc;
};

double Now()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] void Die(const char* message, const char* kernel)
{
  std::fprintf(stderr, "bench: %s (kernel %s)\n", message, kernel);
  std::exit(1);
}

// The interpreter counts instructions exactly, so a budget of the formula's count must end the run
// on the sc and one less must not. Two iteration counts fix a linear formula.
void CheckInstructionCount(const Kernel& kernel)
{
  for (const u64 iterations : {2, 4})
  {
    const u64 expected = kernel.instructions(iterations);
    for (const u64 budget : {expected - 1, expected})
    {
      Machine m(PowerPC::CoreType::Interpreter, kernel);
      m.context.GetPPCState().gpr[3] = u32(iterations);
      if (m.context.Run(m.host, int(budget)) != PowerPC::RunEnd::Budget)
        Die("a run ended before its budget", kernel.name);
      if ((m.context.GetPPCState().pc == m.stop_pc) != (budget == expected))
        Die("the instruction count formula is wrong", kernel.name);
    }
  }
}

// A block-based core charges each op its cycles, not 1, so its budget does not count instructions.
// Its count is checked through the result: a core that ran a different number of a kernel's
// instructions ends in a different state than the interpreter, which counts exactly.
void CheckSameResult(PowerPC::CoreType core, const Kernel& kernel)
{
  for (const u64 iterations : {2, 4})
  {
    Machine reference(PowerPC::CoreType::Interpreter, kernel);
    Machine m(core, kernel);
    for (Machine* machine : {&reference, &m})
    {
      machine->context.GetPPCState().gpr[3] = u32(iterations);
      if (machine->context.Run(machine->host) != PowerPC::RunEnd::Stop)
        Die("a run did not stop", kernel.name);
    }
    const PowerPC::PowerPCState& want = reference.context.GetPPCState();
    const PowerPC::PowerPCState& got = m.context.GetPPCState();
    if (got.pc != want.pc || std::memcmp(got.gpr, want.gpr, sizeof got.gpr) != 0 ||
        std::memcmp(got.ps, want.ps, sizeof got.ps) != 0 || got.cr.Get() != want.cr.Get() ||
        got.spr[SPR_CTR] != want.spr[SPR_CTR] || got.spr[SPR_LR] != want.spr[SPR_LR] ||
        std::memcmp(got.vr, want.vr, sizeof got.vr) != 0 || got.vscr != want.vscr)
    {
      Die("a core ends in another state than the interpreter", kernel.name);
    }
  }
}

struct Result
{
  double seconds = 0;
  PowerPC::TranslationCounts counts;
};

Result Measure(PowerPC::CoreType core, const Kernel& kernel, u64 iterations)
{
  Result best;
  best.seconds = 1e300;
  PowerPC::TranslationCounts counts;
  for (int run = 0; run < RUNS; run++)
  {
    // A fresh context each run, so the time includes translating
    Machine m(core, kernel);
    m.context.GetPPCState().gpr[3] = u32(iterations);
    const double start = Now();
    if (m.context.Run(m.host) != PowerPC::RunEnd::Stop)
      Die("a run did not stop", kernel.name);
    const double seconds = Now() - start;
    if (m.context.GetPPCState().pc != m.stop_pc)
      Die("a run stopped at the wrong place", kernel.name);
    const PowerPC::TranslationCounts now = m.context.GetTranslationCounts();
    if (run > 0 && (now.blocks != counts.blocks || now.verified_blocks != counts.verified_blocks))
      Die("the translated block counts changed between runs", kernel.name);
    counts = now;
    if (seconds < best.seconds)
      best.seconds = seconds;
  }
  best.counts = counts;
  return best;
}

const char* CoreName(PowerPC::CoreType core)
{
  switch (core)
  {
  case PowerPC::CoreType::Interpreter:
    return "interpreter";
  case PowerPC::CoreType::CachedInterpreter:
    return "cached";
  case PowerPC::CoreType::JIT:
    return "jit";
  }
  return "?";
}

// Virtual and resident KiB of the process, which one more context changes by what it reserves and
// touches
struct Footprint
{
  long vm_kb = 0;
  long rss_kb = 0;
};

Footprint ReadFootprint()
{
  long vm = 0, rss = 0;
  std::FILE* f = std::fopen("/proc/self/statm", "r");
  if (f == nullptr || std::fscanf(f, "%ld %ld", &vm, &rss) != 2)
  {
    std::fprintf(stderr, "bench: cannot read /proc/self/statm\n");
    std::exit(1);
  }
  std::fclose(f);
  const long page_kb = sysconf(_SC_PAGESIZE) / 1024;
  return {vm * page_kb, rss * page_kb};
}

// What one more thread costs on `core`, measured right after its context is built, before it runs
// anything. The first context also sets up what the process shares, so one is made first.
void PrintBookkeeping(PowerPC::CoreType core)
{
  std::vector<u8> memory(MEMORY_SIZE);
  const auto base = reinterpret_cast<uintptr_t>(memory.data());
  PowerPC::CPUContext first(base, core);
  const Footprint before = ReadFootprint();
  PowerPC::CPUContext second(base, core);
  const Footprint after = ReadFootprint();
  std::printf("%-12s virtual %8ld KiB, resident %6ld KiB per context\n", CoreName(core),
              after.vm_kb - before.vm_kb, after.rss_kb - before.rss_kb);
}

// What the guest's mmap and mprotect would have told ProtectCode: the kernel's code read-only, or
// nothing. A function on a page of its own is rewritten by the kernel, so the page is writable.
void ReportPages(const Kernel& kernel, bool read_only)
{
  PowerPC::ProtectCode(CODE, 0x1000, read_only ? PROT_READ | PROT_EXEC : PROT_NONE);
  if (!kernel.function.empty())
  {
    const int writable = kernel.function_writable ? PROT_WRITE : 0;
    PowerPC::ProtectCode(FUNCTION, 0x1000, read_only ? PROT_READ | PROT_EXEC | writable : PROT_NONE);
  }
}
}  // namespace

int main(int argc, char** argv)
{
  u64 iterations = 2000000;
  const char* only_kernel = nullptr;
  std::vector<PowerPC::CoreType> cores = {PowerPC::CoreType::Interpreter,
                                          PowerPC::CoreType::CachedInterpreter};
#ifdef DOLPHIN_PPC_BENCH_JIT
  cores.push_back(PowerPC::CoreType::JIT);
#endif
  for (int i = 1; i < argc; i++)
  {
    const bool has_value = i + 1 < argc;
    if (std::strcmp(argv[i], "--iterations") == 0 && has_value)
    {
      char* end = nullptr;
      iterations = std::strtoull(argv[++i], &end, 10);
      // r3 holds the count as a 32-bit word
      if (*end != '\0' || iterations == 0 || iterations > 0xffffffffull)
      {
        std::fprintf(stderr, "bench: --iterations must be a number from 1 to 4294967295\n");
        return 2;
      }
    }
    else if (std::strcmp(argv[i], "--kernel") == 0 && has_value)
    {
      only_kernel = argv[++i];
    }
    else if (std::strcmp(argv[i], "--core") == 0 && has_value)
    {
      const std::string name = argv[++i];
      if (name == "interpreter")
        cores = {PowerPC::CoreType::Interpreter};
      else if (name == "cached")
        cores = {PowerPC::CoreType::CachedInterpreter};
#ifdef DOLPHIN_PPC_BENCH_JIT
      else if (name == "jit")
        cores = {PowerPC::CoreType::JIT};
#endif
      else
      {
        std::fprintf(stderr, "bench: no core \"%s\" in this build\n", name.c_str());
        return 2;
      }
    }
    else
    {
      std::fprintf(stderr,
                   "usage: %s [--iterations N] [--core interpreter|cached|jit] [--kernel NAME]\n",
                   argv[0]);
      return 2;
    }
  }

  const std::vector<Kernel> kernels = {IntegerLoop(), CopyLoop(), CallLoop(),
                                       FloatLoop(),   FloatSingleLoop(), FloatConvLoop(),
                                       IcbiLoop(),    IsyncLoop(),       IndirectCallLoop(),
                                       RecursionLoop(), VtableLoop(),    VectorMemcpyLoop(),
                                       VectorSaxpyLoop(), VectorBlendLoop(), VectorStrlenLoop(),
                                       ScalarMemcpyLoop(), ScalarSaxpyLoop(), ScalarBlendLoop(),
                                       ScalarStrlenLoop()};
  std::printf("%-6s %-12s %-9s %12s %10s %9s %8s %8s %9s\n", "kernel", "core", "mode",
              "guest insns", "time ms", "MIPS", "speedup", "blocks", "verified");
  const auto is_selected = [&](const Kernel& kernel) {
    return only_kernel == nullptr || std::strcmp(kernel.name, only_kernel) == 0;
  };
  if (std::none_of(kernels.begin(), kernels.end(), is_selected))
  {
    std::fprintf(stderr, "bench: no kernel \"%s\"\n", only_kernel);
    return 2;
  }
  for (const Kernel& kernel : kernels)
  {
    if (!is_selected(kernel))
      continue;
    const u64 n = kernel.iterations(iterations);
    const u64 instructions = kernel.instructions(n);
    double interpreter_seconds = 0;
    CheckInstructionCount(kernel);
    for (const PowerPC::CoreType core : cores)
    {
      ReportPages(kernel, false);
      if (core != PowerPC::CoreType::Interpreter)
        CheckSameResult(core, kernel);
      // The interpreter ignores what ProtectCode was told, so it has one row
      const bool interpreter = core == PowerPC::CoreType::Interpreter;
      for (const bool read_only : {true, false})
      {
        if (interpreter && read_only)
          continue;
        ReportPages(kernel, read_only);
        const Result result = Measure(core, kernel, n);
        if (interpreter)
          interpreter_seconds = result.seconds;
        char speedup[16] = "-";
        if (interpreter_seconds > 0)
          std::snprintf(speedup, sizeof speedup, "%.2fx", interpreter_seconds / result.seconds);
        std::printf("%-6s %-12s %-9s %12llu %10.3f %9.1f %8s %8llu %9llu\n", kernel.name,
                    CoreName(core), interpreter ? "n/a" : read_only ? "read-only" : "verified",
                    static_cast<unsigned long long>(instructions), result.seconds * 1e3,
                    double(instructions) / result.seconds / 1e6, speedup,
                    static_cast<unsigned long long>(result.counts.blocks),
                    static_cast<unsigned long long>(result.counts.verified_blocks));
      }
    }
    ReportPages(kernel, false);
  }

  std::printf("\nbookkeeping of one more thread, as measured when its context is built "
              "(sizeof(CPUContext) = %zu bytes):\n",
              sizeof(PowerPC::CPUContext));
  for (const PowerPC::CoreType core : cores)
    PrintBookkeeping(core);
  return 0;
}
