// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "Core/PowerPC/CPUContext.h"
#include "Core/PowerPC/Host.h"
#include "Core/PowerPC/MMU.h"

namespace
{
constexpr u32 CODE = 0x1000;
constexpr size_t MEMORY_SIZE = 0x20000;

class Host final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState&, u32) override { context->Stop(); }
  void Exception(PowerPC::PowerPCState& state) override
  {
    std::fprintf(stderr, "guest exception %08x at %08x\n", state.Exceptions, state.pc);
    failed = true;
    context->Stop();
  }
  u64 TimeBase() override { return 0; }
  PowerPC::CPUContext* context{};
  bool failed{};
};

struct Kernel
{
  const char* name;
  const char* scalar;
  const char* vector;
  u32 output;
  size_t output_size;
};

constexpr std::array kernels = {
    Kernel{"memcpy", "scalar_memcpy", "vector_memcpy", 0x6000, 4096},
    Kernel{"saxpy", "scalar_saxpy", "vector_saxpy", 0x6000, 4096},
    Kernel{"blend", "scalar_blend", "vector_blend", 0xc000, 4096},
    Kernel{"strlen", "scalar_strlen", "vector_strlen", 0, 0},
    Kernel{"matrix", "scalar_matrix", "vector_matrix", 0x8000, 16384},
    Kernel{"permute", "scalar_permute", "vector_permute", 0x6000, 4096},
};

void Initialize(PowerPC::MMU& mmu, const Kernel& kernel)
{
  std::memset(mmu.HostAddress(0x3000), 0, 0xa000);
  if (std::string_view(kernel.name) == "saxpy")
  {
    mmu.Write<u32>(std::bit_cast<u32>(1.5f), 0x3200);
    for (u32 i = 0; i < 1024; ++i)
    {
      mmu.Write<u32>(std::bit_cast<u32>(float(i % 29) * 0.25f), 0x4000 + i * 4);
      mmu.Write<u32>(std::bit_cast<u32>(float(i % 17) * 0.5f), 0x6000 + i * 4);
    }
  }
  else if (std::string_view(kernel.name) == "blend")
  {
    mmu.Write<u16>(1, 0x3100);
    for (u32 i = 0; i < 4096; ++i)
    {
      mmu.Write<u16>(static_cast<u16>((i * 13) & 255), 0x4000 + i * 2);
      mmu.Write<u16>(static_cast<u16>((i * 7) & 255), 0x8000 + i * 2);
    }
  }
  else if (std::string_view(kernel.name) == "matrix")
  {
    for (u32 i = 0; i < 16; ++i)
      mmu.Write<u32>(std::bit_cast<u32>(float((i % 5) + 1) * 0.125f), 0x3000 + i * 4);
    for (u32 i = 0; i < 4096; ++i)
      mmu.Write<u32>(
          std::bit_cast<u32>(float(static_cast<int>(i % 31) - 15) * 0.0625f),
          0x4000 + i * 4);
  }
  else
  {
    for (u32 i = 0; i < 0x5000; ++i)
      *mmu.HostAddress(0x4000 + i) = static_cast<u8>((i * 37 + 1) | 1);
  }
}

double Median(std::array<double, 3> values)
{
  std::ranges::sort(values);
  return values[1];
}
}  // namespace

int main(int argc, char** argv)
{
  if (argc < 3 || argc > 5)
  {
    std::fprintf(stderr,
                 "usage: %s vector-kernels.bin vector-kernels.map [repetitions] [kernel]\n",
                 argv[0]);
    return 2;
  }
  const int repetitions = argc >= 4 ? std::max(1, std::atoi(argv[3])) : 100;
  const std::string_view selected_kernel = argc == 5 ? argv[4] : "";
  std::ifstream binary_file(argv[1], std::ios::binary | std::ios::ate);
  if (!binary_file)
    return 2;
  const size_t binary_size = static_cast<size_t>(binary_file.tellg());
  if (binary_size == 0 || binary_size % 4 != 0 || CODE + binary_size >= 0x3000)
    return 2;
  std::vector<u8> binary(binary_size);
  binary_file.seekg(0);
  binary_file.read(reinterpret_cast<char*>(binary.data()), binary.size());

  std::map<std::string, u32> symbols;
  std::ifstream map_file(argv[2]);
  for (std::string name, offset; map_file >> name >> offset;)
    symbols.emplace(name, static_cast<u32>(std::stoul(offset, nullptr, 16)));

  std::vector<u8> memory(MEMORY_SIZE);
#ifdef VECTOR_BENCH_NO_ALTIVEC
  PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory.data()), PowerPC::CoreType::JIT,
                              PowerPC::CPUContext::DEFAULT_CODE_SIZE);
#else
  PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory.data()), PowerPC::CoreType::JIT,
                              PowerPC::CPUContext::DEFAULT_CODE_SIZE, true);
#endif
  Host host;
  host.context = &context;
  context.SetHost(&host);
  if (!context.SetInterpretedHits(0))
    return 2;
  auto& state = context.GetPPCState();
  auto& mmu = context.GetMMU();
  for (size_t offset = 0; offset < binary.size(); offset += 4)
  {
    const u32 word = u32(binary[offset]) << 24 | u32(binary[offset + 1]) << 16 |
                     u32(binary[offset + 2]) << 8 | binary[offset + 3];
    mmu.Write<u32>(word, CODE + static_cast<u32>(offset));
  }

  const auto run_one = [&](u32 entry, int runs) {
    state.gpr[12] = static_cast<u32>(runs);
    state.pc = entry;
    context.Run(host, 1000000000);
  };
  const auto sample = [&](const Kernel& kernel, u32 entry) {
    Initialize(mmu, kernel);
    const auto start = std::chrono::steady_clock::now();
    run_one(entry, repetitions);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return std::chrono::duration<double, std::nano>(elapsed).count() / repetitions;
  };

  std::printf("kernel scalar_min_ns scalar_median_ns vector_min_ns vector_median_ns\n");
  for (const Kernel& kernel : kernels)
  {
    if (!selected_kernel.empty() && selected_kernel != kernel.name)
      continue;
    const auto scalar_it = symbols.find(kernel.scalar);
    const auto vector_it = symbols.find(kernel.vector);
    if (scalar_it == symbols.end() || vector_it == symbols.end())
      return 2;
    const u32 scalar_entry = CODE + scalar_it->second;
    const u32 vector_entry = CODE + vector_it->second;

    Initialize(mmu, kernel);
    run_one(scalar_entry, 1);
    std::vector<u8> expected(kernel.output_size);
    if (kernel.output_size != 0)
      std::memcpy(expected.data(), mmu.HostAddress(kernel.output), kernel.output_size);
#ifndef VECTOR_BENCH_NO_ALTIVEC
    Initialize(mmu, kernel);
    run_one(vector_entry, 1);
    if (kernel.output_size != 0 &&
        std::memcmp(expected.data(), mmu.HostAddress(kernel.output), kernel.output_size) != 0)
    {
      std::fprintf(stderr, "%s scalar/vector output mismatch\n", kernel.name);
      return 1;
    }
#endif

    std::array<double, 3> scalar{};
    std::array<double, 3> vector{};
    for (size_t round = 0; round < 3; ++round)
    {
      if ((round & 1) == 0)
      {
        scalar[round] = sample(kernel, scalar_entry);
#ifndef VECTOR_BENCH_NO_ALTIVEC
        vector[round] = sample(kernel, vector_entry);
#endif
      }
      else
      {
#ifndef VECTOR_BENCH_NO_ALTIVEC
        vector[round] = sample(kernel, vector_entry);
#endif
        scalar[round] = sample(kernel, scalar_entry);
      }
    }
    std::printf("%s %.1f %.1f %.1f %.1f\n", kernel.name,
                *std::ranges::min_element(scalar), Median(scalar),
                *std::ranges::min_element(vector), Median(vector));
  }
  return host.failed ? 1 : 0;
}
