// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string_view>
#include <vector>

#include "Core/PowerPC/CPUContext.h"
#include "Core/PowerPC/Host.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"

namespace
{
constexpr u32 SC = 0x44000002;
constexpr u32 CODE = 0x1000;
constexpr u32 DATA = 0x4000;
constexpr size_t CASE_SIZE = 64;

class Host final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState&, u32) override { context->Stop(); }
  void Exception(PowerPC::PowerPCState& state) override
  {
    exception = state.Exceptions;
    state.Exceptions = 0;
    state.npc = state.pc + 4;
    context->Stop();
  }
  u64 TimeBase() override { return 0; }
  PowerPC::CPUContext* context{};
  u32 exception{};
};

void PutBE32(std::FILE* output, u32 value)
{
  const std::array<u8, 4> bytes = {static_cast<u8>(value >> 24), static_cast<u8>(value >> 16),
                                   static_cast<u8>(value >> 8), static_cast<u8>(value)};
  std::fwrite(bytes.data(), 1, bytes.size(), output);
}
}  // namespace

int main(int argc, char** argv)
{
  if (argc != 6)
  {
    std::fprintf(stderr, "usage: %s CORE WORD DEST CASES OUTPUT\n", argv[0]);
    return 2;
  }
  PowerPC::CoreType core;
  const std::string_view core_name = argv[1];
  if (core_name == "interpreter")
    core = PowerPC::CoreType::Interpreter;
  else if (core_name == "cached")
    core = PowerPC::CoreType::CachedInterpreter;
  else if (core_name == "jit")
    core = PowerPC::CoreType::JIT;
  else
    return 2;

  u32 word = 0, dest = 0;
  const std::string_view word_text = argv[2], dest_text = argv[3];
  if (std::from_chars(word_text.data(), word_text.data() + word_text.size(), word, 16).ec !=
          std::errc{} ||
      std::from_chars(dest_text.data(), dest_text.data() + dest_text.size(), dest).ec != std::errc{} ||
      dest >= 32)
    return 2;

  std::ifstream input(argv[4], std::ios::binary | std::ios::ate);
  if (!input)
    return 2;
  const auto length = input.tellg();
  if (length <= 0 || static_cast<size_t>(length) % CASE_SIZE != 0)
    return 2;
  std::vector<u8> cases(static_cast<size_t>(length));
  input.seekg(0);
  input.read(reinterpret_cast<char*>(cases.data()), length);
  std::FILE* const output = std::fopen(argv[5], "wb");
  if (!output)
    return 2;

  std::vector<u8> memory(0x10000);
  PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory.data()), core,
                              PowerPC::CPUContext::DEFAULT_CODE_SIZE, true);
  auto& state = context.GetPPCState();
  auto& mmu = context.GetMMU();
  Host host;
  host.context = &context;
  context.SetHost(&host);
  if (!context.SetInterpretedHits(0))
    return 2;
  mmu.Write<u32>(word, CODE);
  mmu.Write<u32>(SC, CODE + 4);

  for (size_t offset = 0, number = 0; offset < cases.size(); offset += CASE_SIZE, ++number)
  {
    const u8* const test = cases.data() + offset;
    for (size_t reg = 0; reg < 4; ++reg)
      for (size_t byte = 0; byte < 16; ++byte)
        state.vr[reg + 1].Set<u8>(byte, test[reg * 16 + byte]);
    std::memcpy(memory.data() + DATA, test, 16);
    state.gpr[5] = DATA;
    state.gpr[6] = static_cast<u32>(number & 15);
    state.vscr = (number & 1 ? 0x00010000 : 0) | (number & 2 ? 1 : 0);
    state.cr.Set(0);
    state.Exceptions = 0;
    host.exception = 0;
    state.pc = CODE;
    context.Run(host, 20);

    for (size_t byte = 0; byte < 16; ++byte)
    {
      const u8 value = state.vr[dest].Get<u8>(byte);
      std::fwrite(&value, 1, 1, output);
    }
    const std::array<u8, 12> zero{};
    std::fwrite(zero.data(), 1, zero.size(), output);
    PutBE32(output, state.vscr);
    PutBE32(output, state.cr.GetField(6) << 4);
    std::fwrite(memory.data() + DATA, 1, 16, output);
    PutBE32(output, host.exception);
    std::fwrite(zero.data(), 1, 8, output);
  }
  std::fclose(output);
  return 0;
}
