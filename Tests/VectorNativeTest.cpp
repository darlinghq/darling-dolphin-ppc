// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <ranges>
#include <sstream>
#include <string>
#include <vector>

#include "Core/PowerPC/CPUContext.h"
#include "Core/PowerPC/Host.h"
#include "Core/PowerPC/MMU.h"

namespace
{
constexpr u32 CODE = 0x1000;
constexpr u32 SC = 0x44000002;

class Host final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState&, u32) override { context->Stop(); }
  void Exception(PowerPC::PowerPCState& state) override
  {
    state.Exceptions = 0;
    state.npc = state.pc + 4;
    context->Stop();
  }
  u64 TimeBase() override { return 0; }
  PowerPC::CPUContext* context{};
};
}  // namespace

int main(int argc, char** argv)
{
  if (argc != 2)
    return 2;

  std::ifstream table(argv[1]);
  if (!table)
    return 2;

  struct Row
  {
    std::string name;
    u32 word;
  };
  std::vector<Row> rows;
  std::string line;
  while (std::getline(table, line))
  {
    if (line.empty() || line[0] == '#')
      continue;
    std::istringstream input(line);
    std::string word;
    Row row;
    if (!(input >> row.name >> word))
      return 2;
    row.word = static_cast<u32>(std::stoul(word, nullptr, 16));
    rows.push_back(row);
  }
  if (rows.size() != 159)
  {
    std::printf("parsed %zu descriptors, expected 159\n", rows.size());
    return 1;
  }

  std::vector<u8> memory(0x10000);
  PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory.data()), PowerPC::CoreType::JIT,
                              PowerPC::CPUContext::DEFAULT_CODE_SIZE, true);
  if (!context.SetInterpretedHits(0))
    return 2;
  Host host;
  host.context = &context;
  context.SetHost(&host);
  auto& state = context.GetPPCState();
  auto& mmu = context.GetMMU();
  state.gpr[5] = 0x8000;
  state.gpr[6] = 0;

  std::vector<std::string> fell_back;
  for (size_t i = 0; i < rows.size(); ++i)
  {
    const u32 pc = CODE + static_cast<u32>(i) * 8;
    mmu.Write<u32>(rows[i].word, pc);
    mmu.Write<u32>(SC, pc + 4);
    state.pc = pc;
    const u64 before = context.GetVectorFallbackCount();
    context.Run(host, 8);
    if (context.GetVectorFallbackCount() != before)
      fell_back.push_back(rows[i].name);
  }

  std::printf("159 descriptors compiled; %zu fell back", fell_back.size());
  for (const std::string& name : fell_back)
    std::printf(" %s", name.c_str());
  std::printf("\n");

  const std::vector<std::string> allowed = {"vrefp", "vrsqrtefp", "vexptefp", "vlogefp"};
  for (const std::string& name : fell_back)
    if (std::ranges::find(allowed, name) == allowed.end())
      return 1;
  return fell_back.size() <= allowed.size() ? 0 : 1;
}
