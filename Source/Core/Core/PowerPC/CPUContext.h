// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include "Common/CommonTypes.h"
#include "Core/PowerPC/CodeProtection.h"
#include "Core/PowerPC/CoreType.h"
#include "Core/PowerPC/Interpreter/Interpreter.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"
#include "Core/PowerPC/RunFrame.h"

class JitBase;

namespace PowerPC
{
class Host;

// One guest thread's CPU: its registers, its view of the guest's memory and the core that runs
// them. The parts point at each other, so a context never moves or copies. It is not a singleton: a
// process has one for each guest thread, and tests make as many as they need.
class CPUContext
{
public:
  // The code space of a translating core. A context that fills it clears it and translates on.
  static constexpr size_t DEFAULT_CODE_SIZE = 64 * 1024 * 1024;

  // `mmu_base` is the host address of guest address 0. The state starts in user mode, with the
  // floating-point unit available. The caller keeps at least one host page after mmu_base + 2^32
  // inaccessible, for the JIT's accesses that straddle the top of the guest's memory (MMU.h).
  // `core` runs the guest's code in Run; the JIT is not built yet.
  // `code_size` is the code space of a translating core: the near code space for Jit64, and for
  // JitArm64 all four regions (two near and two far, split 3:5), so a block's near code must fit
  // in 3/16 of it and its far code in 5/16 of it (the interpreter has none).
  explicit CPUContext(uintptr_t mmu_base, CoreType core = CoreType::Interpreter,
                      size_t code_size = DEFAULT_CODE_SIZE, bool enable_altivec = false);
  CPUContext(const CPUContext&) = delete;
  CPUContext& operator=(const CPUContext&) = delete;
  ~CPUContext();

  PowerPCState& GetPPCState() { return m_ppc_state; }
  MMU& GetMMU() { return m_mmu; }
  Interpreter& GetInterpreter() { return m_interpreter; }
  CoreType GetCoreType() const { return m_core; }

  // Runs guest code on the context's core until Stop() or, if `max_instructions` is above 0, until
  // that many have run (see RunFrame for how a block-based core counts). A host callback may call
  // Run again on this context; Stop() stops only the innermost run.
  RunEnd Run(Host& host, int max_instructions = 0);
  RunEnd Run(int max_instructions = 0) { return Run(GetHost(), max_instructions); }
  void Stop() { m_interpreter.Stop(); }
  // One instruction on the interpreter, one block on a cached core, outside a run
  void SingleStep();

  // Drops every translated block, or those of [address, address + length), at any depth of nested
  // runs. The interpreter has none. The part of the range past 4 GiB is ignored, so the last page
  // can be dropped, and (0, 0xffffffff) covers every instruction.
  // SystemCall and Exception are called from the run loop, so either may call both. TimeBase and
  // InvalidateInstructionCache run inside a block: ClearCache aborts there, and InvalidateCode is
  // allowed because it only poisons the entry of a block.
  void ClearCache();
  // InvalidateCode drops the blocks of this context at once and queues the range for the process's
  // other contexts, which drop them when they next poll (a block boundary). Call it on the context's
  // own thread, after the new code is written. For a page that becomes writable, call ProtectCode
  // first: a context that drained the range at once would otherwise translate the page unverified.
  void InvalidateCode(u32 address, u32 length);
  // How many times a JIT interprets a block's start before it translates the block (a start entered
  // without a block counts as a hit; invalidating its code starts the count again). 0 translates at
  // once. Cores that do not translate on demand, and the interpreter, ignore it. A setting above
  // JitBase::MAX_INTERPRETED_HITS would never translate: false, and nothing changes.
  [[nodiscard]] bool SetInterpretedHits(u32 hits);
  // What SetInterpretedHits set on a core that uses it, 0 otherwise
  u32 GetInterpretedHits() const;
  // Vector instructions which this context's JIT compiled as interpreter calls.
  u64 GetVectorFallbackCount() const;
  // The setting of the contexts made from now on (3 until set); refuses what SetInterpretedHits does
  [[nodiscard]] static bool SetDefaultInterpretedHits(u32 hits);
  // The blocks that a block-based core holds, 0 on the interpreter
  size_t GetBlockCount() const;

  // What the core has translated so far, and how much of it verifies its code (CodeProtection.h);
  // all 0 for the interpreter
  TranslationCounts GetTranslationCounts() const;

  // The free bytes of each code region of the core, by name; empty for the interpreter
  std::vector<std::pair<std::string_view, size_t>> GetFreeCodeBytes() const;

  // The host that system calls and exceptions go to; a nested run may use another (see
  // Interpreter::Run).
  void SetHost(Host* host) { m_interpreter.SetHost(host); }
  Host& GetHost() const { return m_interpreter.GetHost(); }

private:
  PowerPCState m_ppc_state;
  MMU m_mmu;
  Interpreter m_interpreter;
  CoreType m_core;
  // The block-based core, if the context has one
  std::unique_ptr<JitBase> m_jit_core;
};
}  // namespace PowerPC
