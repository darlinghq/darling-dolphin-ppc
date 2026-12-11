// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/CPUContext.h"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include <sys/mman.h>

#include "Common/MsgHandler.h"
#include "Core/PowerPC/CachedInterpreter/CachedInterpreter.h"
#ifdef _M_ARM_64
#include "Core/PowerPC/JitArm64/Jit.h"
#elif defined(_M_X86_64)
#include "Core/PowerPC/Jit64/Jit.h"
#endif

namespace PowerPC
{
namespace
{
// Whether the host will give a translating core its code space. The cores abort inside the common
// allocation code when a mapping fails, so the address space is probed first with a mapping that
// is at least as large as every region a core asks for (the near code, far code, routines and
// constants together stay below 1.5 times the code size plus a few MiB). A host that has none to
// spare (a low address space limit, or a policy that forbids executable memory) runs the
// interpreter instead of ending the guest.
bool CodeSpaceAvailable(size_t code_size)
{
  const size_t size = code_size + code_size / 2 + 8 * 1024 * 1024;
  void* const probe = mmap(nullptr, size, PROT_READ | PROT_WRITE | PROT_EXEC,
                           MAP_ANONYMOUS | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
  if (probe == MAP_FAILED)
    return false;
  munmap(probe, size);
  return true;
}

std::atomic<u32> g_default_interpreted_hits{JitBase::DEFAULT_INTERPRETED_HITS};

void ReportFallback(const char* what)
{
  std::fprintf(stderr, "CPUContext: the %s failed to start, running the interpreter\n", what);
}
}  // namespace

CPUContext::CPUContext(uintptr_t mmu_base, CoreType core, size_t code_size)
    : m_mmu(mmu_base, m_ppc_state), m_interpreter(m_ppc_state, m_mmu), m_core(core)
{
  // A panic alert means the core's own invariants broke (for example, no executable memory), and
  // guest code must not go on running after it. Contexts are made on many threads.
  static std::once_flag abort_on_panic;
  std::call_once(abort_on_panic, [] { Common::SetAbortOnPanicAlert(true); });
  m_ppc_state.msr.PR = 1;
  m_ppc_state.msr.FP = 1;
  m_ppc_state.mem_ptr = m_mmu.HostAddress(0);

  switch (core)
  {
  case CoreType::Interpreter:
    break;
  case CoreType::CachedInterpreter:
    if (CodeSpaceAvailable(code_size))
      m_jit_core = std::make_unique<CachedInterpreter>(*this, code_size);
    if (!m_jit_core || !m_jit_core->Init())
    {
      m_jit_core.reset();
      m_core = CoreType::Interpreter;
      ReportFallback("cached interpreter");
    }
    break;
  case CoreType::JIT:
#if defined(_M_ARM_64) || defined(_M_X86_64)
    if (CodeSpaceAvailable(code_size))
    {
#ifdef _M_ARM_64
      m_jit_core = std::make_unique<JitArm64>(*this, code_size);
#else
      m_jit_core = std::make_unique<Jit64>(*this, code_size);
#endif
    }
    if (!m_jit_core || !m_jit_core->Init())
    {
      m_jit_core.reset();
      m_core = CoreType::Interpreter;
      ReportFallback("JIT");
    }
    else
    {
      // SetDefaultInterpretedHits checked it
      const bool ok = m_jit_core->SetInterpretedHits(g_default_interpreted_hits);
      assert(ok);
      static_cast<void>(ok);
    }
    break;
#else
    std::fprintf(stderr, "CPUContext: there is no JIT core for this host yet\n");
    std::abort();
#endif
  }
}

CPUContext::~CPUContext()
{
  if (m_jit_core)
    m_jit_core->Shutdown();
}

RunEnd CPUContext::Run(Host& host, int max_instructions)
{
  if (m_jit_core)
    return m_jit_core->Run(host, max_instructions);
  return m_interpreter.Run(host, max_instructions);
}

void CPUContext::SingleStep()
{
  if (m_jit_core)
    m_jit_core->SingleStep();
  else
    m_interpreter.SingleStep();
}

void CPUContext::InvalidateCode(u32 address, u32 length)
{
  if (m_jit_core)
    m_jit_core->InvalidateCode(address, length);
}

bool CPUContext::SetDefaultInterpretedHits(u32 hits)
{
  if (hits > JitBase::MAX_INTERPRETED_HITS)
    return false;
  g_default_interpreted_hits = hits;
  return true;
}

bool CPUContext::SetInterpretedHits(u32 hits)
{
  if (hits > JitBase::MAX_INTERPRETED_HITS)
    return false;
  // The cached interpreter never runs RunCold, and a branch filter would keep its blocks short
  if (m_core == CoreType::JIT && m_jit_core)
    return m_jit_core->SetInterpretedHits(hits);
  return true;
}

u32 CPUContext::GetInterpretedHits() const
{
  return m_jit_core ? m_jit_core->GetInterpretedHits() : 0;
}

size_t CPUContext::GetBlockCount() const
{
  return m_jit_core ? m_jit_core->GetBlockCache()->GetBlockCount() : 0;
}

TranslationCounts CPUContext::GetTranslationCounts() const
{
  return m_jit_core ? m_jit_core->GetTranslationCounts() : TranslationCounts{};
}

std::vector<std::pair<std::string_view, size_t>> CPUContext::GetFreeCodeBytes() const
{
  std::vector<std::pair<std::string_view, size_t>> regions;
  if (m_jit_core)
  {
    for (const auto& [name, stats] : m_jit_core->GetMemoryStats())
      regions.emplace_back(name, stats.first);
  }
  return regions;
}

void CPUContext::ClearCache()
{
  if (m_jit_core)
    m_jit_core->ClearCache();
}
}  // namespace PowerPC
