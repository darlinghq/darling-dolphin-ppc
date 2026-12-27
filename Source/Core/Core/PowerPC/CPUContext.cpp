// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/CPUContext.h"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <cstring>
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
// interpreter instead of ending the guest. When the mapping fails, `error` is the errno of mmap and
// `requested` the size that was asked for.
bool CodeSpaceAvailable(size_t code_size, int* error, size_t* requested)
{
  const size_t size = code_size + code_size / 2 + 8 * 1024 * 1024;
  *requested = size;
  void* const probe = mmap(nullptr, size, PROT_READ | PROT_WRITE | PROT_EXEC,
                           MAP_ANONYMOUS | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
  if (probe == MAP_FAILED)
  {
    *error = errno;
    return false;
  }
  munmap(probe, size);
  return true;
}

std::atomic<u32> g_default_interpreted_hits{JitBase::DEFAULT_INTERPRETED_HITS};

// The interpreter runs the guest about ten times slower than the translating core, so a fallback is
// said plainly, with what is known of the reason: the errno of the failed mapping and the size asked
// for, or that the core itself did not start. Dolphin's log (Common::Log) goes to the same stream,
// and the host process (mldr) has no other log of its own.
void ReportFallback(const char* what, bool mapping_failed, int error, size_t requested, size_t code_size)
{
  if (mapping_failed)
  {
    std::fprintf(stderr,
                 "CPUContext: the %s failed to start, running the interpreter (about ten times "
                 "slower): the executable code space of %zu bytes could not be mapped: %s (errno %d)\n",
                 what, requested, std::strerror(error), error);
  }
  else
  {
    std::fprintf(stderr,
                 "CPUContext: the %s failed to start, running the interpreter (about ten times "
                 "slower): the core did not initialise with a code size of %zu bytes\n",
                 what, code_size);
  }
}
}  // namespace

CPUContext::CPUContext(uintptr_t mmu_base, CoreType core, size_t code_size, bool enable_altivec)
    : m_mmu(mmu_base, m_ppc_state), m_interpreter(m_ppc_state, m_mmu), m_core(core)
{
  // A panic alert means the core's own invariants broke (for example, no executable memory), and
  // guest code must not go on running after it. Contexts are made on many threads.
  static std::once_flag abort_on_panic;
  std::call_once(abort_on_panic, [] { Common::SetAbortOnPanicAlert(true); });
  m_ppc_state.msr.PR = 1;
  m_ppc_state.msr.FP = 1;
  m_ppc_state.msr.VEC = enable_altivec;
  m_ppc_state.has_altivec = enable_altivec;
  m_ppc_state.mem_ptr = m_mmu.HostAddress(0);

  switch (core)
  {
  case CoreType::Interpreter:
    break;
  case CoreType::CachedInterpreter:
  {
    int error = 0;
    size_t requested = 0;
    const bool space = CodeSpaceAvailable(code_size, &error, &requested);
    if (space)
      m_jit_core = std::make_unique<CachedInterpreter>(*this, code_size);
    if (!m_jit_core || !m_jit_core->Init())
    {
      m_jit_core.reset();
      m_core = CoreType::Interpreter;
      ReportFallback("cached interpreter", !space, error, requested, code_size);
    }
    break;
  }
  case CoreType::JIT:
#if defined(_M_ARM_64) || defined(_M_X86_64)
  {
    int error = 0;
    size_t requested = 0;
    const bool space = CodeSpaceAvailable(code_size, &error, &requested);
    if (space)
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
      ReportFallback("JIT", !space, error, requested, code_size);
    }
    else
    {
      // SetDefaultInterpretedHits checked it
      const bool ok = m_jit_core->SetInterpretedHits(g_default_interpreted_hits);
      assert(ok);
      static_cast<void>(ok);
    }
    break;
  }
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

u64 CPUContext::GetVectorFallbackCount() const
{
  return m_jit_core ? m_jit_core->GetVectorFallbackCount() : 0;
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
