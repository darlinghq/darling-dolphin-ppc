// Copyright 2010 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <cstddef>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "Common/BitSet.h"
#include "Common/CommonTypes.h"
#ifdef _M_X86_64
#include "Common/x64Emitter.h"
#endif
#include "Core/MachineContext.h"
#include "Core/PowerPC/CPUCoreBase.h"
#include "Core/PowerPC/CodeInvalidation.h"
#include "Core/PowerPC/CodeProtection.h"
#include "Core/PowerPC/Gekko.h"
#include "Core/PowerPC/JitCommon/ColdHits.h"
#include "Core/PowerPC/JitCommon/JitAsmCommon.h"
#include "Core/PowerPC/JitCommon/JitCache.h"
#include "Core/PowerPC/PPCAnalyst.h"
#include "Core/PowerPC/PowerPC.h"

namespace PowerPC
{
class CPUContext;
class Host;
class MMU;
struct PowerPCState;
struct RunFrame;
enum class RunEnd;
}  // namespace PowerPC

// #define JIT_LOG_GENERATED_CODE  // Enables logging of generated code
// #define JIT_LOG_GPR             // Enables logging of the PPC general purpose regs
// #define JIT_LOG_FPR             // Enables logging of the PPC floating point regs

// Use these to control the instruction selection
// #define INSTRUCTION_START FallBackToInterpreter(inst); return;
// #define INSTRUCTION_START PPCTables::CountInstruction(inst, m_ppc_state.pc);
#define INSTRUCTION_START

#define FALLBACK_IF(cond)                                                                          \
  do                                                                                               \
  {                                                                                                \
    if (cond)                                                                                      \
    {                                                                                              \
      FallBackToInterpreter(inst);                                                                 \
      return;                                                                                      \
    }                                                                                              \
  } while (0)

#define JITDISABLE(setting) FALLBACK_IF(bJITOff || setting)

class JitBase : public CPUCoreBase
{
protected:
  enum class CarryFlag
  {
    InPPCState,
    InHostCarry,
#ifdef _M_X86_64
    InHostCarryInverted,
#endif
#ifdef _M_ARM_64
    ConstantTrue,
    ConstantFalse,
#endif
  };

  static constexpr size_t SAFE_STACK_SIZE = 256 * 1024;
  static constexpr size_t MIN_UNSAFE_STACK_SIZE = 192 * 1024;
  static constexpr size_t MIN_STACK_SIZE = SAFE_STACK_SIZE + MIN_UNSAFE_STACK_SIZE;
  static constexpr size_t GUARD_SIZE = 64 * 1024;
  static constexpr size_t GUARD_OFFSET = SAFE_STACK_SIZE - GUARD_SIZE;

  struct JitOptions
  {
    bool enableBlocklink;
    bool optimizeGatherPipe;
    bool accurateSinglePrecision;
    bool fastmem;
    bool fastmem_arena;
    bool memcheck;
    bool fp_exceptions;
    bool div_by_zero_exceptions;
  };
  struct JitState
  {
    u32 compilerPC;
    u32 blockStart;
    int instructionsLeft;
    u32 downcountAmount;
    u32 numLoadStoreInst;
    u32 numFloatingPointInst;
    // If this is true, we need to generate an exception handler for the fastmem load.
    bool fastmemLoadStore;
    // If this is set, a load or store already prepared a jump to the exception handler for us,
    // so just fixup that branch instead of testing for a DSI again.
    bool fixupExceptionHandler;
#ifdef _M_X86_64
    Gen::FixupBranch exceptionHandler;
#endif

    bool firstFPInstructionFound;
    bool isLastInstruction;
    int skipInstructions;
    CarryFlag carryFlag;

    bool generatingTrampoline = false;
    u8* trampolineExceptionHandler;

    u32 fifoBytesSinceCheck;

    PPCAnalyst::BlockStats st;
    PPCAnalyst::BlockRegStats gpa;
    PPCAnalyst::BlockRegStats fpa;
    PPCAnalyst::CodeOp* op;
    BitSet32 fpr_is_store_safe;

    JitBlock* curBlock;
  };

  PPCAnalyst::CodeBlock code_block;
  PPCAnalyst::CodeBuffer m_code_buffer;
  PPCAnalyst::PPCAnalyzer analyzer;

  // Upstream reads these from its configuration. Here they are fixed: nothing is configurable, and
  // each accuracy setting is on, so the JITs match the interpreter.
  static constexpr bool bJITOff = false;
  static constexpr bool bJITLoadStoreOff = false;
  static constexpr bool bJITLoadStorelXzOff = false;
  static constexpr bool bJITLoadStorelwzOff = false;
  static constexpr bool bJITLoadStorelbzxOff = false;
  static constexpr bool bJITLoadStoreFloatingOff = false;
  static constexpr bool bJITLoadStorePairedOff = false;
  static constexpr bool bJITFloatingPointOff = false;
  static constexpr bool bJITIntegerOff = false;
  static constexpr bool bJITPairedOff = false;
  static constexpr bool bJITSystemRegistersOff = false;
  static constexpr bool bJITBranchOff = false;
  // On, every instruction is flushed and compiled alone, and constant propagation is off.
  static constexpr bool bJITRegisterCacheOff = false;
  static constexpr bool bJITNoBlockCache = false;
  static constexpr bool m_enable_branch_following = true;
  static constexpr bool m_enable_float_exceptions = false;
  static constexpr bool m_enable_div_by_zero_exceptions = false;
  static constexpr bool m_low_dcbz_hack = false;
  static constexpr bool m_fprf = true;
  static constexpr bool m_accurate_nans = true;
  static constexpr bool m_accurate_fmadds = true;
  // FPCR.AH: Arm64FPURoundMode sets only FZ, so the fcmp fast path must not assume AH (G5-a)
  static constexpr bool m_host_afp = false;
  static constexpr bool m_fastmem_enabled = true;
  static constexpr bool m_accurate_cpu_cache_enabled = false;

  bool m_enable_blr_optimization = false;
  bool m_cleanup_after_stackfault = false;
  u8* m_stack_guard = nullptr;

  void RefreshConfig();
  void TrimCodeBuffer();

  // Takes the cycles the blocks since the last refill used off the run's budget, and hands out the
  // next slice of it. Returns false, and stops the run, if the budget is spent.
  bool RefillDowncount(PowerPC::RunFrame& frame);

  // Guest code must not run, nor the cache be cleared, while a block of this thread is executing
  // (plan section 3): the block would be running in freed code. Aborts if a run is in a block.
  void AbortIfInBlock(const char* what) const;

  void InitFastmemArena();

  void InitBLROptimization();
  void ProtectStack();
  void UnprotectStack();
  void CleanUpAfterStackFault();

  bool CanMergeNextInstructions(int count) const;
  bool HasConstantCarry() const
  {
#ifdef _M_ARM_64
    return js.carryFlag == CarryFlag::ConstantTrue || js.carryFlag == CarryFlag::ConstantFalse;
#else
    return false;
#endif
  }

  bool ShouldHandleFPExceptionForInstruction(const PPCAnalyst::CodeOp* op) const;

public:
  explicit JitBase(PowerPC::CPUContext& context);
  JitBase(const JitBase&) = delete;
  JitBase(JitBase&&) = delete;
  JitBase& operator=(const JitBase&) = delete;
  JitBase& operator=(JitBase&&) = delete;
  ~JitBase() override;

  // The cycles between two polls of the dispatcher, which is where the invalidations of other
  // threads will be drained (plan section 3) and where a requested host interrupt is taken: the
  // most a linked loop can delay them. Each poll is a call out of the code space, so it is long.
  static constexpr int DOWNCOUNT_SLICE = 8192;

  // Runs guest code until Stop() or, if max_instructions is above 0, until at least that many
  // cycles (the cycle counts of PPCTables) have run: blocks are not split, so it may run a block
  // more. The run is Interpreter::RunFrameLoop's: the same frame, fault guard and host calls.
  virtual PowerPC::RunEnd Run(PowerPC::Host& host, int max_instructions = 0) = 0;
  using CPUCoreBase::Run;

  static const u8* Dispatch(JitBase& jit);
  virtual JitBaseBlockCache* GetBlockCache() = 0;

  // Drops the blocks that share a byte with the range: from this context's cache at once, and from
  // every other context's at its next poll (DrainInvalidations). Call it on this context's thread,
  // after the new code is written and, for a page that becomes writable, after ProtectCode. Like the
  // drain, it is allowed inside a block, whose code space stays untouched until the next compile.
  void InvalidateCode(u32 address, u32 length);

  // icbi: InvalidateCode of the 32-byte cache line at `address`. The block ends right after the icbi
  // (FL_ENDBLOCK). Static, so that a JIT can call it as a plain function.
  static void InvalidateICacheLineFromJIT(JitBase& jit, u32 address)
  {
    jit.InvalidateCode(address & ~0x1fu, 32);
  }
  // An icbi (inst is its word) run on the interpreter: drops the line, then tells the host, from the
  // registers in memory.
  static void IcbiFromJIT(JitBase& jit, u32 inst);

  // Stores this context's dispatcher pointers in its PowerPCState, where the emitted dispatcher and
  // isync read them. Called by every poll, after the host's calls: those may replace the state.
  void PublishDispatchPointers()
  {
    m_ppc_state.pending_invalidations = &m_invalidations.Flag();
    m_ppc_state.fast_block_map = GetBlockCache()->GetFastBlockMapFallback();
  }

  // True if other threads queued invalidations since the last drain. The poll of a dispatcher, the
  // downcount refill and isync: plan section 3 (isync needs an acquire fence before it).
  bool HasPendingInvalidations() const { return m_invalidations.Pending(); }
  // Applies the queued invalidations to this context's cache, on its thread. A plain static
  // function, so that emitted code can call it when the flag is set.
  static void DrainInvalidations(JitBase& jit);

  virtual void Jit(u32 em_address) = 0;

  // For a block just analyzed (code_block and m_code_buffer): if any of its instructions is on a page
  // not known to be read-only, records the words of all of them in `block` and returns true. The
  // block must then begin by calling VerifyBlock and, if that is false, leave without moving pc.
  bool RecordVerifiedWords(JitBlock& block);
  // True if the guest's memory still holds the words of block.verified_words. A word that cannot be
  // read counts as changed.
  bool CodeUnchanged(const JitBlock& block) const;
  // Checks, at the entry of a block translated from pages not known to be read-only, that its code
  // is unchanged. If not, erases the block (like icbi, its code space is reused only by the next
  // compile) and charges a cycle, so that a thread that keeps rewriting the words cannot repeat
  // this outside the budget.
  static bool VerifyBlock(JitBase& jit, JitBlock& block);
  // Counts a block that was finalized, once, for GetTranslationCounts
  void CountTranslatedBlock(const JitBlock& block);
  void CountCacheClear() { m_translation_counts.cache_clears++; }
  PowerPC::TranslationCounts GetTranslationCounts()
  {
    PowerPC::TranslationCounts counts = m_translation_counts;
    counts.megamorphic_exits = GetBlockCache()->GetMegamorphicExits();
    return counts;
  }

  // A block start that is entered without a block is interpreted, up to its first `hits` entries,
  // before it is translated: startup code that runs once and code that is rewritten and invalidated
  // before it runs twice are never compiled. The counts live in ColdHits and are forgotten when the
  // code at the address is invalidated, or a block that starts there is dropped for that. A block
  // does not follow a branch to a start that is still below the count, or an invalidation of the
  // target (a stub that is rewritten and called) would drop the block that calls it every time.
  // 0 translates at once. The counts saturate, so a setting above MAX_INTERPRETED_HITS would never
  // translate: SetInterpretedHits refuses it (false, nothing changes).
  static constexpr u32 DEFAULT_INTERPRETED_HITS = 3;
  static constexpr u32 MAX_INTERPRETED_HITS = ColdHits::SATURATED - 1;
  [[nodiscard]] bool SetInterpretedHits(u32 hits);
  u32 GetInterpretedHits() const { return m_interpreted_hits; }
  u64 GetVectorFallbackCount() const { return m_vector_fallback_count; }
  void CountVectorFallback() { ++m_vector_fallback_count; }
  // What the dispatcher calls before Jit: if the start at `em_address` is still cold, runs a block's
  // worth of instructions on the interpreter and returns true (pc, the downcount and the pending
  // exceptions are those of the block that would have run). False if the block is to be translated.
  bool RunCold(u32 em_address);
  // Starts the counts again for the words of [address, address + length). The block cache calls it
  // for the start of each block that its code change or failed verification drops.
  void ForgetColdHits(u32 address, u32 length) { m_cold_hits.Forget(address, length); }

  virtual void EraseSingleBlock(const JitBlock& block) = 0;

  // Memory region name, free size, and fragmentation ratio
  using MemoryStats = std::pair<std::string_view, std::pair<std::size_t, double>>;
  virtual std::vector<MemoryStats> GetMemoryStats() const = 0;

  virtual const CommonAsmRoutinesBase* GetAsmRoutines() = 0;

  virtual bool HandleFault(uintptr_t access_address, SContext* ctx) = 0;
  bool HandleStackFault();

  static constexpr std::size_t code_buffer_size = 32000;

  // This should probably be removed from public:
  JitOptions jo{};
  JitState js{};

  PowerPC::CPUContext& m_context;
  PowerPC::PowerPCState& m_ppc_state;
  PowerPC::MMU& m_mmu;

private:
  PowerPC::InvalidationQueue m_invalidations;
  ColdHits m_cold_hits;
  u32 m_interpreted_hits = 0;
  u64 m_vector_fallback_count = 0;
  PowerPC::TranslationCounts m_translation_counts;
  // The thread this context runs on (plan section 3: one context per host thread).
  const std::thread::id m_thread = std::this_thread::get_id();
};

void JitTrampoline(JitBase& jit, u32 em_address);
