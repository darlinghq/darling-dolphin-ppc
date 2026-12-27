// Copyright 2008 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// ========================
// See comments in Jit.cpp.
// ========================

// Mystery: Capcom vs SNK 800aa278

// CR flags approach:
//   * Store that "N+Z flag contains CR0" or "S+Z flag contains CR3".
//   * All flag altering instructions flush this
//   * A flush simply does a conditional write to the appropriate CRx.
//   * If flag available, branch code can become absolutely trivial.

// Settings
// ----------
#pragma once

#include <functional>
#include <map>
#include <optional>
#include <span>

#include "Common/CommonTypes.h"
#include "Common/RangeSizeSet.h"
#include "Common/SmallVector.h"
#include "Common/x64Emitter.h"
#include "Core/PowerPC/Jit64/JitAsm.h"
#include "Core/PowerPC/Jit64/RegCache/FPURegCache.h"
#include "Core/PowerPC/Jit64/RegCache/GPRRegCache.h"
#include "Core/PowerPC/Jit64/RegCache/JitRegCache.h"
#include "Core/PowerPC/Jit64Common/BlockCache.h"
#include "Core/PowerPC/Jit64Common/Jit64AsmCommon.h"
#include "Core/PowerPC/Jit64Common/TrampolineCache.h"
#include "Core/PowerPC/JitCommon/ConstantPropagation.h"
#include "Core/PowerPC/JitCommon/FPArithWindow.h"
#include "Core/PowerPC/JitCommon/JitBase.h"
#include "Core/PowerPC/JitCommon/JitCache.h"

namespace PPCAnalyst
{
struct CodeBlock;
struct CodeOp;
}  // namespace PPCAnalyst

class Jit64 : public JitBase, public EmuCodeBlock
{
public:
  Jit64(PowerPC::CPUContext& context, size_t code_size);
  Jit64(const Jit64&) = delete;
  Jit64(Jit64&&) = delete;
  Jit64& operator=(const Jit64&) = delete;
  Jit64& operator=(Jit64&&) = delete;
  ~Jit64() override;

  [[nodiscard]] bool Init() override;
  void Shutdown() override;

  bool HandleFault(uintptr_t access_address, SContext* ctx) override;
  bool BackPatch(SContext* ctx);
  bool HandleFastmemFault(SContext* ctx);

  void EnableOptimization();
  void EnableBlockLink();

  // Jit!

  void Jit(u32 em_address) override;
  void Jit(u32 em_address, bool clear_cache_and_retry_on_failure);
  bool DoJit(u32 em_address, JitBlock* b, u32 nextPC);

  void EraseSingleBlock(const JitBlock& block) override;
  std::vector<MemoryStats> GetMemoryStats() const override;

  // Finds a free memory region and sets the near and far code emitters to point at that region.
  // Returns false if no free memory region can be found for either of the two.
  bool SetEmitterStateToFreeCodeRegion();

  BitSet32 CallerSavedRegistersInUse(BitSet32 additional_registers = {}) const;

  JitCommon::ConstantPropagation& GetConstantPropagation() { return m_constant_propagation; }

  JitBlockCache* GetBlockCache() override { return &blocks; }

  void ClearCache() override;

  const CommonAsmRoutines* GetAsmRoutines() override { return &asm_routines; }
  const char* GetName() const override { return "JIT64"; }
  // Run!
  PowerPC::RunEnd Run(PowerPC::Host& host, int max_instructions = 0) override;
  void Run() override;
  void SingleStep() override;

  // What do_timing calls, with the registers in memory (see JitAsm.cpp). Returns true when the run
  // is over.
  static bool Poll(Jit64& jit);

  // Utilities for use by opcodes

  void EmitUpdateMembase();
  void FakeBLCall(u32 after);
  void WriteExit(u32 destination, bool bl = false, u32 after = 0);
  void JustWriteExit(u32 destination, bool bl, u32 after);
  void WriteExitDestInRSCRATCH(bool bl = false, u32 after = 0);
  void WriteBLRExit();
  void WriteIndirectExit(bool bl = false, u32 after = 0);
  // What the miss of an indirect exit calls when the exit's slot has changed target too often
  static void SilenceIndirectExit(Jit64& jit, IndirectSlot* slot);
  void WriteExceptionExit();

  void GenerateConstantOverflow(bool overflow);
  void GenerateConstantOverflow(s64 val);
  void GenerateOverflow(Gen::CCFlags cond = Gen::CCFlags::CC_NO);
  void FinalizeCarryOverflow(bool oe, bool inv = false);
  void FinalizeCarry(Gen::CCFlags cond);
  void FinalizeCarry(bool ca);
  void FlushCarry();
  void ComputeCRSO(Gen::X64Reg cr_reg, bool preserve_flags);
  void StoreCRWithSO(u32 crf, Gen::X64Reg cr_reg);
  void StoreImmediateCR(u32 crf, s64 value);
  void ComputeRC(preg_t preg, bool needs_test = true, bool needs_sext = true);
  void FinalizeImmediateRC(s32 value);

  void AndWithMask(Gen::X64Reg reg, u32 mask);
  void RotateLeft(int bits, Gen::X64Reg regOp, const Gen::OpArg& arg, u8 rotate);

  bool CheckMergedBranch(u32 crf) const;
  void DoMergedBranch();
  void DoMergedBranchCondition();
  void DoMergedBranchImmediate(s64 val);

  // Reads a given bit of a given CR register part.
  void GetCRFieldBit(int field, int bit, Gen::X64Reg out, bool negate = false);
  // Clobbers RDX.
  void SetCRFieldBit(int field, int bit, Gen::X64Reg in);
  void ClearCRFieldBit(int field, int bit);
  void SetCRFieldBit(int field, int bit);
  void FixGTBeforeSettingCRFieldBit(Gen::X64Reg reg);
  // Generates a branch that will check if a given bit of a CR register part
  // is set or not.
  Gen::FixupBranch JumpIfCRFieldBit(int field, int bit, bool jump_if_set = true);

  void UpdateFPExceptionSummary(Gen::X64Reg fpscr, Gen::X64Reg tmp1, Gen::X64Reg tmp2);

  void SetFPRFIfNeeded(const Gen::OpArg& xmm, bool single);
  void SetFPRFLazy(Gen::X64Reg value);
  void EmitMaterializeFPRF();
  void ClearFIFR();
  void EmitConversionGuard(const Gen::OpArg& rx, u64 first_exponent, u64 exclusive_limit,
                           Common::SmallVector<Gen::FixupBranch, 4>& cold_fixups);
  void EmitUpdateFIFR(Gen::X64Reg x_result, Gen::X64Reg x_in, Gen::X64Reg fpscr);
  void FinalizeDoubleResult(Gen::X64Reg output, const Gen::OpArg& input);

  void MultiplyImmediate(u32 imm, int a, int d, bool overflow);

  typedef u32 (*Operation)(u32 a, u32 b);
  void regimmop(int d, int a, bool binary, u32 value, Operation doop,
                void (Gen::XEmitter::*op)(int, const Gen::OpArg&, const Gen::OpArg&),
                bool Rc = false, bool carry = false);
  void FloatCompare(UGeckoInstruction inst);
  void UpdateMXCSR();
  void EnterVectorFloatMode();
  void LeaveVectorFloatMode();

  // OPCODES
  using Instruction = void (Jit64::*)(UGeckoInstruction instCode);
  void FallBackToInterpreter(UGeckoInstruction _inst);
  void DoNothing(UGeckoInstruction _inst);
  void icbi(UGeckoInstruction inst);

  void DynaRunTable19(UGeckoInstruction inst);
  void DynaRunTable31(UGeckoInstruction inst);
  void DynaRunTable59(UGeckoInstruction inst);
  void DynaRunTable63(UGeckoInstruction inst);

  void vector_op(UGeckoInstruction inst);

  void addx(UGeckoInstruction inst);
  void mulli(UGeckoInstruction inst);
  void mulhwXx(UGeckoInstruction inst);
  void mullwx(UGeckoInstruction inst);
  void divwux(UGeckoInstruction inst);
  void divwx(UGeckoInstruction inst);
  void srawix(UGeckoInstruction inst);
  void srawx(UGeckoInstruction inst);
  void arithXex(UGeckoInstruction inst);

  void extsXx(UGeckoInstruction inst);

  void sc(UGeckoInstruction inst);
  void isync(UGeckoInstruction inst);

  void bx(UGeckoInstruction inst);
  void bclrx(UGeckoInstruction _inst);
  void bcctrx(UGeckoInstruction _inst);
  void bcx(UGeckoInstruction inst);

  void mtspr(UGeckoInstruction inst);
  void mfspr(UGeckoInstruction inst);
  void mfmsr(UGeckoInstruction inst);
  void mftb(UGeckoInstruction inst);
  void EmitReadTimeBase(u32 rd, u32 index);
  void mtcrf(UGeckoInstruction inst);
  void mfcr(UGeckoInstruction inst);
  void mcrf(UGeckoInstruction inst);
  void mcrxr(UGeckoInstruction inst);
  void mcrfs(UGeckoInstruction inst);
  void mffsx(UGeckoInstruction inst);
  void mtfsb0x(UGeckoInstruction inst);
  void mtfsb1x(UGeckoInstruction inst);
  void mtfsfix(UGeckoInstruction inst);
  void mtfsfx(UGeckoInstruction inst);

  void boolX(UGeckoInstruction inst);
  void crXXX(UGeckoInstruction inst);

  void reg_imm(UGeckoInstruction inst);

  void fp_arith_double(UGeckoInstruction inst);
  void fsqrtx(UGeckoInstruction inst);
  void fp_arith_single(UGeckoInstruction inst);

  void fcmpX(UGeckoInstruction inst);
  void fctiwx(UGeckoInstruction inst);
  void fmrx(UGeckoInstruction inst);
  void frspx(UGeckoInstruction inst);
  void frsqrtex(UGeckoInstruction inst);
  void fresx(UGeckoInstruction inst);

  void cmpXX(UGeckoInstruction inst);

  void cntlzwx(UGeckoInstruction inst);

  void lfXXX(UGeckoInstruction inst);
  void stfXXX(UGeckoInstruction inst);
  void stfiwx(UGeckoInstruction inst);

  void fmadd_double(UGeckoInstruction inst);
  void fsign(UGeckoInstruction inst);
  void fselx(UGeckoInstruction inst);
  void stX(UGeckoInstruction inst);  // stw sth stb
  void rlwinmx(UGeckoInstruction inst);
  void rlwimix(UGeckoInstruction inst);
  void rlwnmx(UGeckoInstruction inst);
  void negx(UGeckoInstruction inst);
  void slwx(UGeckoInstruction inst);
  void srwx(UGeckoInstruction inst);
  void dcbz(UGeckoInstruction inst);

  void subfic(UGeckoInstruction inst);
  void subfx(UGeckoInstruction inst);

  void twX(UGeckoInstruction inst);

  void lXXx(UGeckoInstruction inst);

  void stXx(UGeckoInstruction inst);

  void lmw(UGeckoInstruction inst);
  void stmw(UGeckoInstruction inst);

  void sync(UGeckoInstruction inst);
  void lwarx(UGeckoInstruction inst);
  void stwcxd(UGeckoInstruction inst);

private:
  static void RunLoop(JitBase* core, PowerPC::RunFrame& frame, bool after_fault);

  struct VerifyFaultRange
  {
    const u8* start;
    const u8* end;
    const u8* stub;
  };

  void CompileInstruction(PPCAnalyst::CodeOp& op);
  void ExitIfMisalignedMultiple(Gen::X64Reg addr_reg);
  void EmitAlignedFPEA(int a, int b, s32 imm, bool indexed);
  void EmitDoubleFiniteGuard(const Gen::OpArg& rx, bool nonzero,
                             Common::SmallVector<Gen::FixupBranch, 4>& cold_fixups,
                             bool load_threshold);
  void EmitDoubleRangeGuard(const Gen::OpArg& rx, bool zero_ok, JitCommon::FPArithWindow window,
                            Common::SmallVector<Gen::FixupBranch, 4>& cold_fixups);
  void EmitDoubleResultGuard(const u8* cold_entry, bool operands_cancel,
                             std::span<const Gen::OpArg> zero_operands);
  void EmitZeroResultGuard(const u8* cold_entry, bool operands_cancel,
                           std::span<const Gen::OpArg> zero_operands);
  void EmitSqrtInputGuard(const Gen::OpArg& rb,
                          Common::SmallVector<Gen::FixupBranch, 4>& cold_fixups);
  const u8* EmitDoubleColdFallback(UGeckoInstruction inst,
                                   std::span<const Gen::FixupBranch> cold_fixups);
  void EmitVerifyBlock(JitBlock* b);

  void FreeRanges();
  void ResetFreeMemoryRanges();

  const size_t m_code_size;

  JitBlockCache blocks{*this};
  TrampolineCache trampolines{*this};

  GPRRegCache gpr{*this, *this};
  FPURegCache fpr{*this, *this};

  JitCommon::ConstantPropagation m_constant_propagation;

  Jit64AsmRoutineManager asm_routines{*this};

  Common::RangeSizeSet<u8*> m_free_ranges_near;
  Common::RangeSizeSet<u8*> m_free_ranges_far;

  std::map<const u8*, VerifyFaultRange, std::greater<const u8*>> m_verify_fault_to_stub;
  std::optional<VerifyFaultRange> m_verify_fault_temp;

  // The instruction being compiled ran in the interpreter
  bool m_fell_back = false;
  // Compile-time state: generated execution is currently using AltiVec's fixed RN/NJ MXCSR.
  bool m_vector_float_mode = false;
};
