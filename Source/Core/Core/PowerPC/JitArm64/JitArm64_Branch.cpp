// Copyright 2014 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/JitArm64/Jit.h"

#include "Common/Arm64Emitter.h"
#include "Common/CommonTypes.h"

#include "Core/PowerPC/JitArm64/JitArm64_RegCache.h"
#include "Core/PowerPC/PPCTables.h"
#include "Core/PowerPC/PowerPC.h"

using namespace Arm64Gen;

void JitArm64::bx(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITBranchOff);

  Arm64GPRCache::ScopedARM64Reg WA = ARM64Reg::INVALID_REG;
  if (inst.LK)
  {
    WA = gpr.GetScopedReg();
    MOVI2R(WA, js.compilerPC + 4);
    STR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF_SPR(SPR_LR));
  }

  // PPCAnalyzer::Analyze() followed the branch, thus the next instruction of the block is the
  // destination of the branch, no need to do anything.
  if (js.op->branchAction == PPCAnalyst::BranchAction::Follow)
  {
    if (inst.LK && !js.op->skipLRStack)
    {
      // We have to fake the stack as the RET instruction was not
      // found in the same block. This is a big overhead, but still
      // better than calling the dispatcher.
      FakeLKExit(js.compilerPC + 4, WA);
    }

    return;
  }

  gpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG);
  fpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG);

  WriteExit(js.op->branchTo, inst.LK, js.compilerPC + 4, WA);
}

void JitArm64::bcx(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITBranchOff);

  const bool conditional =
      (inst.BO & BO_DONT_DECREMENT_FLAG) == 0 || (inst.BO & BO_DONT_CHECK_CONDITION) == 0;

  Arm64GPRCache::ScopedARM64Reg WA = ARM64Reg::INVALID_REG;
  if ((inst.BO & BO_DONT_DECREMENT_FLAG) == 0 || inst.LK ||
      js.op->branchAction != PPCAnalyst::BranchAction::Follow)
  {
    WA = gpr.GetScopedReg();
  }
  // If WA isn't needed for WriteExit, it can be safely clobbered. Same if the function returns
  // before WB is used in the first place (if the branch is followed).
  // While it may seem desirable to declare it later, note that GetScopedReg() may flush a register,
  // an operation that cannot be skipped: thus, it must declared before emitting a branch.
  auto WB = (inst.LK && js.op->branchAction == PPCAnalyst::BranchAction::Normal) ?
                gpr.GetScopedReg() :
                Arm64GPRCache::ScopedARM64Reg(WA.GetReg());

  // The CR field is loaded where it is first read. The CTR test below can jump over the condition
  // test, and the register cache would then think the field is loaded when it is not.
  if ((inst.BO & BO_DONT_CHECK_CONDITION) == 0)
    gpr.CR(inst.BI >> 2);

  {
    FixupBranch pCTRDontBranch;
    if ((inst.BO & BO_DONT_DECREMENT_FLAG) == 0)  // Decrement and test CTR
    {
      LDR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF_SPR(SPR_CTR));
      SUBS(WA, WA, 1);
      STR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF_SPR(SPR_CTR));

      if (inst.BO & BO_BRANCH_IF_CTR_0)
        pCTRDontBranch = B(CC_NEQ);
      else
        pCTRDontBranch = B(CC_EQ);
    }

    FixupBranch pConditionDontBranch;

    if ((inst.BO & BO_DONT_CHECK_CONDITION) == 0)  // Test a CR bit
    {
      pConditionDontBranch =
          JumpIfCRFieldBit(inst.BI >> 2, 3 - (inst.BI & 3), !(inst.BO_2 & BO_BRANCH_IF_TRUE));
    }

    if (inst.LK)
    {
      MOVI2R(WA, js.compilerPC + 4);
      STR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF_SPR(SPR_LR));
    }

    // PPCAnalyzer::Analyze() followed this unconditional branch, thus the next instruction of the
    // block is the destination of the branch, no need to do anything.
    if (js.op->branchAction == PPCAnalyst::BranchAction::Follow)
    {
      if (inst.LK && !js.op->skipLRStack)
      {
        // We have to fake the stack as the RET instruction was not
        // found in the same block. This is a big overhead, but still
        // better than calling the dispatcher.
        FakeLKExit(js.compilerPC + 4, WA);
      }
      return;
    }

    // An unconditional branch ends the block here (the analyzer stops at it unless it followed it),
    // and nothing is compiled after it. The register caches are not reset when the next block is
    // compiled, so a state that is only maintained would be inherited by that block as registers it
    // never loaded. Only a branch that can fall through keeps the state for the code after it.
    const FlushMode flush_mode = conditional ? FlushMode::MaintainState : FlushMode::Full;
    gpr.Flush(flush_mode, WB);
    fpr.Flush(flush_mode, ARM64Reg::INVALID_REG);

      WriteExit(js.op->branchTo, inst.LK, js.compilerPC + 4, WA);

    if ((inst.BO & BO_DONT_CHECK_CONDITION) == 0)
      SetJumpTarget(pConditionDontBranch);
    if ((inst.BO & BO_DONT_DECREMENT_FLAG) == 0)
      SetJumpTarget(pCTRDontBranch);
  }

  if (!analyzer.HasOption(PPCAnalyst::PPCAnalyzer::OPTION_CONDITIONAL_CONTINUE))
  {
    gpr.Flush(FlushMode::Full, WA);
    fpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG);
    WriteExit(js.compilerPC + 4);
  }
}

void JitArm64::bcctrx(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITBranchOff);

  // Rare condition seen in (just some versions of?) Nintendo's NES Emulator
  // BO_2 == 001zy -> b if false
  // BO_2 == 011zy -> b if true
  FALLBACK_IF(!(inst.BO_2 & BO_DONT_CHECK_CONDITION));

  // bcctrx doesn't decrement and/or test CTR: BO_2 == 1z0zz is an invalid form, which the
  // interpreter runs as a branch that always happens and leaves CTR alone
  FALLBACK_IF(!(inst.BO_2 & BO_DONT_DECREMENT_FLAG));

  // BO_2 == 1z1zz -> b always

  // NPC = CTR & 0xfffffffc;
  gpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG);
  fpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG);

  Arm64GPRCache::ScopedARM64Reg WB = ARM64Reg::INVALID_REG;
  if (inst.LK_3)
  {
    WB = gpr.GetScopedReg();
    MOVI2R(WB, js.compilerPC + 4);
    STR(IndexType::Unsigned, WB, PPC_REG, PPCSTATE_OFF_SPR(SPR_LR));
  }

  auto WA = gpr.GetScopedReg();

  LDR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF_SPR(SPR_CTR));
  AND(WA, WA, LogicalImm(~0x3, GPRSize::B32));

  if (inst.LK_3 && m_enable_blr_optimization)
    WriteExit(WA, true, js.compilerPC + 4, WB);
  else
    WriteIndirectExit(WA);
}

void JitArm64::bclrx(UGeckoInstruction inst)
{
  INSTRUCTION_START
  JITDISABLE(bJITBranchOff);

  bool conditional =
      (inst.BO & BO_DONT_DECREMENT_FLAG) == 0 || (inst.BO & BO_DONT_CHECK_CONDITION) == 0;

  auto WA = gpr.GetScopedReg();
  Arm64GPRCache::ScopedARM64Reg WB;
  if (conditional || inst.LK)
    WB = gpr.GetScopedReg();

  // As in bcx: load the CR field before the CTR test that can skip its first read
  if ((inst.BO & BO_DONT_CHECK_CONDITION) == 0)
    gpr.CR(inst.BI >> 2);

  {
    FixupBranch pCTRDontBranch;
    if ((inst.BO & BO_DONT_DECREMENT_FLAG) == 0)  // Decrement and test CTR
    {
      LDR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF_SPR(SPR_CTR));
      SUBS(WA, WA, 1);
      STR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF_SPR(SPR_CTR));

      if (inst.BO & BO_BRANCH_IF_CTR_0)
        pCTRDontBranch = B(CC_NEQ);
      else
        pCTRDontBranch = B(CC_EQ);
    }

    FixupBranch pConditionDontBranch;
    if ((inst.BO & BO_DONT_CHECK_CONDITION) == 0)  // Test a CR bit
    {
      pConditionDontBranch =
          JumpIfCRFieldBit(inst.BI >> 2, 3 - (inst.BI & 3), !(inst.BO_2 & BO_BRANCH_IF_TRUE));
    }

    LDR(IndexType::Unsigned, WA, PPC_REG, PPCSTATE_OFF_SPR(SPR_LR));
    AND(WA, WA, LogicalImm(~0x3, GPRSize::B32));

    if (inst.LK)
    {
      MOVI2R(WB, js.compilerPC + 4);
      STR(IndexType::Unsigned, WB, PPC_REG, PPCSTATE_OFF_SPR(SPR_LR));
    }

    gpr.Flush(conditional ? FlushMode::MaintainState : FlushMode::Full, WB);
    fpr.Flush(conditional ? FlushMode::MaintainState : FlushMode::Full, ARM64Reg::INVALID_REG);

      WriteBLRExit(WA);

    if ((inst.BO & BO_DONT_CHECK_CONDITION) == 0)
      SetJumpTarget(pConditionDontBranch);
    if ((inst.BO & BO_DONT_DECREMENT_FLAG) == 0)
      SetJumpTarget(pCTRDontBranch);
  }

  if (!analyzer.HasOption(PPCAnalyst::PPCAnalyzer::OPTION_CONDITIONAL_CONTINUE))
  {
    gpr.Flush(FlushMode::Full, WA);
    fpr.Flush(FlushMode::Full, ARM64Reg::INVALID_REG);
    WriteExit(js.compilerPC + 4);
  }
}
