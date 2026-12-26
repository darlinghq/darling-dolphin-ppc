// Copyright 2008 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/PowerPC.h"

#include <bit>

#include "Common/CommonTypes.h"
#include "Common/FPURoundMode.h"
#include "Common/FloatUtils.h"

namespace PowerPC
{
double PairedSingle::PS0AsDouble() const
{
  return std::bit_cast<double>(ps0);
}

double PairedSingle::PS1AsDouble() const
{
  return std::bit_cast<double>(ps1);
}

void PairedSingle::SetPS0(double value)
{
  ps0 = std::bit_cast<u64>(value);
}

void PairedSingle::SetPS1(double value)
{
  ps1 = std::bit_cast<u64>(value);
}

// FPSCR update functions

void PowerPCState::UpdateFPRFDouble(double dvalue)
{
  fpscr.FPRF = Common::ClassifyDouble(dvalue);
  fprf_lazy = FPRF_NOT_LAZY;
}

void PowerPCState::UpdateFPRFSingle(float fvalue)
{
  fpscr.FPRF = Common::ClassifyFloat(fvalue);
  fprf_lazy = FPRF_NOT_LAZY;
}

UReg_FPSCR PowerPCState::GetFPSCR() const
{
  UReg_FPSCR value = fpscr;
  if (fprf_lazy != FPRF_NOT_LAZY)
    value.FPRF = Common::ClassifyDouble(std::bit_cast<double>(fprf_lazy));
  return value;
}

void RoundingModeUpdated(PowerPCState& ppc_state)
{
  // The rounding mode is separate for each host thread: this runs on the thread of the guest thread.
  Common::FPU::SetSIMDMode(ppc_state.fpscr.RN, ppc_state.fpscr.NI);
}

}  // namespace PowerPC
