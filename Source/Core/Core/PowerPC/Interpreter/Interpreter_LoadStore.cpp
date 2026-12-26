// Copyright 2008 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/Interpreter/Interpreter.h"

#include <atomic>

#include "Common/CommonTypes.h"
#include "Common/Swap.h"

#include "Core/PowerPC/Host.h"
#include "Core/PowerPC/Interpreter/ExceptionUtils.h"
#include "Core/PowerPC/Interpreter/Interpreter_FPUtils.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"

static u32 Helper_Get_EA(const PowerPC::PowerPCState& ppcs, const UGeckoInstruction inst)
{
  return inst.RA ? (ppcs.gpr[inst.RA] + u32(inst.SIMM_16)) : u32(inst.SIMM_16);
}

static u32 Helper_Get_EA_U(const PowerPC::PowerPCState& ppcs, const UGeckoInstruction inst)
{
  return (ppcs.gpr[inst.RA] + u32(inst.SIMM_16));
}

u32 Helper_Get_EA_X(const PowerPC::PowerPCState& ppcs, const UGeckoInstruction inst)
{
  return inst.RA ? (ppcs.gpr[inst.RA] + ppcs.gpr[inst.RB]) : ppcs.gpr[inst.RB];
}

static u32 Helper_Get_EA_UX(const PowerPC::PowerPCState& ppcs, const UGeckoInstruction inst)
{
  return (ppcs.gpr[inst.RA] + ppcs.gpr[inst.RB]);
}

void Interpreter::lbz(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 temp = interpreter.m_mmu.Read<u8>(Helper_Get_EA(ppc_state, inst));

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
    ppc_state.gpr[inst.RD] = temp;
}

void Interpreter::lbzu(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_U(ppc_state, inst);
  const u32 temp = interpreter.m_mmu.Read<u8>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = temp;
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::lfd(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  const u64 temp = interpreter.m_mmu.Read<u64>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
    ppc_state.ps[inst.FD].SetPS0(temp);
}

void Interpreter::lfdu(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_U(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  const u64 temp = interpreter.m_mmu.Read<u64>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.ps[inst.FD].SetPS0(temp);
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::lfdux(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_UX(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  const u64 temp = interpreter.m_mmu.Read<u64>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.ps[inst.FD].SetPS0(temp);
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::lfdx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_X(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  const u64 temp = interpreter.m_mmu.Read<u64>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
    ppc_state.ps[inst.FD].SetPS0(temp);
}

void Interpreter::lfs(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  const u32 temp = interpreter.m_mmu.Read<u32>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    const u64 value = ConvertToDouble(temp);
    ppc_state.ps[inst.FD].Fill(value);
  }
}

void Interpreter::lfsu(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_U(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  const u32 temp = interpreter.m_mmu.Read<u32>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    const u64 value = ConvertToDouble(temp);
    ppc_state.ps[inst.FD].Fill(value);
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::lfsux(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_UX(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  const u32 temp = interpreter.m_mmu.Read<u32>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    const u64 value = ConvertToDouble(temp);
    ppc_state.ps[inst.FD].Fill(value);
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::lfsx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_X(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  const u32 temp = interpreter.m_mmu.Read<u32>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    const u64 value = ConvertToDouble(temp);
    ppc_state.ps[inst.FD].Fill(value);
  }
}

void Interpreter::lha(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 temp = u32(s32(s16(interpreter.m_mmu.Read<u16>(Helper_Get_EA(ppc_state, inst)))));

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = temp;
  }
}

void Interpreter::lhau(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_U(ppc_state, inst);
  const u32 temp = u32(s32(s16(interpreter.m_mmu.Read<u16>(address))));

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = temp;
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::lhz(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 temp = interpreter.m_mmu.Read<u16>(Helper_Get_EA(ppc_state, inst));

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = temp;
  }
}

void Interpreter::lhzu(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_U(ppc_state, inst);
  const u32 temp = interpreter.m_mmu.Read<u16>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = temp;
    ppc_state.gpr[inst.RA] = address;
  }
}

// FIXME: lmw should do a total rollback if a DSI occurs
void Interpreter::lmw(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  u32 address = Helper_Get_EA(ppc_state, inst);

  if ((address & 0b11) != 0 || ppc_state.msr.LE)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  for (u32 i = inst.RD; i <= 31; i++, address += 4)
  {
    const u32 temp_reg = interpreter.m_mmu.Read<u32>(address);

    if ((ppc_state.Exceptions & EXCEPTION_DSI) != 0)
    {
      return;
    }
    else
    {
      ppc_state.gpr[i] = temp_reg;
    }
  }
}

// FIXME: stmw should do a total rollback if a DSI occurs
void Interpreter::stmw(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  u32 address = Helper_Get_EA(ppc_state, inst);

  if ((address & 0b11) != 0 || ppc_state.msr.LE)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  for (u32 i = inst.RS; i <= 31; i++, address += 4)
  {
    interpreter.m_mmu.Write<u32>(ppc_state.gpr[i], address);
    if ((ppc_state.Exceptions & EXCEPTION_DSI) != 0)
    {
      return;
    }
  }
}

void Interpreter::lwz(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA(ppc_state, inst);
  const u32 temp = interpreter.m_mmu.Read<u32>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = temp;
  }
}

void Interpreter::lwzu(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_U(ppc_state, inst);
  const u32 temp = interpreter.m_mmu.Read<u32>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = temp;
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::stb(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  interpreter.m_mmu.Write<u8>(ppc_state.gpr[inst.RS], Helper_Get_EA(ppc_state, inst));
}

void Interpreter::stbu(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_U(ppc_state, inst);

  interpreter.m_mmu.Write<u8>(ppc_state.gpr[inst.RS], address);
  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::stfd(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  interpreter.m_mmu.Write<u64>(ppc_state.ps[inst.FS].PS0AsU64(), address);
}

void Interpreter::stfdu(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_U(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  interpreter.m_mmu.Write<u64>(ppc_state.ps[inst.FS].PS0AsU64(), address);
  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::stfs(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  interpreter.m_mmu.Write<u32>(ConvertToSingle(ppc_state.ps[inst.FS].PS0AsU64()), address);
}

void Interpreter::stfsu(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_U(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  interpreter.m_mmu.Write<u32>(ConvertToSingle(ppc_state.ps[inst.FS].PS0AsU64()), address);
  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::sth(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  interpreter.m_mmu.Write<u16>(ppc_state.gpr[inst.RS], Helper_Get_EA(ppc_state, inst));
}

void Interpreter::sthu(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_U(ppc_state, inst);

  interpreter.m_mmu.Write<u16>(ppc_state.gpr[inst.RS], address);
  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::stw(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  interpreter.m_mmu.Write<u32>(ppc_state.gpr[inst.RS], Helper_Get_EA(ppc_state, inst));
}

void Interpreter::stwu(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_U(ppc_state, inst);

  interpreter.m_mmu.Write<u32>(ppc_state.gpr[inst.RS], address);
  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::dcba(Interpreter& interpreter, UGeckoInstruction inst)
{
  // Allocating a block is a hint, which can be ignored (PowerPC 7400)
}

void Interpreter::dcbf(Interpreter& interpreter, UGeckoInstruction inst)
{
  // There is no data cache to flush
}

void Interpreter::dcbi(Interpreter& interpreter, UGeckoInstruction inst)
{
  // Supervisor only
  GenerateProgramException(interpreter.m_ppc_state, ProgramExceptionCause::PrivilegedInstruction);
}

void Interpreter::dcbst(Interpreter& interpreter, UGeckoInstruction inst)
{
  // There is no data cache to store
}

// These instructions hint that it might be optimal to prefetch the specified cache line into the
// data cache. But the CPU is never guaranteed to do this fetch, and in practice it's not more
// performant to emulate it.

void Interpreter::dcbt(Interpreter& interpreter, UGeckoInstruction inst)
{
}

void Interpreter::dcbtst(Interpreter& interpreter, UGeckoInstruction inst)
{
}

void Interpreter::dcbz(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  interpreter.m_mmu.ClearDCacheLine(Helper_Get_EA_X(ppc_state, inst));
}

// eciwx and ecowx need an external access register set up by the supervisor, which a user process
// does not have: they always fail with a DSI exception.
void Interpreter::eciwx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  GenerateDSIException(ppc_state, Helper_Get_EA_X(ppc_state, inst));
}

void Interpreter::ecowx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  GenerateDSIException(ppc_state, Helper_Get_EA_X(ppc_state, inst));
}

void Interpreter::eieio(Interpreter& interpreter, UGeckoInstruction inst)
{
  // Orders the loads and stores before it for other threads before the ones after it
  std::atomic_thread_fence(std::memory_order_seq_cst);
}

void Interpreter::icbi(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  ppc_state.MaterializeFPRF();
  interpreter.GetHost().InvalidateInstructionCache(Helper_Get_EA_X(ppc_state, inst));
}

void Interpreter::lbzux(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_UX(ppc_state, inst);
  const u32 temp = interpreter.m_mmu.Read<u8>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = temp;
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::lbzx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 temp = interpreter.m_mmu.Read<u8>(Helper_Get_EA_X(ppc_state, inst));

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = temp;
  }
}

void Interpreter::lhaux(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_UX(ppc_state, inst);
  const s32 temp = s32{s16(interpreter.m_mmu.Read<u16>(address))};

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = u32(temp);
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::lhax(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const s32 temp = s32{s16(interpreter.m_mmu.Read<u16>(Helper_Get_EA_X(ppc_state, inst)))};

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = u32(temp);
  }
}

void Interpreter::lhbrx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 temp = Common::swap16(interpreter.m_mmu.Read<u16>(Helper_Get_EA_X(ppc_state, inst)));

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = temp;
  }
}

void Interpreter::lhzux(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_UX(ppc_state, inst);
  const u32 temp = interpreter.m_mmu.Read<u16>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = temp;
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::lhzx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 temp = interpreter.m_mmu.Read<u16>(Helper_Get_EA_X(ppc_state, inst));

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = temp;
  }
}

// FIXME: Should rollback if a DSI occurs
void Interpreter::lswx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  u32 EA = Helper_Get_EA_X(ppc_state, inst);

  if (ppc_state.msr.LE)
  {
    GenerateAlignmentException(ppc_state, EA);
    return;
  }

  // Confirmed by hardware test that the zero case doesn't zero gpr[r]
  for (u32 n = 0; n < static_cast<u8>(ppc_state.xer_stringctrl); n++)
  {
    const u32 reg = (inst.RD + (n >> 2)) & 0x1f;
    const u32 offset = (n & 3) << 3;

    if ((n & 0b11) == 0)
      ppc_state.gpr[reg] = 0;

    const u32 temp_value = interpreter.m_mmu.Read<u8>(EA) << (24 - offset);
    // Not64 (Homebrew N64 Emulator for Wii) triggers the following case.
    if ((ppc_state.Exceptions & EXCEPTION_DSI) != 0)
    {
      return;
    }
    ppc_state.gpr[reg] |= temp_value;

    EA++;
  }
}

void Interpreter::lwbrx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 temp = Common::swap32(interpreter.m_mmu.Read<u32>(Helper_Get_EA_X(ppc_state, inst)));

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = temp;
  }
}

void Interpreter::lwzux(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_UX(ppc_state, inst);
  const u32 temp = interpreter.m_mmu.Read<u32>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = temp;
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::lwzx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_X(ppc_state, inst);
  const u32 temp = interpreter.m_mmu.Read<u32>(address);

  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RD] = temp;
  }
}

void Interpreter::stbux(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_UX(ppc_state, inst);

  interpreter.m_mmu.Write<u8>(ppc_state.gpr[inst.RS], address);
  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::stbx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  interpreter.m_mmu.Write<u8>(ppc_state.gpr[inst.RS], Helper_Get_EA_X(ppc_state, inst));
}

void Interpreter::stfdux(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_UX(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  interpreter.m_mmu.Write<u64>(ppc_state.ps[inst.FS].PS0AsU64(), address);
  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::stfdx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_X(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  interpreter.m_mmu.Write<u64>(ppc_state.ps[inst.FS].PS0AsU64(), address);
}

// Stores Floating points into Integers indeXed
void Interpreter::stfiwx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_X(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  interpreter.m_mmu.Write<u32>(ppc_state.ps[inst.FS].PS0AsU32(), address);
}

void Interpreter::stfsux(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_UX(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  interpreter.m_mmu.Write<u32>(ConvertToSingle(ppc_state.ps[inst.FS].PS0AsU64()), address);
  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::stfsx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_X(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  interpreter.m_mmu.Write<u32>(ConvertToSingle(ppc_state.ps[inst.FS].PS0AsU64()), address);
}

void Interpreter::sthbrx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  interpreter.m_mmu.Write_U16_Swap(ppc_state.gpr[inst.RS], Helper_Get_EA_X(ppc_state, inst));
}

void Interpreter::sthux(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_UX(ppc_state, inst);

  interpreter.m_mmu.Write<u16>(ppc_state.gpr[inst.RS], address);
  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::sthx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  interpreter.m_mmu.Write<u16>(ppc_state.gpr[inst.RS], Helper_Get_EA_X(ppc_state, inst));
}

// lswi - bizarro string instruction
// FIXME: Should rollback if a DSI occurs
void Interpreter::lswi(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  u32 EA = 0;
  if (inst.RA != 0)
    EA = ppc_state.gpr[inst.RA];

  if (ppc_state.msr.LE)
  {
    GenerateAlignmentException(ppc_state, EA);
    return;
  }

  u32 n = 32;
  if (inst.NB != 0)
    n = inst.NB;

  u32 r = u32{inst.RD} - 1;
  u32 i = 0;
  while (n > 0)
  {
    if (i == 0)
    {
      r++;
      r &= 31;
      ppc_state.gpr[r] = 0;
    }

    const u32 temp_value = interpreter.m_mmu.Read<u8>(EA) << (24 - i);
    if ((ppc_state.Exceptions & EXCEPTION_DSI) != 0)
    {
      return;
    }

    ppc_state.gpr[r] |= temp_value;

    i += 8;
    if (i == 32)
      i = 0;
    EA++;
    n--;
  }
}

void Interpreter::stswi(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  u32 EA = 0;
  if (inst.RA != 0)
    EA = ppc_state.gpr[inst.RA];

  if (ppc_state.msr.LE)
  {
    GenerateAlignmentException(ppc_state, EA);
    return;
  }

  Helper_StoreString(interpreter, EA, inst.NB == 0 ? 32 : inst.NB, inst.RS);
}

void Interpreter::stswx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 EA = Helper_Get_EA_X(ppc_state, inst);

  if (ppc_state.msr.LE)
  {
    GenerateAlignmentException(ppc_state, EA);
    return;
  }

  Helper_StoreString(interpreter, EA, u8(ppc_state.xer_stringctrl), inst.RS);
}

void Interpreter::Helper_StoreString(Interpreter& interpreter, const u32 EA, u32 n, u32 r)
{
  // Helper for stswi/stswx, the oddball store string instructions.
  //
  // If we ask the MMU code to write to uncached memory and the start or end address isn't divisible
  // by 4, it results in surrounding bytes getting overwritten. stswi/stswx should never trigger
  // this behavior, so we need to be careful to only use 32-bit writes with proper alignment here.
  //
  // TODO: How should DSI exceptions in the middle of the instruction be handled?

  auto& ppc_state = interpreter.m_ppc_state;

  const u32 misalignment_bytes = EA & 3;
  const u32 misalignment_bits = misalignment_bytes * 8;

  u32 current_address = EA & ~3;
  u64 current_value = 0;
  if (misalignment_bytes != 0)
  {
    // Handle misalignment at start
    current_value = interpreter.m_mmu.Read<u32>(current_address);
    if ((ppc_state.Exceptions & EXCEPTION_DSI) != 0)
      return;
    current_value <<= misalignment_bits;
    current_value &= 0xFFFF'FFFF'0000'0000;
    n += misalignment_bytes;
  }

  while (n >= 4)
  {
    current_value |= ppc_state.gpr[r];
    interpreter.m_mmu.Write<u32>(static_cast<u32>(current_value >> misalignment_bits),
                                 current_address);
    if ((ppc_state.Exceptions & EXCEPTION_DSI) != 0)
      return;

    current_value <<= 32;
    current_address += 4;
    n -= 4;
    r = (r + 1) & 0x1f;  // wrap
  }

  if (n != 0)
  {
    // Handle misalignment at end
    if (n > misalignment_bytes)
    {
      current_value |= ppc_state.gpr[r];
      current_value <<= (n - misalignment_bytes) * 8;
    }
    else
    {
      current_value >>= (misalignment_bytes - n) * 8;
    }
    current_value &= 0xFFFF'FFFF'0000'0000;
    current_value |= (interpreter.m_mmu.Read<u32>(current_address) << (n * 8)) & 0xFFFF'FFFF;
    if ((ppc_state.Exceptions & EXCEPTION_DSI) != 0)
      return;
    interpreter.m_mmu.Write<u32>(static_cast<u32>(current_value >> (n * 8)), current_address);
  }
}

void Interpreter::stwbrx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_X(ppc_state, inst);

  interpreter.m_mmu.Write_U32_Swap(ppc_state.gpr[inst.RS], address);
}

// lwarx and stwcx. between the guest's threads, which are host threads: lwarx remembers the word
// it loaded, and stwcx. stores only if that word is still in memory, with an atomic compare and
// swap. A store of the same value by another thread in between goes unnoticed, which the code
// using lwarx and stwcx. (a compare and swap, an atomic add or a lock) does not depend on.

void Interpreter::lwarx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_X(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  const u32 raw = interpreter.m_mmu.ReadRaw32(address);
  ppc_state.gpr[inst.RD] = PowerPC::MMU::FromBigEndian(raw);
  ppc_state.reserve = true;
  ppc_state.reserve_address = address;
  ppc_state.reserve_value = raw;
}

// Stores Word Conditional indeXed
void Interpreter::stwcxd(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_X(ppc_state, inst);

  if ((address & 0b11) != 0)
  {
    GenerateAlignmentException(ppc_state, address);
    return;
  }

  // The reservation is gone after any stwcx., whether it stored or not.
  bool stored = false;
  if (ppc_state.reserve && address == ppc_state.reserve_address)
  {
    stored = interpreter.m_mmu.CompareAndSwapRaw32(
        address, ppc_state.reserve_value, PowerPC::MMU::FromBigEndian(ppc_state.gpr[inst.RS]));
  }
  ppc_state.reserve = false;

  ppc_state.cr.SetField(0, (stored ? 2 : 0) | ppc_state.GetXER_SO());
}

void Interpreter::stwux(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_UX(ppc_state, inst);

  interpreter.m_mmu.Write<u32>(ppc_state.gpr[inst.RS], address);
  if (!(ppc_state.Exceptions & EXCEPTION_DSI))
  {
    ppc_state.gpr[inst.RA] = address;
  }
}

void Interpreter::stwx(Interpreter& interpreter, UGeckoInstruction inst)
{
  auto& ppc_state = interpreter.m_ppc_state;
  const u32 address = Helper_Get_EA_X(ppc_state, inst);

  interpreter.m_mmu.Write<u32>(ppc_state.gpr[inst.RS], address);
}

void Interpreter::sync(Interpreter& interpreter, UGeckoInstruction inst)
{
  // sync and lwsync: the loads and stores before it are done for other threads before the ones
  // after it
  std::atomic_thread_fence(std::memory_order_seq_cst);
}

void Interpreter::tlbie(Interpreter& interpreter, UGeckoInstruction inst)
{
  // Supervisor only
  GenerateProgramException(interpreter.m_ppc_state, ProgramExceptionCause::PrivilegedInstruction);
}

void Interpreter::tlbsync(Interpreter& interpreter, UGeckoInstruction inst)
{
  // Supervisor only
  GenerateProgramException(interpreter.m_ppc_state, ProgramExceptionCause::PrivilegedInstruction);
}
