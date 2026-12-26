// Copyright 2014 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/Jit64Common/TrampolineCache.h"

#include "Common/CommonTypes.h"
#include "Common/MsgHandler.h"
#include "Common/x64ABI.h"
#include "Common/x64Emitter.h"
#include "Core/PowerPC/Jit64/Jit.h"
#include "Core/PowerPC/Jit64Common/Jit64Constants.h"
#include "Core/PowerPC/Jit64Common/TrampolineInfo.h"
#include "Core/PowerPC/MMU.h"

#ifdef _WIN32
#include <windows.h>
#endif

using namespace Gen;

void TrampolineCache::ClearCodeSpace()
{
  X64CodeBlock::ClearCodeSpace();
}

const u8* TrampolineCache::GenerateTrampoline(const TrampolineInfo& info)
{
  if (info.vectorAccess)
    return GenerateVectorTrampoline(info);
  if (info.clearDCacheLine)
    return GenerateDcbzTrampoline(info);

  if (info.read)
  {
    return GenerateReadTrampoline(info);
  }

  return GenerateWriteTrampoline(info);
}

const u8* TrampolineCache::GenerateVectorTrampoline(const TrampolineInfo& info)
{
  if (GetSpaceLeft() < 1024)
    PanicAlertFmt("Trampoline cache full");

  const u8* const trampoline = GetCodePtr();
  FlushPCBeforeSlowAccess();
  ABI_PushRegistersAndAdjustStack(info.registersInUse, 0);
  if (info.op_reg != ABI_PARAM2)
    MOV(32, R(ABI_PARAM2), R(info.op_reg));
  MOV(64, R(ABI_PARAM3),
      Imm64(reinterpret_cast<u64>(&m_jit.m_ppc_state.vr[info.vectorReg])));
  MOV(64, R(ABI_PARAM1), Imm64(reinterpret_cast<u64>(&m_jit.m_mmu)));
  if (info.read)
    ABI_CallFunction(PowerPC::ReadVectorFromJit);
  else
    ABI_CallFunction(PowerPC::WriteVectorFromJit);
  ABI_PopRegistersAndAdjustStack(info.registersInUse, 0);
  MemoryExceptionCheck();
  JMP(info.start + info.len);
  return trampoline;
}

const u8* TrampolineCache::GenerateReadTrampoline(const TrampolineInfo& info)
{
  if (GetSpaceLeft() < 1024)
    PanicAlertFmt("Trampoline cache full");

  const u8* trampoline = GetCodePtr();

  SafeLoadToReg(info.op_reg, info.op_arg, info.accessSize << 3, info.offset, info.registersInUse,
                info.signExtend, info.flags | SAFE_LOADSTORE_FORCE_SLOW_ACCESS);

  JMP(info.start + info.len);
  return trampoline;
}

const u8* TrampolineCache::GenerateWriteTrampoline(const TrampolineInfo& info)
{
  if (GetSpaceLeft() < 1024)
    PanicAlertFmt("Trampoline cache full");

  const u8* trampoline = GetCodePtr();

  SafeWriteRegToReg(info.op_arg, info.op_reg, info.accessSize << 3, info.offset,
                    info.registersInUse, info.flags | SAFE_LOADSTORE_FORCE_SLOW_ACCESS);

  JMP(info.start + info.len);
  return trampoline;
}

const u8* TrampolineCache::GenerateDcbzTrampoline(const TrampolineInfo& info)
{
  if (GetSpaceLeft() < 1024)
    PanicAlertFmt("Trampoline cache full");

  const u8* trampoline = GetCodePtr();

  FlushPCBeforeSlowAccess();
  ABI_PushRegistersAndAdjustStack(info.registersInUse, 0);
  ABI_CallFunctionPR(PowerPC::ClearDCacheLineFromJit, &m_jit.m_mmu, RSCRATCH);
  ABI_PopRegistersAndAdjustStack(info.registersInUse, 0);
  MemoryExceptionCheck();

  JMP(info.start + info.len);
  return trampoline;
}
