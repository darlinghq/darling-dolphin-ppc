# Copyright (C) 2026 Lubos Dolezel
# SPDX-License-Identifier: GPL-2.0-or-later

cmake_minimum_required(VERSION 3.20)
project(darling-dolphin-ppc CXX)

find_package(fmt REQUIRED)

set(DOLPHIN_PPC_SOURCES
	Source/Core/Common/CommonFuncs.cpp
	Source/Core/Common/FloatUtils.cpp
	Source/Core/Common/LazyMemoryRegionBitSet.cpp
	Source/Core/Common/Logging/LogStub.cpp
	Source/Core/Common/MemArenaUnix.cpp
	Source/Core/Common/MemoryUtil.cpp
	Source/Core/Common/MsgHandler.cpp
	Source/Core/Common/StringUtil.cpp
	Source/Core/Common/Thread.cpp
	Source/Core/Core/PowerPC/CachedInterpreter/CachedInterpreter.cpp
	Source/Core/Core/PowerPC/CachedInterpreter/CachedInterpreterBlockCache.cpp
	Source/Core/Core/PowerPC/CachedInterpreter/CachedInterpreterEmitter.cpp
	Source/Core/Core/PowerPC/CodeInvalidation.cpp
	Source/Core/Core/PowerPC/CodeProtection.cpp
	Source/Core/Core/PowerPC/ConditionRegister.cpp
	Source/Core/Core/PowerPC/CoreType.cpp
	Source/Core/Core/PowerPC/CPUContext.cpp
	Source/Core/Core/PowerPC/HostFault.cpp
	Source/Core/Core/PowerPC/MMU.cpp
	Source/Core/Core/PowerPC/PowerPC.cpp
	Source/Core/Core/PowerPC/PPCAnalyst.cpp
	Source/Core/Core/PowerPC/PPCTables.cpp
	Source/Core/Core/PowerPC/Interpreter/Interpreter.cpp
	Source/Core/Core/PowerPC/Interpreter/Interpreter_Branch.cpp
	Source/Core/Core/PowerPC/Interpreter/Interpreter_FloatingPoint.cpp
	Source/Core/Core/PowerPC/Interpreter/Interpreter_Integer.cpp
	Source/Core/Core/PowerPC/Interpreter/Interpreter_LoadStore.cpp
	Source/Core/Core/PowerPC/Interpreter/Interpreter_SystemRegisters.cpp
	Source/Core/Core/PowerPC/Interpreter/Interpreter_Tables.cpp
	Source/Core/Core/PowerPC/Interpreter/Interpreter_Vector.cpp
	Source/Core/Core/PowerPC/JitCommon/JitBase.cpp
	Source/Core/Core/PowerPC/JitCommon/JitCache.cpp
)

if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86[-_]64|AMD64|amd64")
	list(APPEND DOLPHIN_PPC_SOURCES
		Source/Core/Common/x64ABI.cpp
		Source/Core/Common/x64CPUDetect.cpp
		Source/Core/Common/x64Emitter.cpp
		Source/Core/Common/x64FPURoundMode.cpp
		Source/Core/Core/PowerPC/Jit64/Jit.cpp
		Source/Core/Core/PowerPC/Jit64/Jit64_Tables.cpp
		Source/Core/Core/PowerPC/Jit64/Jit_Branch.cpp
		Source/Core/Core/PowerPC/Jit64/Jit_FloatingPoint.cpp
		Source/Core/Core/PowerPC/Jit64/Jit_Integer.cpp
		Source/Core/Core/PowerPC/Jit64/Jit_LoadStore.cpp
		Source/Core/Core/PowerPC/Jit64/Jit_LoadStoreFloating.cpp
		Source/Core/Core/PowerPC/Jit64/Jit_Vector.cpp
		Source/Core/Core/PowerPC/Jit64/Jit_SystemRegisters.cpp
		Source/Core/Core/PowerPC/Jit64/JitAsm.cpp
		Source/Core/Core/PowerPC/Jit64/RegCache/FPURegCache.cpp
		Source/Core/Core/PowerPC/Jit64/RegCache/GPRRegCache.cpp
		Source/Core/Core/PowerPC/Jit64/RegCache/JitRegCache.cpp
		Source/Core/Core/PowerPC/Jit64Common/BlockCache.cpp
		Source/Core/Core/PowerPC/Jit64Common/ConstantPool.cpp
		Source/Core/Core/PowerPC/Jit64Common/EmuCodeBlock.cpp
		Source/Core/Core/PowerPC/Jit64Common/FarCodeCache.cpp
		Source/Core/Core/PowerPC/Jit64Common/Jit64AsmCommon.cpp
		Source/Core/Core/PowerPC/Jit64Common/TrampolineCache.cpp
		Source/Core/Core/PowerPC/JitCommon/ConstantPropagation.cpp
		Source/Core/Core/PowerPC/JitCommon/DivUtils.cpp
	)
elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
	list(APPEND DOLPHIN_PPC_SOURCES
		Source/Core/Common/Arm64Emitter.cpp
		Source/Core/Common/Arm64FPURoundMode.cpp
		Source/Core/Core/PowerPC/JitArm64/Jit.cpp
		Source/Core/Core/PowerPC/JitArm64/JitArm64_BackPatch.cpp
		Source/Core/Core/PowerPC/JitArm64/JitArm64_Branch.cpp
		Source/Core/Core/PowerPC/JitArm64/JitArm64Cache.cpp
		Source/Core/Core/PowerPC/JitArm64/JitArm64_FloatingPoint.cpp
		Source/Core/Core/PowerPC/JitArm64/JitArm64_Integer.cpp
		Source/Core/Core/PowerPC/JitArm64/JitArm64_LoadStore.cpp
		Source/Core/Core/PowerPC/JitArm64/JitArm64_LoadStoreFloating.cpp
		Source/Core/Core/PowerPC/JitArm64/JitArm64_RegCache.cpp
		Source/Core/Core/PowerPC/JitArm64/JitArm64_SystemRegisters.cpp
		Source/Core/Core/PowerPC/JitArm64/JitArm64_Tables.cpp
		Source/Core/Core/PowerPC/JitArm64/JitAsm.cpp
		Source/Core/Core/PowerPC/JitArm64/Jit_Util.cpp
		Source/Core/Core/PowerPC/JitCommon/ConstantPropagation.cpp
		Source/Core/Core/PowerPC/JitCommon/DivUtils.cpp
	)
else()
	message(FATAL_ERROR "darling-dolphin-ppc: no floating-point mode code for ${CMAKE_SYSTEM_PROCESSOR}")
endif()

# Linked into a shared library (Darling's emulator backend), so position independent.
add_library(dolphin-ppc STATIC ${DOLPHIN_PPC_SOURCES})
set_target_properties(dolphin-ppc PROPERTIES
	CXX_STANDARD 23
	CXX_STANDARD_REQUIRED ON
	CXX_EXTENSIONS OFF
	POSITION_INDEPENDENT_CODE ON
)
# A guest fmul and fadd each round; the compiler must not fuse them into one rounding.
target_compile_options(dolphin-ppc PRIVATE -ffp-contract=off)
# BitField writes through `this`; with type-based aliasing GCC keeps stale FPSCR words. Public so consumers match.
target_compile_options(dolphin-ppc PUBLIC -fno-strict-aliasing)
target_link_libraries(dolphin-ppc PUBLIC fmt::fmt)
target_include_directories(dolphin-ppc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/Source/Core)
if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86[-_]64|AMD64|amd64")
	# Dolphin's name for the host architecture
	target_compile_definitions(dolphin-ppc PUBLIC _M_X86_64=1)
elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
	target_compile_definitions(dolphin-ppc PUBLIC _M_ARM_64=1)
endif()

if (PROJECT_IS_TOP_LEVEL)
	include(CTest)
	if (BUILD_TESTING)
		add_subdirectory(Tests)
	endif()
endif()
