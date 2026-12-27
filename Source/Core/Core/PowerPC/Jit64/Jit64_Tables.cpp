// Copyright 2009 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/Jit64/Jit.h"

#include <array>

#include "Common/Assert.h"
#include "Core/PowerPC/Gekko.h"
#include "Core/PowerPC/PPCTables.h"
#include "Core/PowerPC/VectorOpcodes.h"

namespace
{
struct Jit64OpTemplate
{
  u32 opcode;
  Jit64::Instruction fn;
};

bool IsVectorFloatInstruction(UGeckoInstruction inst)
{
  const PowerPC::VectorOpInfo* const info = PowerPC::DecodeVectorOp(inst);
  if (info == nullptr || info->form == PowerPC::VectorForm::X)
    return false;
  if (info->form == PowerPC::VectorForm::VA)
  {
    const u32 op = inst.hex & 0x3f;
    return op == 46 || op == 47;
  }
  const u32 op = inst.hex & 0x3ff;
  switch (op)
  {
  case 10: case 74: case 1034: case 1098:
  case 266: case 330: case 394: case 458:
  case 522: case 586: case 650: case 714:
  case 778: case 842: case 906: case 970:
  case 198: case 454: case 710: case 966:
    return true;
  default:
    return false;
  }
}

constexpr std::array<Jit64OpTemplate, 50> s_primary_table{{
    {3, &Jit64::twX},              // twi
    {4, &Jit64::vector_op},        // AltiVec VX/VXR/VA forms
    {19, &Jit64::DynaRunTable19},  // RunTable19
    {31, &Jit64::DynaRunTable31},  // RunTable31
    {59, &Jit64::DynaRunTable59},  // RunTable59
    {63, &Jit64::DynaRunTable63},  // RunTable63
    {16, &Jit64::bcx},             // bcx
    {18, &Jit64::bx},              // bx
    {17, &Jit64::sc},              // sc

    {7, &Jit64::mulli},     // mulli
    {8, &Jit64::subfic},    // subfic
    {10, &Jit64::cmpXX},    // cmpli
    {11, &Jit64::cmpXX},    // cmpi
    {12, &Jit64::reg_imm},  // addic
    {13, &Jit64::reg_imm},  // addic_rc
    {14, &Jit64::reg_imm},  // addi
    {15, &Jit64::reg_imm},  // addis

    {20, &Jit64::rlwimix},  // rlwimix
    {21, &Jit64::rlwinmx},  // rlwinmx
    {23, &Jit64::rlwnmx},   // rlwnmx

    {24, &Jit64::reg_imm},  // ori
    {25, &Jit64::reg_imm},  // oris
    {26, &Jit64::reg_imm},  // xori
    {27, &Jit64::reg_imm},  // xoris
    {28, &Jit64::reg_imm},  // andi_rc
    {29, &Jit64::reg_imm},  // andis_rc

    {32, &Jit64::lXXx},  // lwz
    {33, &Jit64::lXXx},  // lwzu
    {34, &Jit64::lXXx},  // lbz
    {35, &Jit64::lXXx},  // lbzu
    {40, &Jit64::lXXx},  // lhz
    {41, &Jit64::lXXx},  // lhzu
    {42, &Jit64::lXXx},  // lha
    {43, &Jit64::lXXx},  // lhau

    {44, &Jit64::stX},  // sth
    {45, &Jit64::stX},  // sthu
    {36, &Jit64::stX},  // stw
    {37, &Jit64::stX},  // stwu
    {38, &Jit64::stX},  // stb
    {39, &Jit64::stX},  // stbu

    {46, &Jit64::lmw},   // lmw
    {47, &Jit64::stmw},  // stmw

    {48, &Jit64::lfXXX},   // lfs
    {49, &Jit64::lfXXX},   // lfsu
    {50, &Jit64::lfXXX},   // lfd
    {51, &Jit64::lfXXX},   // lfdu
    {52, &Jit64::stfXXX},  // stfs
    {53, &Jit64::stfXXX},  // stfsu
    {54, &Jit64::stfXXX},  // stfd
    {55, &Jit64::stfXXX},  // stfdu
}};

constexpr std::array<Jit64OpTemplate, 12> s_table19{{
    {528, &Jit64::bcctrx},  // bcctrx
    {16, &Jit64::bclrx},    // bclrx
    {257, &Jit64::crXXX},   // crand
    {129, &Jit64::crXXX},  // crandc
    {289, &Jit64::crXXX},  // creqv
    {225, &Jit64::crXXX},  // crnand
    {33, &Jit64::crXXX},   // crnor
    {449, &Jit64::crXXX},  // cror
    {417, &Jit64::crXXX},  // crorc
    {193, &Jit64::crXXX},  // crxor

    {0, &Jit64::mcrf},  // mcrf

    {150, &Jit64::isync},  // isync
}};

constexpr std::array<Jit64OpTemplate, 107> s_table31{{
    {4, &Jit64::twX},         // tw
    {266, &Jit64::addx},      // addx
    {778, &Jit64::addx},      // addox
    {10, &Jit64::addx},       // addcx
    {522, &Jit64::addx},      // addcox
    {138, &Jit64::arithXex},  // addex
    {650, &Jit64::arithXex},  // addeox
    {234, &Jit64::arithXex},  // addmex
    {746, &Jit64::arithXex},  // addmeox
    {202, &Jit64::arithXex},  // addzex
    {714, &Jit64::arithXex},  // addzeox
    {491, &Jit64::divwx},     // divwx
    {1003, &Jit64::divwx},    // divwox
    {459, &Jit64::divwux},    // divwux
    {971, &Jit64::divwux},    // divwuox
    {75, &Jit64::mulhwXx},    // mulhwx
    {11, &Jit64::mulhwXx},    // mulhwux
    {235, &Jit64::mullwx},    // mullwx
    {747, &Jit64::mullwx},    // mullwox
    {104, &Jit64::negx},      // negx
    {616, &Jit64::negx},      // negox
    {40, &Jit64::subfx},      // subfx
    {552, &Jit64::subfx},     // subfox
    {8, &Jit64::subfx},       // subfcx
    {520, &Jit64::subfx},     // subfcox
    {136, &Jit64::arithXex},  // subfex
    {648, &Jit64::arithXex},  // subfeox
    {232, &Jit64::arithXex},  // subfmex
    {744, &Jit64::arithXex},  // subfmeox
    {200, &Jit64::arithXex},  // subfzex
    {712, &Jit64::arithXex},  // subfzeox

    {28, &Jit64::boolX},    // andx
    {60, &Jit64::boolX},    // andcx
    {444, &Jit64::boolX},   // orx
    {124, &Jit64::boolX},   // norx
    {316, &Jit64::boolX},   // xorx
    {412, &Jit64::boolX},   // orcx
    {476, &Jit64::boolX},   // nandx
    {284, &Jit64::boolX},   // eqvx
    {0, &Jit64::cmpXX},     // cmp
    {32, &Jit64::cmpXX},    // cmpl
    {26, &Jit64::cntlzwx},  // cntlzwx
    {922, &Jit64::extsXx},  // extshx
    {954, &Jit64::extsXx},  // extsbx
    {536, &Jit64::srwx},    // srwx
    {792, &Jit64::srawx},   // srawx
    {824, &Jit64::srawix},  // srawix
    {24, &Jit64::slwx},     // slwx

    {19, &Jit64::mfcr},    // mfcr
    {144, &Jit64::mtcrf},  // mtcrf
    {339, &Jit64::mfspr},  // mfspr
    {371, &Jit64::mftb},   // mftb
    {467, &Jit64::mtspr},  // mtspr
    {512, &Jit64::mcrxr},  // mcrxr

    {23, &Jit64::lXXx},   // lwzx
    {55, &Jit64::lXXx},   // lwzux
    {279, &Jit64::lXXx},  // lhzx
    {311, &Jit64::lXXx},  // lhzux
    {343, &Jit64::lXXx},  // lhax
    {375, &Jit64::lXXx},  // lhaux
    {87, &Jit64::lXXx},   // lbzx
    {119, &Jit64::lXXx},  // lbzux
    {534, &Jit64::lXXx},  // lwbrx
    {790, &Jit64::lXXx},  // lhbrx

    {151, &Jit64::stXx},  // stwx
    {183, &Jit64::stXx},  // stwux
    {407, &Jit64::stXx},  // sthx
    {439, &Jit64::stXx},  // sthux
    {215, &Jit64::stXx},  // stbx
    {247, &Jit64::stXx},  // stbux
    {662, &Jit64::stXx},  // stwbrx
    {918, &Jit64::stXx},  // sthbrx

    {982, &Jit64::icbi},       // icbi
    {1014, &Jit64::dcbz},      // dcbz
    {54, &Jit64::DoNothing},   // dcbst
    {86, &Jit64::DoNothing},   // dcbf
    {246, &Jit64::DoNothing},  // dcbtst
    {278, &Jit64::DoNothing},  // dcbt
    {758, &Jit64::DoNothing},  // dcba

    {598, &Jit64::sync},    // sync
    {854, &Jit64::sync},    // eieio
    {20, &Jit64::lwarx},    // lwarx
    {150, &Jit64::stwcxd},  // stwcxd

    {535, &Jit64::lfXXX},   // lfsx
    {567, &Jit64::lfXXX},   // lfsux
    {599, &Jit64::lfXXX},   // lfdx
    {631, &Jit64::lfXXX},   // lfdux
    {663, &Jit64::stfXXX},  // stfsx
    {695, &Jit64::stfXXX},  // stfsux
    {727, &Jit64::stfXXX},  // stfdx
    {759, &Jit64::stfXXX},  // stfdux
    {983, &Jit64::stfiwx},  // stfiwx

    {7, &Jit64::vector_op},    // lvebx
    {39, &Jit64::vector_op},   // lvehx
    {71, &Jit64::vector_op},   // lvewx
    {6, &Jit64::vector_op},    // lvsl
    {38, &Jit64::vector_op},   // lvsr
    {103, &Jit64::vector_op},  // lvx
    {359, &Jit64::vector_op},  // lvxl
    {135, &Jit64::vector_op},  // stvebx
    {167, &Jit64::vector_op},  // stvehx
    {199, &Jit64::vector_op},  // stvewx
    {231, &Jit64::vector_op},  // stvx
    {487, &Jit64::vector_op},  // stvxl
    {342, &Jit64::vector_op},  // dst/dstt
    {374, &Jit64::vector_op},  // dstst/dststt
    {822, &Jit64::vector_op},  // dss/dssall
}};

// Single-precision FP arithmetic (fadds, fsubs, fmuls, fdivs, fmadds, fmsubs, fnmadds, fnmsubs,
// fsqrts) uses a guarded native fast path for Rc=0 finite inputs and results inside the normal
// single range (FMA support required for the fused ops) and falls back to the interpreter
// otherwise. fres stays on fallback: exact FPSCR and -0.0 ZX parity require interpreter semantics.
constexpr std::array<Jit64OpTemplate, 9> s_table59{{
    {18, &Jit64::fp_arith_single},  // fdivsx
    {20, &Jit64::fp_arith_single},  // fsubsx
    {21, &Jit64::fp_arith_single},  // faddsx
    {22, &Jit64::fp_arith_single},  // fsqrtsx
    {25, &Jit64::fp_arith_single},  // fmulsx
    {28, &Jit64::fp_arith_single},  // fmsubsx
    {29, &Jit64::fp_arith_single},  // fmaddsx
    {30, &Jit64::fp_arith_single},  // fnmsubsx
    {31, &Jit64::fp_arith_single},  // fnmaddsx
}};

// fcmpu/fcmpo run natively unless an operand is a NaN (VXSNAN/VXVC). frsp runs natively for zero
// and finite operands from the smallest single normal up to below 2^127 (no OX or UX possible),
// and fctiw/fctiwz for zero and normal operands of magnitude below 2^31 - 1. Every other operand
// falls back before any state changes (VXSNAN/VXCVI, NI flushing, VE=1 untouched fD).
constexpr std::array<Jit64OpTemplate, 15> s_table63{{
    {0, &Jit64::fcmpX},     // fcmpu
    {12, &Jit64::frspx},    // frspx
    {14, &Jit64::fctiwx},   // fctiwx
    {15, &Jit64::fctiwx},   // fctiwzx
    {32, &Jit64::fcmpX},    // fcmpo
    {38, &Jit64::mtfsb1x},  // mtfsb1x
    {40, &Jit64::fsign},    // fnegx
    {64, &Jit64::mcrfs},    // mcrfs
    {70, &Jit64::mtfsb0x},  // mtfsb0x
    {72, &Jit64::fmrx},     // fmrx
    {134, &Jit64::mtfsfix}, // mtfsfix
    {136, &Jit64::fsign},   // fnabsx
    {264, &Jit64::fsign},   // fabsx
    {583, &Jit64::mffsx},   // mffsx
    {711, &Jit64::mtfsfx},  // mtfsfx
}};

// Double-precision FP arithmetic (fadd, fsub, fmul, fdiv, fmadd, fmsub, fnmadd, fnmsub, fsqrt)
// uses a guarded native fast path for Rc=0 finite inputs (nonzero divisor for fdiv, non-negative
// or -0.0 for fsqrt, FMA support required for FMA ops) and falls back to the interpreter otherwise.
// frsqrte stays on fallback for exact FPSCR and VE=1/ZE=1 fD parity.
constexpr std::array<Jit64OpTemplate, 10> s_table63_2{{
    {18, &Jit64::fp_arith_double},  // fdivx
    {20, &Jit64::fp_arith_double},  // fsubx
    {21, &Jit64::fp_arith_double},  // faddx
    {22, &Jit64::fsqrtx},           // fsqrtx
    {23, &Jit64::fselx},            // fselx
    {25, &Jit64::fp_arith_double},  // fmulx
    {28, &Jit64::fmadd_double},     // fmsubx
    {29, &Jit64::fmadd_double},     // fmaddx
    {30, &Jit64::fmadd_double},     // fnmsubx
    {31, &Jit64::fmadd_double},     // fnmaddx
}};

constexpr std::array<Jit64::Instruction, 64> s_dyna_op_table = []() consteval {
  std::array<Jit64::Instruction, 64> table{};
  table.fill(&Jit64::FallBackToInterpreter);

  for (auto& tpl : s_primary_table)
  {
    ASSERT(table[tpl.opcode] == &Jit64::FallBackToInterpreter);
    table[tpl.opcode] = tpl.fn;
  }

  return table;
}();

constexpr std::array<Jit64::Instruction, 1024> s_dyna_op_table19 = []() consteval {
  std::array<Jit64::Instruction, 1024> table{};
  table.fill(&Jit64::FallBackToInterpreter);

  for (const auto& tpl : s_table19)
  {
    ASSERT(table[tpl.opcode] == &Jit64::FallBackToInterpreter);
    table[tpl.opcode] = tpl.fn;
  }

  return table;
}();

constexpr std::array<Jit64::Instruction, 1024> s_dyna_op_table31 = []() consteval {
  std::array<Jit64::Instruction, 1024> table{};
  table.fill(&Jit64::FallBackToInterpreter);

  for (const auto& tpl : s_table31)
  {
    ASSERT(table[tpl.opcode] == &Jit64::FallBackToInterpreter);
    table[tpl.opcode] = tpl.fn;
  }

  return table;
}();

constexpr std::array<Jit64::Instruction, 32> s_dyna_op_table59 = []() consteval {
  std::array<Jit64::Instruction, 32> table{};
  table.fill(&Jit64::FallBackToInterpreter);

  for (const auto& tpl : s_table59)
  {
    ASSERT(table[tpl.opcode] == &Jit64::FallBackToInterpreter);
    table[tpl.opcode] = tpl.fn;
  }

  return table;
}();

constexpr std::array<Jit64::Instruction, 1024> s_dyna_op_table63 = []() consteval {
  std::array<Jit64::Instruction, 1024> table{};
  table.fill(&Jit64::FallBackToInterpreter);

  for (const auto& tpl : s_table63)
  {
    ASSERT(table[tpl.opcode] == &Jit64::FallBackToInterpreter);
    table[tpl.opcode] = tpl.fn;
  }

  for (u32 i = 0; i < 32; i++)
  {
    const u32 fill = i << 5;
    for (const auto& tpl : s_table63_2)
    {
      const u32 op = fill + tpl.opcode;
      ASSERT(table[op] == &Jit64::FallBackToInterpreter);
      table[op] = tpl.fn;
    }
  }

  return table;
}();

}  // Anonymous namespace

void Jit64::DynaRunTable19(UGeckoInstruction inst)
{
  (this->*s_dyna_op_table19[inst.SUBOP10])(inst);
}

void Jit64::DynaRunTable31(UGeckoInstruction inst)
{
  (this->*s_dyna_op_table31[inst.SUBOP10])(inst);
}

void Jit64::DynaRunTable59(UGeckoInstruction inst)
{
  (this->*s_dyna_op_table59[inst.SUBOP5])(inst);
}

void Jit64::DynaRunTable63(UGeckoInstruction inst)
{
  (this->*s_dyna_op_table63[inst.SUBOP10])(inst);
}

void Jit64::CompileInstruction(PPCAnalyst::CodeOp& op)
{
  if (!IsVectorFloatInstruction(op.inst))
    LeaveVectorFloatMode();
  m_fell_back = false;
  (this->*s_dyna_op_table[op.inst.OPCD])(op.inst);

  // The interpreter raises the privileged-instruction exception (plan section 3); sc raises its own
  ASSERT_MSG(DYNA_REC, !(op.opinfo->flags & FL_PRIVILEGED) || m_fell_back,
             "A privileged instruction must run in the interpreter");
  ASSERT_MSG(DYNA_REC, op.inst.OPCD != 17 || !m_fell_back, "sc must not run in the interpreter");
  // The analyzer ends the block at such an op and the closing exit is written only for a broken
  // block, so a native row has to write its own exit (sc and isync do). A branch writes its exits
  // too, or the analyzer carried the block on past it (a followed or a conditional branch).
  ASSERT_MSG(DYNA_REC,
             !(op.opinfo->flags & FL_ENDBLOCK) || m_fell_back || op.inst.OPCD == 17 ||
                 op.inst.OPCD == 3 || (op.inst.OPCD == 31 && op.inst.SUBOP10 == 4) ||
                 op.opinfo->type == ::OpType::Branch ||
                 op.opinfo->type == ::OpType::InstructionCache,
             "A native op that ends the block must write its own exit");

  PPCTables::CountInstructionCompile(op.opinfo, js.compilerPC);
}
