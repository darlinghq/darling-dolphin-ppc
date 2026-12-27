// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>

#include "Common/CommonTypes.h"
#include "Core/PowerPC/Gekko.h"

namespace PowerPC
{
enum class VectorForm : u8
{
  VX,
  VXR,
  VA,
  X,
};

enum VectorOpFlags : u8
{
  VECTOR_NONE = 0,
  VECTOR_LOAD = 1 << 0,
  VECTOR_STORE = 1 << 1,
  VECTOR_HINT = 1 << 2,
  VECTOR_ADDRESS = 1 << 3,  // reads rA and rB, without an access of memory
};

struct VectorOpInfo
{
  const char* name;
  u16 opcode;
  VectorForm form;
  u8 flags = VECTOR_NONE;
};

// Decimal extended opcodes from Appendix A of the AltiVec Technology Programming Environments
// Manual, Revision 3. VXR opcodes omit Rc (instruction bit 10) here.
inline constexpr std::array<VectorOpInfo, 159> s_vector_ops{{
    VectorOpInfo{"vaddubm", 0, VectorForm::VX},
    {"vadduhm", 64, VectorForm::VX}, {"vadduwm", 128, VectorForm::VX},
    {"vaddubs", 512, VectorForm::VX}, {"vadduhs", 576, VectorForm::VX},
    {"vadduws", 640, VectorForm::VX}, {"vaddsbs", 768, VectorForm::VX},
    {"vaddshs", 832, VectorForm::VX}, {"vaddsws", 896, VectorForm::VX},
    {"vaddcuw", 384, VectorForm::VX}, {"vsububm", 1024, VectorForm::VX},
    {"vsubuhm", 1088, VectorForm::VX}, {"vsubuwm", 1152, VectorForm::VX},
    {"vsububs", 1536, VectorForm::VX}, {"vsubuhs", 1600, VectorForm::VX},
    {"vsubuws", 1664, VectorForm::VX}, {"vsubsbs", 1792, VectorForm::VX},
    {"vsubshs", 1856, VectorForm::VX}, {"vsubsws", 1920, VectorForm::VX},
    {"vsubcuw", 1408, VectorForm::VX},

    {"vavgub", 1026, VectorForm::VX}, {"vavguh", 1090, VectorForm::VX},
    {"vavguw", 1154, VectorForm::VX}, {"vavgsb", 1282, VectorForm::VX},
    {"vavgsh", 1346, VectorForm::VX}, {"vavgsw", 1410, VectorForm::VX},
    {"vmaxub", 2, VectorForm::VX}, {"vmaxuh", 66, VectorForm::VX},
    {"vmaxuw", 130, VectorForm::VX}, {"vmaxsb", 258, VectorForm::VX},
    {"vmaxsh", 322, VectorForm::VX}, {"vmaxsw", 386, VectorForm::VX},
    {"vminub", 514, VectorForm::VX}, {"vminuh", 578, VectorForm::VX},
    {"vminuw", 642, VectorForm::VX}, {"vminsb", 770, VectorForm::VX},
    {"vminsh", 834, VectorForm::VX}, {"vminsw", 898, VectorForm::VX},

    {"vcmpequb", 6, VectorForm::VXR}, {"vcmpequh", 70, VectorForm::VXR},
    {"vcmpequw", 134, VectorForm::VXR}, {"vcmpgtub", 518, VectorForm::VXR},
    {"vcmpgtuh", 582, VectorForm::VXR}, {"vcmpgtuw", 646, VectorForm::VXR},
    {"vcmpgtsb", 774, VectorForm::VXR}, {"vcmpgtsh", 838, VectorForm::VXR},
    {"vcmpgtsw", 902, VectorForm::VXR},

    {"vand", 1028, VectorForm::VX}, {"vandc", 1092, VectorForm::VX},
    {"vor", 1156, VectorForm::VX}, {"vxor", 1220, VectorForm::VX},
    {"vnor", 1284, VectorForm::VX}, {"vrlb", 4, VectorForm::VX},
    {"vrlh", 68, VectorForm::VX}, {"vrlw", 132, VectorForm::VX},
    {"vslb", 260, VectorForm::VX}, {"vslh", 324, VectorForm::VX},
    {"vslw", 388, VectorForm::VX}, {"vsrb", 516, VectorForm::VX},
    {"vsrh", 580, VectorForm::VX}, {"vsrw", 644, VectorForm::VX},
    {"vsrab", 772, VectorForm::VX}, {"vsrah", 836, VectorForm::VX},
    {"vsraw", 900, VectorForm::VX}, {"vsl", 452, VectorForm::VX},
    {"vsr", 708, VectorForm::VX}, {"vslo", 1036, VectorForm::VX},
    {"vsro", 1100, VectorForm::VX},

    {"vmuloub", 8, VectorForm::VX}, {"vmulouh", 72, VectorForm::VX},
    {"vmulosb", 264, VectorForm::VX}, {"vmulosh", 328, VectorForm::VX},
    {"vmuleub", 520, VectorForm::VX}, {"vmuleuh", 584, VectorForm::VX},
    {"vmulesb", 776, VectorForm::VX}, {"vmulesh", 840, VectorForm::VX},
    {"vmhaddshs", 32, VectorForm::VA}, {"vmhraddshs", 33, VectorForm::VA},
    {"vmladduhm", 34, VectorForm::VA}, {"vmsumubm", 36, VectorForm::VA},
    {"vmsummbm", 37, VectorForm::VA}, {"vmsumuhm", 38, VectorForm::VA},
    {"vmsumuhs", 39, VectorForm::VA}, {"vmsumshm", 40, VectorForm::VA},
    {"vmsumshs", 41, VectorForm::VA},

    {"vsumsws", 1928, VectorForm::VX}, {"vsum2sws", 1672, VectorForm::VX},
    {"vsum4ubs", 1544, VectorForm::VX}, {"vsum4sbs", 1800, VectorForm::VX},
    {"vsum4shs", 1608, VectorForm::VX},

    {"vmrghb", 12, VectorForm::VX}, {"vmrghh", 76, VectorForm::VX},
    {"vmrghw", 140, VectorForm::VX}, {"vmrglb", 268, VectorForm::VX},
    {"vmrglh", 332, VectorForm::VX}, {"vmrglw", 396, VectorForm::VX},
    {"vpkuhum", 14, VectorForm::VX}, {"vpkuwum", 78, VectorForm::VX},
    {"vpkuhus", 142, VectorForm::VX}, {"vpkuwus", 206, VectorForm::VX},
    {"vpkshus", 270, VectorForm::VX}, {"vpkswus", 334, VectorForm::VX},
    {"vpkshss", 398, VectorForm::VX}, {"vpkswss", 462, VectorForm::VX},
    {"vpkpx", 782, VectorForm::VX}, {"vupkhsb", 526, VectorForm::VX},
    {"vupkhsh", 590, VectorForm::VX}, {"vupklsb", 654, VectorForm::VX},
    {"vupklsh", 718, VectorForm::VX}, {"vupkhpx", 846, VectorForm::VX},
    {"vupklpx", 974, VectorForm::VX},
    {"vspltb", 524, VectorForm::VX}, {"vsplth", 588, VectorForm::VX},
    {"vspltw", 652, VectorForm::VX}, {"vspltisb", 780, VectorForm::VX},
    {"vspltish", 844, VectorForm::VX}, {"vspltisw", 908, VectorForm::VX},
    {"vperm", 43, VectorForm::VA}, {"vsel", 42, VectorForm::VA},
    {"vsldoi", 44, VectorForm::VA},

    {"vaddfp", 10, VectorForm::VX}, {"vsubfp", 74, VectorForm::VX},
    {"vmaxfp", 1034, VectorForm::VX}, {"vminfp", 1098, VectorForm::VX},
    {"vmaddfp", 46, VectorForm::VA}, {"vnmsubfp", 47, VectorForm::VA},
    {"vrefp", 266, VectorForm::VX}, {"vrsqrtefp", 330, VectorForm::VX},
    {"vexptefp", 394, VectorForm::VX}, {"vlogefp", 458, VectorForm::VX},
    {"vrfin", 522, VectorForm::VX}, {"vrfiz", 586, VectorForm::VX},
    {"vrfip", 650, VectorForm::VX}, {"vrfim", 714, VectorForm::VX},
    {"vcfux", 778, VectorForm::VX}, {"vcfsx", 842, VectorForm::VX},
    {"vctuxs", 906, VectorForm::VX}, {"vctsxs", 970, VectorForm::VX},
    {"vcmpeqfp", 198, VectorForm::VXR}, {"vcmpgefp", 454, VectorForm::VXR},
    {"vcmpgtfp", 710, VectorForm::VXR}, {"vcmpbfp", 966, VectorForm::VXR},
    {"mfvscr", 1540, VectorForm::VX}, {"mtvscr", 1604, VectorForm::VX},

    {"lvebx", 7, VectorForm::X, VECTOR_LOAD}, {"lvehx", 39, VectorForm::X, VECTOR_LOAD},
    {"lvewx", 71, VectorForm::X, VECTOR_LOAD}, {"lvsl", 6, VectorForm::X, VECTOR_ADDRESS},
    {"lvsr", 38, VectorForm::X, VECTOR_ADDRESS}, {"lvx", 103, VectorForm::X, VECTOR_LOAD},
    {"lvxl", 359, VectorForm::X, VECTOR_LOAD},
    {"stvebx", 135, VectorForm::X, VECTOR_STORE},
    {"stvehx", 167, VectorForm::X, VECTOR_STORE},
    {"stvewx", 199, VectorForm::X, VECTOR_STORE},
    {"stvx", 231, VectorForm::X, VECTOR_STORE},
    {"stvxl", 487, VectorForm::X, VECTOR_STORE},
    {"dst", 342, VectorForm::X, VECTOR_HINT}, {"dstst", 374, VectorForm::X, VECTOR_HINT},
    {"dss", 822, VectorForm::X, VECTOR_HINT},
}};

struct VectorDecodeTables
{
  std::array<const VectorOpInfo*, 2048> op4{};
  std::array<const VectorOpInfo*, 1024> op31{};
};

inline constexpr VectorDecodeTables s_vector_decode = []() consteval {
  VectorDecodeTables tables;
  for (const VectorOpInfo& op : s_vector_ops)
  {
    switch (op.form)
    {
    case VectorForm::VX:
      tables.op4[op.opcode] = &op;
      break;
    case VectorForm::VXR:
      tables.op4[op.opcode] = &op;
      tables.op4[op.opcode | 0x400] = &op;
      break;
    case VectorForm::VA:
      for (u16 operand = 0; operand < 32; ++operand)
        tables.op4[op.opcode | (operand << 6)] = &op;
      break;
    case VectorForm::X:
      tables.op31[op.opcode] = &op;
      break;
    }
  }
  return tables;
}();

inline const VectorOpInfo* DecodeVectorOp(UGeckoInstruction inst)
{
  if (inst.OPCD == 4)
    return s_vector_decode.op4[inst.hex & 0x7ff];
  if (inst.OPCD == 31)
    return s_vector_decode.op31[inst.SUBOP10];
  return nullptr;
}
}  // namespace PowerPC
