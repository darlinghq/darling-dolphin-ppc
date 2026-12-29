// Copyright (C) 2026 Lubos Dolezel
// SPDX-License-Identifier: GPL-2.0-or-later

// Runs short PowerPC instruction sequences through the interpreter and checks the results against
// the behaviour the PowerPC architecture defines for user mode ("PowerPC Microprocessor Family:
// The Programming Environments for 32-Bit Microprocessors").

#include <atomic>
#include <bit>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include "Common/CommonTypes.h"
#include "Common/FPURoundMode.h"
#include "Common/MsgHandler.h"
#include "Core/MachineContext.h"
#include "Core/PowerPC/CodeInvalidation.h"
#include "Core/PowerPC/CoreType.h"
#include "Core/PowerPC/CPUContext.h"
#include "Core/PowerPC/CodeProtection.h"
#include "Core/PowerPC/Host.h"
#include "Core/PowerPC/HostFault.h"
#include "Core/PowerPC/Interpreter/ExceptionUtils.h"
#include "Core/PowerPC/Interpreter/Interpreter.h"
#include "Core/PowerPC/JitCommon/JitBase.h"
#ifdef _M_X86_64
#include "Core/PowerPC/Jit64/Jit.h"
#endif
#ifdef _M_ARM_64
#include "Core/PowerPC/JitArm64/Jit.h"
#endif
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"
#include "PPCEncoding.h"

namespace
{
int s_failures = 0;

// The core every test runs on; main runs the tests once for each.
PowerPC::CoreType g_core = PowerPC::CoreType::Interpreter;
// Only the cached interpreter takes the code space size of CPUContext
bool Cached() { return g_core == PowerPC::CoreType::CachedInterpreter; }
// The cached interpreter and the JIT run blocks, and count and step in them
bool BlockBased() { return g_core != PowerPC::CoreType::Interpreter; }

// The layout the JITs address (upstream PowerPC.h). A field a JIT loads or stores with a sized
// instruction has that size and alignment; on x86_64 the hot ones are within the first 0x100 bytes.
#define OFFSET(member) offsetof(PowerPC::PowerPCState, member)
static_assert(OFFSET(pc) + 8 <= 260, "LDP and STP of pc and npc reach 260 bytes");
static_assert(OFFSET(gpr) + sizeof(PowerPC::PowerPCState::gpr) <= 260);
static_assert(OFFSET(stored_stack_pointer) % alignof(u8*) == 0);
static_assert(OFFSET(mem_ptr) % alignof(u8*) == 0);
static_assert(sizeof(PowerPC::PowerPCState::feature_flags) == 4 && OFFSET(feature_flags) % 4 == 0);
static_assert(sizeof(PowerPC::PowerPCState::downcount) == 4 && OFFSET(downcount) % 4 == 0);
static_assert(sizeof(PowerPC::PowerPCState::syscall_inst) == 4 && OFFSET(syscall_inst) % 4 == 0);
static_assert(OFFSET(spr) % 8 == 0, "JitArm64 loads TL and TU as one 64-bit word");
static_assert(OFFSET(ps) % 16 == 0);
#ifdef _M_X86_64
static_assert(OFFSET(stored_stack_pointer) < OFFSET(above_fits_in_first_0x100));
static_assert(OFFSET(feature_flags) < OFFSET(above_fits_in_first_0x100));
static_assert(OFFSET(downcount) < OFFSET(above_fits_in_first_0x100));
static_assert(OFFSET(syscall_inst) < OFFSET(above_fits_in_first_0x100));
static_assert(OFFSET(above_fits_in_first_0x100) <= 0x100);
#else
static_assert(OFFSET(ps) < 520, "AArch64 reaches ps with a scaled immediate");
#endif

#define CHECK_EQ(a, b)                                                                             \
  do                                                                                               \
  {                                                                                                \
    const auto va = (a);                                                                           \
    const auto vb = (b);                                                                           \
    if (!(va == vb))                                                                               \
    {                                                                                              \
      std::printf("%s:%d: %s == %s failed (0x%llx != 0x%llx)\n", __FILE__, __LINE__, #a, #b,      \
                  static_cast<unsigned long long>(va), static_cast<unsigned long long>(vb));       \
      s_failures++;                                                                                \
    }                                                                                              \
  } while (0)

// What the contexts made from now on interpret before they translate (CPUContext); main sets it for
// each run of the tests, and a test of the translated code or of what the core translates sets 0.
u32 g_interpreted_hits = 0;
class TranslateAtOnce
{
public:
  TranslateAtOnce() { CHECK_EQ(PowerPC::CPUContext::SetDefaultInterpretedHits(0), true); }
  ~TranslateAtOnce()
  {
    CHECK_EQ(PowerPC::CPUContext::SetDefaultInterpretedHits(g_interpreted_hits), true);
  }
};

constexpr u32 SC1 = 0x44000022;
constexpr u32 TRAP = 0x7fe00008;
constexpr u32 SPR_VRSAVE = 256;

constexpr u32 MEMORY_SIZE = 0x10000;
constexpr u32 CODE = 0x1000;
constexpr u32 DATA = 0x4000;  // reachable with li

class TestHost final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override
  {
    // The sc after the code of Machine::RunLoaded ends the run, and is not the code's own
    if (stop_pc != 0 && ppc_state.pc == stop_pc)
    {
      ppc_state.npc = stop_pc;
      stop_downcount = ppc_state.downcount;
      context->Stop();
      return;
    }
    syscalls++;
    last_sc = inst;
    last_r0 = ppc_state.gpr[0];
    sc_pc = ppc_state.pc;
    sc_npc = ppc_state.npc;
    sc_syscall_inst = ppc_state.syscall_inst;
    sc_exceptions = ppc_state.Exceptions;
    // A system call returns its result in r3.
    ppc_state.gpr[3] = ppc_state.gpr[3] + 1;
  }

  void Exception(PowerPC::PowerPCState& ppc_state) override
  {
    exceptions++;
    last_exception = ppc_state.Exceptions;
    last_srr1 = ppc_state.spr[SPR_SRR1];
    exception_pc = ppc_state.pc;
    ppc_state.Exceptions = 0;
    ppc_state.npc = ppc_state.pc + 4;
  }

  void Interrupt(PowerPC::PowerPCState& ppc_state) override
  {
    interrupts++;
    interrupt_pc = ppc_state.pc;
    interrupt_npc = ppc_state.npc;
    interrupt_r3 = ppc_state.gpr[3];
    if (interrupt_target != 0)
      ppc_state.npc = interrupt_target;
  }

  u64 TimeBase() override
  {
    // Called from inside the block of an mftb, so no poll comes between the request and the loop
    if (interrupt_on_time_base)
      context->GetInterpreter().RequestInterrupt();
    if (invalidator)
    {
      context->GetMMU().Write<u32>(invalidate_word, invalidate_address);
      invalidator->InvalidateCode(invalidate_address, 4);
    }
    return 0x0000000123456789ull;
  }

  void InvalidateInstructionCache(u32 address) override
  {
    icbis++;
    icbi_address = address;
  }

  PowerPC::CPUContext* context = nullptr;
  int interrupts = 0;
  u32 interrupt_pc = 0;
  u32 interrupt_npc = 0;
  u32 interrupt_target = 0;
  u32 interrupt_r3 = 0;
  bool interrupt_on_time_base = false;
  // When set, TimeBase stores invalidate_word at invalidate_address and has this context, another
  // thread of the process, invalidate it: the request is pending for this one from then on
  PowerPC::CPUContext* invalidator = nullptr;
  u32 invalidate_address = 0;
  u32 invalidate_word = 0;
  u32 stop_pc = 0;
  int icbis = 0;
  u32 icbi_address = 0;
  int syscalls = 0;
  int stop_downcount = 0;
  u32 last_sc = 0;
  u32 last_r0 = 0;
  // The state as the host saw it in its last SystemCall
  u32 sc_pc = 0;
  u32 sc_npc = 0;
  u32 sc_syscall_inst = 0;
  u32 sc_exceptions = 0;
  int exceptions = 0;
  u32 last_exception = 0;
  u32 last_srr1 = 0;
  u32 exception_pc = 0;
};

struct Machine
{
  // The memory is the guest's [top - MEMORY_SIZE, top); top 0 is the end of the address space. Code
  // starts at `code`. `code_size` is the cached core's code space.
  explicit Machine(u32 top = MEMORY_SIZE, u32 code = CODE,
                   size_t code_size = PowerPC::CPUContext::DEFAULT_CODE_SIZE)
      : memory(MEMORY_SIZE),
        context(reinterpret_cast<uintptr_t>(memory.data()) - (top - MEMORY_SIZE), g_core,
                code_size),
        state(context.GetPPCState()), mmu(context.GetMMU()), code_start(code)
  {
    Init();
  }
  // Another thread of the process of `other`, which shares its memory
  explicit Machine(Machine& other)
      : context(other.mmu.GetBase(), g_core), state(context.GetPPCState()), mmu(context.GetMMU())
  {
    Init();
  }

  void Init()
  {
    host.context = &context;
    context.SetHost(&host);
  }

  // Runs `code` from CODE until execution reaches its end.
  void Run(const std::vector<u32>& code, int max_steps = 10000)
  {
    Load(code);
    CHECK_EQ(RunLoaded(code.size(), max_steps), code_start + u32(code.size()) * 4);
  }

  // Writes `code` and an sc after it, which ends RunLoaded. A block-based core has translated what
  // was there before.
  void Load(const std::vector<u32>& code)
  {
    context.InvalidateCode(code_start, u32(code.size() + 1) * 4);
    for (size_t i = 0; i < code.size(); i++)
      mmu.Write<u32>(code[i], code_start + u32(i) * 4);
    mmu.Write<u32>(SC, code_start + u32(code.size()) * 4);
  }

  // Runs from CODE until pc reaches the end of `length` instructions (a core that counts blocks
  // may run on a little past `max_steps`)
  u32 RunLoaded(size_t length, int max_steps)
  {
    state.pc = code_start;
    host.stop_pc = code_start + u32(length) * 4;
    CHECK_EQ(context.Run(host, max_steps) == PowerPC::RunEnd::Stop, true);
    return state.pc;
  }

  std::vector<u8> memory;
  PowerPC::CPUContext context;
  PowerPC::PowerPCState& state;
  PowerPC::MMU& mmu;
  TestHost host;
  u32 code_start = CODE;
};

void TestIntegerArithmetic()
{
  Machine m;
  m.Run({li(3, 40), li(4, 2), add(5, 3, 4), addis(6, 0, -1), addi(6, 6, 0x1234),
         rlwinm(7, 5, 8, 16, 23)});
  CHECK_EQ(m.state.gpr[5], 42u);
  CHECK_EQ(m.state.gpr[6], 0xffff1234u);
  CHECK_EQ(m.state.gpr[7], 0x2a00u);
}

// XER[SO] is in CR0 after every Rc form and in the field of every compare
void TestSummaryOverflowInCR()
{
  // A CR field in PowerPC format: LT 8, GT 4, EQ 2, SO 1
  const auto field = [](s32 result, u32 so) { return (result < 0 ? 8u : result > 0 ? 4u : 2u) | so; };
  for (const u32 xer_so_ov : {0u, 2u, 3u})
  {
    const u32 so = xer_so_ov >> 1;
    for (const s32 value : {0, 5, -5, -32768})
    {
      // An Rc form on a register, and on a constant
      Machine reg;
      reg.state.gpr[8] = u32(value);
      reg.state.xer_so_ov = xer_so_ov;
      reg.Run({X(266, 4, 8, 8, true), mfcr(10)});
      CHECK_EQ(reg.state.gpr[10] >> 28, field(value * 2, so));

      Machine imm;
      imm.state.xer_so_ov = xer_so_ov;
      imm.Run({li(3, value), X(266, 4, 3, 3, true), mfcr(10)});
      CHECK_EQ(imm.state.gpr[10] >> 28, field(value * 2, so));

      // The four compares on registers (r9 is 0), then on constants
      Machine cmp;
      cmp.state.gpr[8] = u32(value);
      cmp.state.xer_so_ov = xer_so_ov;
      cmp.Run({cmpw(1, 8, 9), cmplw(2, 8, 9), cmpwi(3, 8, 0), cmplwi(4, 8, 0), li(3, value), li(6, 0),
               cmpwi(5, 3, 0), cmpw(6, 3, 6), cmplwi(7, 3, 0), mfcr(10)});
      const u32 cr = cmp.state.gpr[10];
      const u32 unsigned_field = (value != 0 ? 4u : 2u) | so;
      CHECK_EQ((cr >> 24) & 0xf, field(value, so));
      CHECK_EQ((cr >> 20) & 0xf, unsigned_field);
      CHECK_EQ((cr >> 16) & 0xf, field(value, so));
      CHECK_EQ((cr >> 12) & 0xf, unsigned_field);
      CHECK_EQ((cr >> 8) & 0xf, field(value, so));
      CHECK_EQ((cr >> 4) & 0xf, field(value, so));
      CHECK_EQ(cr & 0xf, unsigned_field);
    }
  }
}

// XER[SO] as the instructions set and clear it reaches CR[SO] of the compares and record forms that
// follow, each with a branch on every bit of its field
void TestSummaryOverflowSetByInstructions()
{
  constexpr u32 OE = 512;
  const auto addi_rc = [](u32 ra, u32 rs, u32 uimm) { return D(28, rs, ra, s32(uimm)); };
  constexpr u32 XER = 1;
  struct Source
  {
    u32 code;
    u32 xer_field;  // the field that mcrxr then reads: SO, OV, CA
  };
  // r14 = 0x7fffffff, r15 = 1, r16 = 0x80000000, r17 = 0x40000000, r18 = 0xa0000000
  const Source sources[] = {
      {X(266 | OE, 20, 14, 15), 0xc},  // addo
      {X(40 | OE, 20, 15, 16), 0xc},   // subfo
      {X(235 | OE, 20, 17, 17), 0xc},  // mullwo
      {X(104 | OE, 20, 16, 0), 0xc},   // nego
      {X(491 | OE, 20, 14, 0), 0xc},   // divwo by r0 = 0
      {mtspr(XER, 18), 0xa},           // mtxer: SO and CA
  };
  // The compares and record forms on the value in r8, and the result whose sign they give
  struct Form
  {
    u32 code;
    u32 crf;
    s64 (*result)(s32);
  };
  const auto same = [](s32 v) -> s64 { return v; };
  const auto twice = [](s32 v) -> s64 { return s32(u32(v) * 2); };
  const auto negated = [](s32 v) -> s64 { return s32(0u - u32(v)); };
  const auto low_byte = [](s32 v) -> s64 { return v & 0xff; };
  const auto unsigned_value = [](s32 v) -> s64 { return u32(v); };
  const Form forms[] = {
      {cmpw(1, 8, 0), 1, same},
      {cmplw(2, 8, 0), 2, unsigned_value},
      {cmpwi(3, 8, 0), 3, same},
      {cmpwi(5, 8, -7), 5, [](s32 v) -> s64 { return s64(v) + 7; }},
      {cmplwi(6, 8, 0), 6, unsigned_value},
      {X(266, 4, 8, 8, true), 0, twice},   // add.
      {X(104, 4, 8, 0, true), 0, negated},  // neg.
      {addi_rc(4, 8, 0xff), 0, low_byte},   // andi.
      {rlwinm(4, 8, 0, 0, 31) | 1, 0, same},
  };
  for (const Source& source : sources)
  {
    for (const s32 value : {0, 5, -5})
    {
      for (const Form& form : forms)
      {
        // r12 collects the set bits of the field with XER[SO] set, r13 after mcrxr cleared it.
        // Each branch needs its own compare: the JIT merges a compare with the branch after it.
        std::vector<u32> code{source.code};
        const auto record = [&](u32 reg) {
          for (u32 bit = 0; bit < 4; bit++)
          {
            code.push_back(form.code);
            code.push_back(bc(4, form.crf * 4 + bit, 8));  // past the ori if the bit is clear
            code.push_back(ori(reg, reg, 8u >> bit));
          }
          code.push_back(form.code);
          code.push_back(mfcr(reg + 9));
        };
        record(12);
        code.push_back(X(512, 4 << 2, 0, 0));  // mcrxr cr4
        code.push_back(mfcr(23));
        record(13);

        Machine m;
        m.state.gpr[8] = u32(value);
        m.state.gpr[14] = 0x7fffffffu;
        m.state.gpr[15] = 1;
        m.state.gpr[16] = 0x80000000u;
        m.state.gpr[17] = 0x40000000u;
        m.state.gpr[18] = 0xa0000000u;
        m.Run(code);
        const s64 result = form.result(value);
        const u32 sign = result < 0 ? 8u : result > 0 ? 4u : 2u;
        const u32 shift = 28 - form.crf * 4;
        CHECK_EQ(m.state.gpr[12], sign | 1);
        CHECK_EQ((m.state.gpr[21] >> shift) & 0xf, sign | 1);
        CHECK_EQ((m.state.gpr[23] >> 12) & 0xf, source.xer_field);
        CHECK_EQ(m.state.gpr[13], sign);
        CHECK_EQ((m.state.gpr[22] >> shift) & 0xf, sign);
      }
    }
  }

  // One translation of a compare and a record form meets XER[SO] clear, then set, then clear
  Machine m;
  const std::vector<u32> code{cmpw(1, 8, 9), X(266, 4, 8, 8, true), mfcr(10)};
  m.Load(code);
  for (const u32 xer_so_ov : {0u, 3u, 0u})
  {
    m.state.gpr[8] = 0;
    m.state.gpr[9] = 0;
    m.state.xer_so_ov = xer_so_ov;
    m.RunLoaded(code.size(), 1000);
    CHECK_EQ(m.state.gpr[10] >> 24, 0x22u | (xer_so_ov >> 1) * 0x11u);
  }

  // A compare between the two halves of a carry chain keeps the carry
  Machine carry;
  carry.state.gpr[8] = 0xffffffffu;
  carry.state.xer_so_ov = 3;
  carry.Run({X(10, 3, 8, 8), cmpw(1, 8, 9), X(138, 4, 9, 9), mfcr(10)});  // addc, adde
  CHECK_EQ(carry.state.gpr[4], 1u);
  CHECK_EQ((carry.state.gpr[10] >> 24) & 0xf, 9u);
}

// A rotate mask with MB > ME includes bit 0, so the result of rlwinm. can be negative in CR0
void TestRotateWrappingMaskRecord()
{
  struct Case
  {
    u32 value, sh, expected_field;
  };
  for (const Case& c : {Case{0x80000000u, 0, 8}, Case{1, 0, 4}, Case{0x0ffffff0u, 0, 2},
                        Case{0x08000000u, 4, 8}, Case{0x10000000u, 4, 4}})
  {
    Machine m;
    m.state.gpr[8] = c.value;
    // the branch on LT, merged with the record form, skips the ori
    m.Run({rlwinm(4, 8, c.sh, 28, 3) | 1, bc(12, 0, 8), ori(5, 5, 1), mfcr(10)});
    CHECK_EQ(m.state.gpr[10] >> 28, c.expected_field);
    CHECK_EQ(m.state.gpr[5], c.expected_field == 8 ? 0u : 1u);
  }
}

// OV of divwuo is set by a zero divisor only, however large the quotient
void TestUnsignedDivideOverflow()
{
  for (const s32 divisor : {1, 0})
  {
    Machine m;
    m.Run({addis(3, 0, -0x8000), li(4, divisor), X(971, 5, 3, 4)});
    CHECK_EQ(m.state.gpr[5], divisor ? 0x80000000u : 0u);
    CHECK_EQ(m.state.xer_so_ov, divisor ? 0u : 3u);
  }
}

// What the architecture leaves undefined for a zero divisor and INT_MIN / -1 is the interpreter's
// result
s32 DivideWord(s32 a, s32 b)
{
  return b == 0 || (a == INT32_MIN && b == -1) ? (a < 0 ? -1 : 0) : a / b;
}

// The quotient of divw by a constant, for the multipliers that JitArm64 picks the sequence from
void TestDivideByConstant()
{
  const s32 divisors[] = {1,    -1,   2,    -2,        3,           -3,         5,   -5,
                          -6,   7,    -7,   -100,      1000,        INT32_MAX,  -INT32_MAX,
                          INT32_MIN, s32(0x80010000), -1073741823};
  for (const s32 divisor : divisors)
  {
    Machine m;
    const std::vector<u32> code = {addis(5, 0, s32(s16(u32(divisor) >> 16))), ori(5, 5, u32(divisor) & 0xffff),
                                   divw(6, 8, 5)};
    for (const s32 dividend : {0, 1, -1, 100, -100, INT32_MAX, INT32_MIN, INT32_MIN + 1, divisor,
                               divisor + 1, divisor - 1})
    {
      m.state.gpr[8] = u32(dividend);
      m.Run(code);
      CHECK_EQ(m.state.gpr[6], u32(DivideWord(dividend, divisor)));
    }
  }
}

// A carry that an instruction leaves in the host flags survives the divide that follows it
void TestCarryAcrossDivide()
{
  for (const s32 divisor : {-1, 4, 7, -7})
  {
    Machine m;
    m.state.gpr[9] = 5;
    m.state.gpr[30] = 0x80000000;
    m.Run({D(8, 31, 9, -21785), li(18, divisor), divw(18, 30, 18)});
    CHECK_EQ(m.state.gpr[18], u32(DivideWord(INT32_MIN, divisor)));
    CHECK_EQ(m.state.xer_ca, 1u);
  }
}

// A constant dividend that is only loaded on the path that divides is still there after a zero
// divisor, and INT_MIN divided by -1 in a register is the interpreter's result
void TestConstantDividend()
{
  Machine m;
  m.Run({addis(11, 0, -0x8000), li(30, 0), X(491, 7, 11, 30, true), divw(9, 7, 18),
         X(24, 7, 16, 8, true)});
  CHECK_EQ(m.state.gpr[7], 0xffffffffu);
  CHECK_EQ(m.state.gpr[9], 0xffffffffu);
  CHECK_EQ(m.state.gpr[16], 0xffffffffu);

  // INT_MIN is a constant and the divisor is in a register, which is not known when the code is
  // translated: -1 and 0 are the undefined results, 0xffffffff and 0 as the interpreter gives them
  for (const s32 divisor : {-1, 0, 1, 2})
  {
    for (const u32 flags : {0u, 1u, 1u << 10, 1u | 1u << 10})
    {
      Machine d;
      d.state.gpr[4] = u32(divisor);
      d.Run({addis(3, 0, -0x8000), X(491, 5, 3, 4) | flags, mfcr(10)});
      const bool undefined = divisor == 0 || divisor == -1;
      const s32 quotient = DivideWord(INT32_MIN, divisor);
      const u32 so_ov = flags & 1u << 10 && undefined ? 3u : 0u;
      CHECK_EQ(d.state.gpr[5], u32(quotient));
      CHECK_EQ(d.state.xer_so_ov, so_ov);
      if (flags & 1)
        CHECK_EQ(d.state.gpr[10] >> 28, (quotient < 0 ? 8u : quotient > 0 ? 4u : 2u) | (so_ov >> 1));
    }
  }
}

// addme and subfme have no rB: its field, 0, is not a read of r0
void TestMinusOneForms()
{
  for (const u32 xo : {234u, 232u})
  {
    Machine m;
    m.state.gpr[3] = 1;
    m.state.gpr[4] = 2;
    m.state.gpr[5] = 7;
    m.Run({add(0, 3, 4), X(xo, 0, 5, 0)});
    CHECK_EQ(m.state.gpr[0], xo == 234 ? 6u : 0xfffffff7u);
    CHECK_EQ(m.state.xer_ca, 1u);
  }
}

void TestNegOverflowMergedBranch()
{
  Machine m;
  m.state.gpr[3] = 0x80000000u;
  m.state.gpr[4] = 0;
  m.Run({X(104, 3, 3, 0) | 1, bc(12, 0, 8), li(4, 1), addi(4, 4, 2)});
  CHECK_EQ(m.state.gpr[3], 0x80000000u);
  CHECK_EQ(m.state.gpr[4], 2u);
}

void TestBigEndianMemory()
{
  Machine m;
  m.Run({addis(3, 0, 0x1234), addi(3, 3, 0x5678), li(4, DATA), stw(3, 0, 4), lbz(5, 0, 4),
         lbz(6, 3, 4), li(7, 0), lwbrx(8, 4, 7), stwbrx(3, 4, 7), lwz(9, 0, 4)});
  // The most significant byte is at the lowest address
  CHECK_EQ(m.memory[DATA], 0x78u);  // overwritten by stwbrx below
  CHECK_EQ(m.state.gpr[5], 0x12u);
  CHECK_EQ(m.state.gpr[6], 0x78u);
  CHECK_EQ(m.state.gpr[8], 0x78563412u);
  CHECK_EQ(m.state.gpr[9], 0x78563412u);
  CHECK_EQ(m.memory[DATA + 3], 0x12u);
}

void TestBranches()
{
  // Sum of 1..10 with a CTR loop, in a subroutine called with bl.
  Machine m;
  m.Run({li(3, 0), li(4, 10), mtspr(SPR_CTR, 4), bl(12), cmpwi(0, 3, 55), b(20),
         // the subroutine: r3 += ctr until ctr is 0
         mfspr(5, SPR_CTR), add(3, 3, 5), bdnz(-8), BLR});
  CHECK_EQ(m.state.gpr[3], 55u);
  CHECK_EQ(m.state.cr.GetField(0), 2u);  // EQ
}

void TestSystemCall()
{
  Machine m;
  m.Run({li(0, 4), li(3, 7), SC1, li(0, 1), SC});
  CHECK_EQ(m.host.syscalls, 2);
  CHECK_EQ(m.host.last_sc, SC);
  CHECK_EQ(m.host.last_r0, 1u);
  CHECK_EQ(m.state.gpr[3], 9u);
}

void TestSystemCallLevel()
{
  Machine m;
  m.Run({SC1});
  // The LEV field reaches the host
  CHECK_EQ((m.host.last_sc >> 5) & 0x7f, 1u);
}

void TestSystemCallState()
{
  Machine m;
  m.Run({li(3, 1), SC1, li(4, 2)});
  CHECK_EQ(m.host.sc_pc, CODE + 4);
  CHECK_EQ(m.host.sc_npc, CODE + 8);
  CHECK_EQ(m.host.sc_syscall_inst, SC1);
  CHECK_EQ(m.host.sc_exceptions & EXCEPTION_SYSCALL, 0u);
  CHECK_EQ(m.state.Exceptions, 0u);
  CHECK_EQ(m.host.exceptions, 0);
  CHECK_EQ(m.state.gpr[4], 2u);
}

// RequestInterrupt, from another thread as a signal handler would, ends a loop that never leaves
// its block at the next safe point, with pc at the instruction that comes next; the host's
// Interrupt moves execution on (here to code that ends the run) with the registers kept.
void TestInterrupt()
{
  constexpr u32 HANDLER = CODE + 0x100;
  Machine m;
  m.Load({addi(3, 3, 1), b(-4)});
  m.context.InvalidateCode(HANDLER, 8);
  m.mmu.Write<u32>(li(4, 7), HANDLER);
  m.mmu.Write<u32>(SC, HANDLER + 4);
  m.host.interrupt_target = HANDLER;
  m.host.stop_pc = HANDLER + 4;
  m.state.pc = CODE;
  std::thread requester([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    m.context.GetInterpreter().RequestInterrupt();
  });
  CHECK_EQ(m.context.Run(m.host, 0) == PowerPC::RunEnd::Stop, true);
  requester.join();
  CHECK_EQ(m.host.interrupts, 1);
  CHECK_EQ(m.host.interrupt_pc >= CODE && m.host.interrupt_pc <= CODE + 4, true);
  CHECK_EQ(m.host.interrupt_npc, m.host.interrupt_pc);
  CHECK_EQ(m.state.gpr[4], 7u);
  CHECK_EQ(m.state.gpr[3] > 0, true);
  CHECK_EQ(m.state.pc, HANDLER + 4);
}

// An interrupt requested from inside a block, before a loop that never leaves its block, is taken
// within a bounded number of guest cycles: at the next slice poll of a block-based core
void TestInterruptLatency()
{
  constexpr u32 HANDLER = CODE + 0x100;
  Machine m;
  m.Load({li(3, 0), mftb(5, SPR_TL), addi(3, 3, 1), b(-4)});
  m.context.InvalidateCode(HANDLER, 8);
  m.mmu.Write<u32>(SC, HANDLER);
  m.host.interrupt_target = HANDLER;
  m.host.stop_pc = HANDLER;
  m.host.interrupt_on_time_base = true;
  m.state.pc = CODE;
  CHECK_EQ(m.context.Run(m.host, 0) == PowerPC::RunEnd::Stop, true);
  CHECK_EQ(m.host.interrupts, 1);
  // An iteration is two instructions of at least one cycle each. The bound is a literal, so that a
  // longer slice has to be a decision made here too.
  constexpr u32 MAX_CYCLES_TO_INTERRUPT = 16384;
  CHECK_EQ(m.host.interrupt_r3 <= MAX_CYCLES_TO_INTERRUPT / 2 + 1, true);
}

// A request made before the run is served first, at the start pc, and the guest's registers are the
// ones it started with
void TestInterruptBeforeRun()
{
  Machine m;
  m.Load({li(3, 5)});
  m.state.pc = CODE;
  m.context.GetInterpreter().RequestInterrupt();
  m.host.stop_pc = CODE + 4;
  CHECK_EQ(m.context.Run(m.host, 0) == PowerPC::RunEnd::Stop, true);
  CHECK_EQ(m.host.interrupts, 1);
  CHECK_EQ(m.host.interrupt_pc, CODE);
  CHECK_EQ(m.state.gpr[3], 5u);
  // and only once
  m.host.interrupts = 0;
  m.Load({li(3, 6)});
  CHECK_EQ(m.RunLoaded(1, 100), CODE + 4);
  CHECK_EQ(m.host.interrupts, 0);
}

void TestUnknownInstruction()
{
  // Primary opcode 4 is the Gekko's paired singles, which no Mac PowerPC has.
  Machine m;
  m.Run({0x10000000, li(3, 1)});
  CHECK_EQ(m.host.exceptions, 1);
  CHECK_EQ(m.host.last_exception, u32(EXCEPTION_PROGRAM));
  CHECK_EQ(m.host.last_srr1, u32(ProgramExceptionCause::IllegalInstruction));
  CHECK_EQ(m.host.exception_pc, CODE);
  CHECK_EQ(m.state.gpr[3], 1u);
}

void TestPrivilegedInstructions()
{
  Machine m;
  m.Run({mfmsr(3), mfspr(4, SPR_SRR0), mtspr(SPR_HID0, 4)});
  CHECK_EQ(m.host.exceptions, 3);
  CHECK_EQ(m.host.last_srr1, u32(ProgramExceptionCause::PrivilegedInstruction));
}

void TestTrap()
{
  Machine m;
  m.Run({TRAP});
  CHECK_EQ(m.host.exceptions, 1);
  CHECK_EQ(m.host.last_srr1, u32(ProgramExceptionCause::Trap));
}

void TestUserSPRs()
{
  Machine m;
  m.Run({li(3, -1), mtspr(SPR_VRSAVE, 3), mfspr(4, SPR_VRSAVE), mftb(5, SPR_TL), mftb(6, SPR_TU),
         mfspr(7, SPR_TL)});
  CHECK_EQ(m.host.exceptions, 0);
  CHECK_EQ(m.state.gpr[4], 0xffffffffu);
  CHECK_EQ(m.state.gpr[5], 0x23456789u);
  CHECK_EQ(m.state.gpr[6], 0x1u);
  CHECK_EQ(m.state.gpr[7], 0x23456789u);

  // SPRG3 can be read as SPR 259, not written
  m.state.spr[SPR_SPRG3] = 0xf0001234;
  m.Run({mfspr(8, 259), mtspr(259, 8)});
  CHECK_EQ(m.state.gpr[8], 0xf0001234u);
  CHECK_EQ(m.host.exceptions, 1);
  CHECK_EQ(m.host.last_srr1, u32(ProgramExceptionCause::PrivilegedInstruction));
}

void TestReservation()
{
  Machine m;
  m.Run({li(4, DATA), li(5, 0), lwarx(3, 4, 5), addi(3, 3, 1), stwcx(3, 4, 5)});
  CHECK_EQ(m.state.cr.GetField(0) & 2, 2u);  // stored
  CHECK_EQ(m.mmu.Read<u32>(DATA), 1u);

  // The reservation is gone after a store conditional. A store conditional to another address than
  // the reservation's is left to the implementation by the architecture; here it fails.
  m.Run({li(4, DATA), li(5, 0), stwcx(3, 4, 5)});
  CHECK_EQ(m.state.cr.GetField(0) & 2, 0u);
  m.Run({li(4, DATA), li(5, 0), lwarx(3, 4, 5), li(5, 4), stwcx(3, 4, 5)});
  CHECK_EQ(m.state.cr.GetField(0) & 2, 0u);
  CHECK_EQ(m.mmu.Read<u32>(DATA + 4), 0u);

  // A store by someone else between lwarx and stwcx. makes stwcx. fail.
  m.Run({li(4, DATA), li(5, 0), lwarx(3, 4, 5), li(6, 9), stw(6, 0, 4), addi(3, 3, 1),
         stwcx(3, 4, 5)});
  CHECK_EQ(m.state.cr.GetField(0) & 2, 0u);
  CHECK_EQ(m.mmu.Read<u32>(DATA), 9u);
}

void TestReservationThreads()
{
  // Threads incrementing one word with lwarx and stwcx. lose no increment.
  constexpr int THREADS = 4;
  constexpr int INCREMENTS = 30000;  // fits li
  const std::vector<u32> code = {
      li(4, DATA), li(5, INCREMENTS), mtspr(SPR_CTR, 5),
      lwarx(3, 0, 4), addi(3, 3, 1), stwcx(3, 0, 4), bne(-12),  // retry
      bdnz(-16),
  };

  Machine first;
  first.Load(code);

  // Each thread makes its own context, as a guest thread does, and it ends with the thread
  std::vector<u32> ends(THREADS);
  std::vector<std::thread> threads;
  for (int i = 0; i < THREADS; i++)
  {
    threads.emplace_back([&, i] {
      Machine machine(first);
      ends[i] = machine.RunLoaded(code.size(), 100000000);
    });
  }
  for (auto& thread : threads)
    thread.join();

  for (int i = 0; i < THREADS; i++)
    CHECK_EQ(ends[i], CODE + u32(code.size()) * 4);
  CHECK_EQ(first.mmu.Read<u32>(DATA), u32(THREADS * INCREMENTS));
}

void TestDcbz()
{
  // dcbz clears the whole 32-byte block that holds the address.
  Machine m;
  std::memset(&m.memory[DATA], 0xff, 96);
  m.Run({li(4, DATA + 32), li(5, 13), dcbz(4, 5)});
  CHECK_EQ(m.memory[DATA + 31], 0xffu);
  CHECK_EQ(m.memory[DATA + 32], 0u);
  CHECK_EQ(m.memory[DATA + 63], 0u);
  CHECK_EQ(m.memory[DATA + 64], 0xffu);
}

void TestFloatingPoint()
{
  Machine m;
  m.mmu.Write<u64>(std::bit_cast<u64>(1.5), DATA);
  m.mmu.Write<u64>(std::bit_cast<u64>(-2.75), DATA + 8);
  m.mmu.Write<u64>(std::bit_cast<u64>(1.0), DATA + 16);
  m.mmu.Write<u64>(std::bit_cast<u64>(3.0), DATA + 24);
  m.Run({li(4, DATA), lfd(1, 0, 4), lfd(2, 8, 4), fadd(3, 1, 2), stfd(3, 32, 4), lfd(5, 16, 4),
         lfd(6, 24, 4), fdivs(7, 5, 6), stfd(7, 40, 4), fctiwz(8, 2), stfd(8, 48, 4)});
  CHECK_EQ(m.mmu.Read<u64>(DATA + 32), std::bit_cast<u64>(-1.25));
  // fdivs rounds to single precision
  CHECK_EQ(m.mmu.Read<u64>(DATA + 40), std::bit_cast<u64>(double(1.0f / 3.0f)));
  // fctiwz truncates; the integer is in the low word
  CHECK_EQ(u32(m.mmu.Read<u64>(DATA + 48)), u32(-2));
}

void TestSquareRoot()
{
  Machine m;
  m.mmu.Write<u64>(std::bit_cast<u64>(2.0), DATA);
  m.mmu.Write<u64>(std::bit_cast<u64>(-4.0), DATA + 8);
  m.mmu.Write<u64>(std::bit_cast<u64>(-0.0), DATA + 16);
  m.Run({li(4, DATA), lfd(1, 0, 4), fsqrt(2, 1), stfd(2, 24, 4), fsqrts(3, 1), stfd(3, 32, 4),
         lfd(5, 16, 4), fsqrt(6, 5), stfd(6, 40, 4), lfd(7, 8, 4), fsqrt(8, 7), stfd(8, 48, 4),
         mffs(9), stfd(9, 56, 4)});
  CHECK_EQ(m.mmu.Read<u64>(DATA + 24), std::bit_cast<u64>(1.4142135623730951));
  CHECK_EQ(m.mmu.Read<u64>(DATA + 32), std::bit_cast<u64>(double(1.4142135f)));
  CHECK_EQ(m.mmu.Read<u64>(DATA + 40), std::bit_cast<u64>(-0.0));
  // The square root of a negative number is the default quiet NaN, with FPSCR[VXSQRT] (bit 22)
  CHECK_EQ(m.mmu.Read<u64>(DATA + 48), 0x7ff8000000000000ull);
  CHECK_EQ((u32(m.mmu.Read<u64>(DATA + 56)) >> (31 - 22)) & 1, 1u);
}

// A compare replaces FPSCR[FPCC] (bits 12 to 15); it must not add to what an earlier compare left
void TestFloatCompareReplacesFpcc()
{
  Machine m;
  m.mmu.Write<u64>(std::bit_cast<u64>(1.0), DATA);
  m.mmu.Write<u64>(std::bit_cast<u64>(2.0), DATA + 8);
  m.Run({li(4, DATA), lfd(1, 0, 4), lfd(2, 8, 4), fcmpu(0, 1, 2), fcmpu(0, 2, 1), mffs(9),
         stfd(9, 16, 4)});
  // 2.0 > 1.0 is FG (4); the earlier FL (8) is gone
  CHECK_EQ((u32(m.mmu.Read<u64>(DATA + 16)) >> 12) & 0xf, 4u);
}

// Keeps FPSCR[FPRF] as each call to the host finds it
class FprfHost final : public PowerPC::Host
{
public:
  explicit FprfHost(PowerPC::CPUContext& context_) : context(context_) {}
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32) override
  {
    if (ppc_state.pc == stop_pc)
    {
      ppc_state.npc = stop_pc;
      context.Stop();
      return;
    }
    seen.push_back(ppc_state.fpscr.FPRF);
  }
  void Exception(PowerPC::PowerPCState& ppc_state) override
  {
    seen.push_back(ppc_state.fpscr.FPRF);
    ppc_state.Exceptions = 0;
    ppc_state.npc = ppc_state.pc + 4;
  }
  u64 TimeBase() override
  {
    seen.push_back(context.GetPPCState().fpscr.FPRF);
    return 0;
  }
  void InvalidateInstructionCache(u32) override
  {
    seen.push_back(context.GetPPCState().fpscr.FPRF);
  }
  PowerPC::CPUContext& context;
  u32 stop_pc = 0;
  std::vector<u32> seen;
};

// A core may put off classifying a result, but everything that can see FPSCR[FPRF] sees the class
// of the last one: the instructions that read it or write part of it, the calls to the host, and
// the state after a run
void TestFprfAfterArithmetic()
{
  constexpr u32 PN = 0x04, NZ = 0x12, FL = 0x08;
  const auto mtfsb0 = [](u32 bit) { return (63u << 26) | (bit << 21) | (70u << 1); };
  const auto mtfsb1 = [](u32 bit) { return (63u << 26) | (bit << 21) | (38u << 1); };
  const auto mtfsf = [](u32 fm, u32 fb) {
    return (63u << 26) | (fm << 17) | (fb << 11) | (711u << 1);
  };
  const auto mcrfs = [](u32 crfd, u32 crfs) {
    return (63u << 26) | (crfd << 23) | (crfs << 18) | (64u << 1);
  };
  const auto fcmpo = [](u32 crfd, u32 fa, u32 fb) { return fcmpu(crfd, fa, fb) | (32u << 1); };

  Machine m;
  const u64 data[] = {std::bit_cast<u64>(1.0), std::bit_cast<u64>(2.0), std::bit_cast<u64>(-1.0),
                      0, 0x8000 /* FPSCR with FL */, 0x7fffffffffffffffull /* a NaN */};
  for (u32 i = 0; i < std::size(data); i++)
    m.mmu.Write<u64>(data[i], DATA + 8 * i);
  const std::vector<u32> load = {li(4, DATA),    lfd(1, 0, 4),   lfd(2, 8, 4),  lfd(6, 16, 4),
                                 lfd(7, 24, 4),  lfd(8, 32, 4),  lfd(12, 40, 4)};
  const auto run = [&](std::vector<u32> code) {
    code.insert(code.begin(), load.begin(), load.end());
    m.state.fpscr.Hex = 0;
    m.Run(code);
    return u32(m.state.fpscr.FPRF);
  };

  // The state after a run, for each kind of operation
  CHECK_EQ(run({fadd(3, 1, 2)}), PN);
  CHECK_EQ(run({fmul(3, 7, 6)}), NZ);
  CHECK_EQ(run({fmadd(3, 1, 2, 1)}), PN);
  CHECK_EQ(run({fadds(3, 1, 2)}), PN);
  CHECK_EQ(run({fmuls(3, 7, 6)}), NZ);
  CHECK_EQ(run({fsqrt(3, 2)}), PN);
  CHECK_EQ(run({frsp(3, 2)}), PN);

  // Reads
  run({fadd(3, 1, 2), mffs(9), stfd(9, 64, 4)});
  CHECK_EQ((u32(m.mmu.Read<u64>(DATA + 64)) >> 12) & 0x1f, PN);
  run({fadd(3, 1, 2), mcrfs(1, 4), mfcr(10)});
  CHECK_EQ((m.state.gpr[10] >> 24) & 0xf, 4u);
  // Partial writes: the final state is the write's, on top of the class of the result
  CHECK_EQ(run({fadd(3, 1, 2), mtfsb0(17)}), 0u);
  CHECK_EQ(run({fadd(3, 1, 2), mtfsb1(16)}), FL | PN);
  CHECK_EQ(run({fadd(3, 1, 2), mtfsfi(4, 1)}), 1u);
  CHECK_EQ(run({fadd(3, 1, 2), mtfsf(0x08, 8)}), FL);
  // A compare replaces FPCC and keeps the result's class bit, which -0 has
  CHECK_EQ(run({fmul(3, 7, 6), fcmpu(0, 1, 2)}), 0x10 | FL);
  CHECK_EQ(run({fmul(3, 7, 6), fcmpo(0, 1, 2)}), 0x10 | FL);
  CHECK_EQ(run({fadds(3, 1, 2), fcmpu(0, 1, 2), mffs(9)}), FL);
  // A result after a pending one replaces it
  CHECK_EQ(run({fmul(3, 7, 6), fadd(3, 1, 2), mffs(9)}), PN);

  // Calls to the host
  FprfHost host(m.context);
  m.context.SetHost(&host);
  const auto calls = [&](const std::vector<u32>& code) {
    std::vector<u32> all = load;
    all.insert(all.end(), code.begin(), code.end());
    m.Load(all);
    host.seen.clear();
    host.stop_pc = m.code_start + u32(all.size()) * 4;
    m.state.fpscr.Hex = 0;
    m.state.pc = m.code_start;
    CHECK_EQ(m.context.Run(host, 10000) == PowerPC::RunEnd::Stop, true);
  };
  // sc, mftb and icbi, and a program exception (the word 0)
  for (const u32 call : {SC, mftb(9, 268), icbi(0, 4), 0u})
  {
    calls({fadd(3, 1, 2), call});
    CHECK_EQ(host.seen.size(), size_t{1});
    CHECK_EQ(host.seen.empty() ? 0 : host.seen[0], PN);
  }
  m.context.SetHost(&m.host);

  // A run that ends on its budget, in a loop
  m.Load({li(4, DATA), lfd(1, 0, 4), lfd(2, 8, 4), fadd(3, 1, 2), b(-4)});
  m.state.fpscr.Hex = 0;
  m.state.pc = m.code_start;
  CHECK_EQ(m.context.Run(m.host, 100) == PowerPC::RunEnd::Budget, true);
  CHECK_EQ(u32(m.state.fpscr.FPRF), PN);

  // GetFPSCR and SetFPSCR
  m.state.fprf_lazy = std::bit_cast<u64>(-0.0);
  CHECK_EQ(u32(m.state.GetFPSCR().FPRF), NZ);
  m.state.SetFPSCR(0);
  CHECK_EQ(u32(m.state.GetFPSCR().Hex), 0u);

  // A NaN in frC whose rounding to 25 bits carries out of it: as the interpreter has it
  const PowerPC::CoreType core = g_core;
  g_core = PowerPC::CoreType::Interpreter;
  Machine interpreted;
  g_core = core;
  for (u32 i = 0; i < std::size(data); i++)
    interpreted.mmu.Write<u64>(data[i], DATA + 8 * i);
  for (const u32 code :
       {fmadds(3, 1, 12, 2), fmadds(3, 7, 12, 2), fmuls(3, 1, 12), fmuls(3, 7, 12)})
  {
    run({code});
    std::vector<u32> all = load;
    all.push_back(code);
    interpreted.state.fpscr.Hex = 0;
    interpreted.Run(all);
    CHECK_EQ(m.state.ps[3].PS0AsU64(), interpreted.state.ps[3].PS0AsU64());
    CHECK_EQ(u32(m.state.fpscr.Hex), u32(interpreted.state.fpscr.Hex));
  }
}

// A NaN in frC of a single multiply is the result, also one whose rounding to 25 bits would carry
// out of the fraction. Quieted, and without the bits a single does not have (Book I 4.3.2, 4.6.5).
void TestSingleMultiplyNaNInFrC()
{
  constexpr u64 ONE = 0x3ff0000000000000ull, ZERO = 0;
  constexpr u32 VXSNAN = 0x01000000, FPRF_QNAN = 0x11;
  struct Case
  {
    u64 c;
    u64 result;
    u32 vxsnan;
  };
  const Case cases[] = {
      {0x7fffffffffffffffull, 0x7fffffffe0000000ull, 0},
      {0xffffffffffffffffull, 0xffffffffe0000000ull, 0},
      {0x7ff7ffffffffffffull, 0x7fffffffe0000000ull, VXSNAN},
  };
  Machine m;
  for (const auto& [c, result, vxsnan] : cases)
  {
    for (const u64 a : {ONE, ZERO})
    {
      m.mmu.Write<u64>(a, DATA);
      m.mmu.Write<u64>(ONE, DATA + 8);
      m.mmu.Write<u64>(c, DATA + 16);
      for (const u32 code : {fmuls(3, 1, 4), fmadds(3, 1, 4, 2), fmsubs(3, 1, 4, 2),
                             fnmadds(3, 1, 4, 2), fnmsubs(3, 1, 4, 2)})
      {
        m.state.fpscr.Hex = 0;
        m.Run({li(5, DATA), lfd(1, 0, 5), lfd(2, 8, 5), lfd(4, 16, 5), code});
        CHECK_EQ(m.state.ps[3].PS0AsU64(), result);
        CHECK_EQ(u32(m.state.fpscr.FPRF), FPRF_QNAN);
        CHECK_EQ(m.state.fpscr.Hex & VXSNAN, vxsnan);
      }
    }
  }
}

// FPSCR[RN] must reach the host's own floating-point rounding, which the interpreter's arithmetic
// uses, and FPSCR[NI] its flush to zero.
void TestRoundingModes()
{
  // 0.75 ulp of 1.0: the modes give a different result for 1.0 + it and for -1.0 - it
  const double ulp = std::bit_cast<double>(std::bit_cast<u64>(1.0) + 1) - 1.0;
  const double tiny = 0.75 * ulp;
  const double one_up = 1.0 + ulp;
  // RN: nearest, toward zero, toward +infinity, toward -infinity
  const double expected_pos[] = {one_up, 1.0, one_up, 1.0};
  const double expected_neg[] = {-one_up, -1.0, -1.0, -one_up};

  Machine m;
  m.mmu.Write<u64>(std::bit_cast<u64>(1.0), DATA);
  m.mmu.Write<u64>(std::bit_cast<u64>(tiny), DATA + 8);
  m.mmu.Write<u64>(std::bit_cast<u64>(-1.0), DATA + 16);
  m.mmu.Write<u64>(std::bit_cast<u64>(-tiny), DATA + 24);
  for (u32 rn = 0; rn < 4; rn++)
  {
    m.Run({li(4, DATA), lfd(1, 0, 4), lfd(2, 8, 4), lfd(3, 16, 4), lfd(4, 24, 4), mtfsfi(7, rn),
           fadd(5, 1, 2), fadd(6, 3, 4), stfd(5, 32, 4), stfd(6, 40, 4)});
    CHECK_EQ(m.mmu.Read<u64>(DATA + 32), std::bit_cast<u64>(expected_pos[rn]));
    CHECK_EQ(m.mmu.Read<u64>(DATA + 40), std::bit_cast<u64>(expected_neg[rn]));
  }

  // 1.5 * DBL_MIN - DBL_MIN is a denormal, which non-IEEE mode (NI, FPSCR bit 29) flushes to zero
  const double min_normal = std::bit_cast<double>(u64(1) << 52);
  m.mmu.Write<u64>(std::bit_cast<u64>(1.5 * min_normal), DATA);
  m.mmu.Write<u64>(std::bit_cast<u64>(-min_normal), DATA + 8);
  for (const u32 ni : {0u, 4u})
  {
    m.Run({li(4, DATA), lfd(1, 0, 4), lfd(2, 8, 4), mtfsfi(7, ni), fadd(3, 1, 2), stfd(3, 16, 4)});
    CHECK_EQ(m.mmu.Read<u64>(DATA + 16), ni ? u64(0) : std::bit_cast<u64>(0.5 * min_normal));
  }

  Common::FPU::LoadDefaultSIMDState();
}

// frsp raises OX on an overflow and UX on an underflow (Book I Appendix A.1). With OE or UE
// clear the result is the cast; with it set, the single-rounded result is scaled by 2^-192 or
// 2^192 and FEX is set. Expected results are written out by hand, not computed with the code
// under test.
void TestFrspOverflowUnderflow()
{
  constexpr u32 FX = 0x80000000, FEX = 0x40000000, OX = 0x10000000, UX = 0x08000000;
  constexpr u32 XX = 0x02000000, FR = 0x00040000, FI = 0x00020000;
  constexpr u32 PLUS_INF = 5 << 12, MINUS_NORMAL = 8 << 12, PLUS_NORMAL = 4 << 12;
  constexpr u32 PLUS_DENORMAL = 0x14 << 12, PLUS_ZERO = 2 << 12;
  constexpr u32 OE = 4, UE = 2, NI = 4;
  struct Case
  {
    const char* name;
    u64 input;
    u32 rn;         // FPSCR[RN], with FPSCR[NI] as bit 2
    u32 enables;    // FPSCR[VE OE UE ZE], as the field 6 immediate
    u64 result;
    u32 fpscr;      // everything but RN, NI and the enable bits
  };
  const Case cases[] = {
      {"2^128 RN", 0x47f0000000000000, 0, 0, 0x7ff0000000000000, FX | OX | XX | FR | FI | PLUS_INF},
      {"2^128 RZ", 0x47f0000000000000, 1, 0, 0x47efffffe0000000, FX | OX | XX | FI | PLUS_NORMAL},
      {"-2^128 RP", 0xc7f0000000000000, 2, 0, 0xc7efffffe0000000, FX | OX | XX | FI | MINUS_NORMAL},
      {"FLT_MAX", 0x47efffffe0000000, 0, 0, 0x47efffffe0000000, PLUS_NORMAL},
      {"below the tie", 0x47efffffefffffff, 0, 0, 0x47efffffe0000000, FX | XX | FI | PLUS_NORMAL},
      {"the tie", 0x47effffff0000000, 0, 0, 0x7ff0000000000000, FX | OX | XX | FR | FI | PLUS_INF},
      {"2^128 OE", 0x47f0000000000000, 0, OE, 0x3bf0000000000000, FX | FEX | OX | PLUS_NORMAL},
      {"inexact OE", 0x47f0000000000001, 0, OE, 0x3bf0000000000000,
       FX | FEX | OX | XX | FI | PLUS_NORMAL},
      {"2^-127+ UE=0", 0x3800000000000001, 0, 0, 0x3800000000000000,
       FX | UX | XX | FI | PLUS_DENORMAL},
      {"2^-127 UE=0", 0x3800000000000000, 0, 0, 0x3800000000000000, PLUS_DENORMAL},
      {"2^-127 NI", 0x3800000000000000, NI, 0, 0, FX | UX | XX | FI | PLUS_ZERO},
      {"2^-1074 UE=0", 0x0000000000000001, 0, 0, 0, FX | UX | XX | FI | PLUS_ZERO},
      {"2^-127 UE", 0x3800000000000000, 0, UE, 0x4400000000000000, FX | FEX | UX | PLUS_NORMAL},
      {"2^-127+ UE", 0x3800000000000001, 0, UE, 0x4400000000000000,
       FX | FEX | UX | XX | FI | PLUS_NORMAL},
      {"2^-1074 UE", 0x0000000000000001, 0, UE, 0x08d0000000000000, FX | FEX | UX | PLUS_NORMAL},
      {"2^-126 UE", 0x3810000000000000, 0, UE, 0x3810000000000000, PLUS_NORMAL},
  };
  for (const Case& c : cases)
  {
    Machine m;
    m.mmu.Write<u64>(c.input, DATA);
    m.Run({li(4, DATA), lfd(1, 0, 4), mtfsfi(6, c.enables), mtfsfi(7, c.rn), frsp(2, 1), mffs(3),
           stfd(2, 16, 4), stfd(3, 24, 4)});
    const int failures = s_failures;
    CHECK_EQ(m.mmu.Read<u64>(DATA + 16), c.result);
    CHECK_EQ(u32(m.mmu.Read<u64>(DATA + 24)) & ~0xffu, c.fpscr);
    if (s_failures != failures)
      std::printf("frsp case \"%s\"\n", c.name);
  }
  Common::FPU::LoadDefaultSIMDState();
}

// Non-IEEE mode treats a denormal operand as zero (750CL manual, Table 2-24), so the host must
// flush denormal inputs as well as outputs; AArch64's FZ does and x86's MXCSR needs DAZ for it.
void TestNonIeeeDenormalInputs()
{
  constexpr u32 FSEL = (63u << 26) | (23 << 1);
  constexpr u32 FMUL = (63u << 26) | (25 << 1);
  const u64 denormal = 1;  // 2^-1074
  const double two60 = std::bit_cast<double>(u64(1023 + 60) << 52);

  Machine m;
  m.mmu.Write<u64>(denormal, DATA);
  m.mmu.Write<u64>(denormal | (u64(1) << 63), DATA + 8);
  m.mmu.Write<u64>(std::bit_cast<u64>(0.0), DATA + 16);
  m.mmu.Write<u64>(std::bit_cast<u64>(1.0), DATA + 24);
  m.mmu.Write<u64>(std::bit_cast<u64>(2.0), DATA + 32);
  m.mmu.Write<u64>(std::bit_cast<u64>(two60), DATA + 40);
  for (const u32 ni : {0u, 4u})
  {
    // f1 = denormal, f2 = -denormal, f3 = 0.0, f4 = 1.0, f5 = 2.0, f6 = 2^60
    m.Run({li(4, DATA), lfd(1, 0, 4), lfd(2, 8, 4), lfd(3, 16, 4), lfd(4, 24, 4), lfd(5, 32, 4),
           lfd(6, 40, 4), mtfsfi(7, ni), fcmpu(0, 1, 3), mffs(9), stfd(9, 48, 4),
           FSEL | (7u << 21) | (2u << 16) | (4u << 11) | (5u << 6), stfd(7, 56, 4),
           FMUL | (8u << 21) | (1u << 16) | (6u << 6), stfd(8, 64, 4)});
    // The compare is EQ (2) when the denormal reads as zero, else GT (4)
    CHECK_EQ((u32(m.mmu.Read<u64>(DATA + 48)) >> 12) & 0xf, (ni ? 2u : 4u));
    // fsel takes frC when the selector is >= -0.0, which -denormal is only once flushed
    CHECK_EQ(m.mmu.Read<u64>(DATA + 56), (std::bit_cast<u64>(ni ? 2.0 : 1.0)));
    // 2^-1074 * 2^60 is a normal number unless the denormal operand is zero
    CHECK_EQ(m.mmu.Read<u64>(DATA + 64), (ni ? u64(0) : u64(9) << 52));
  }

  // Loads, stores and moves are not arithmetic: NI=1 must not flush a denormal through them
  constexpr u32 LFS = 48u << 26;
  constexpr u32 STFS = 52u << 26;
  constexpr u32 FMR = (63u << 26) | (72 << 1);
  m.mmu.Write<u32>(0x00400000, DATA);                          // a denormal single
  m.mmu.Write<u64>(std::bit_cast<u64>(0x1p-130), DATA + 8);  // converts to a denormal single
  m.Run({li(4, DATA), mtfsfi(7, 4), LFS | (1u << 21) | (4u << 16) | 0, FMR | (2u << 21) | (1u << 11),
         stfd(2, 16, 4), STFS | (2u << 21) | (4u << 16) | 24, lfd(3, 8, 4),
         STFS | (3u << 21) | (4u << 16) | 28});
  CHECK_EQ(m.mmu.Read<u64>(DATA + 16), 0x3800000000000000ull);  // lfs then fmr, exact
  CHECK_EQ(m.mmu.Read<u32>(DATA + 24), 0x00400000u);            // stfs of the denormal double
  CHECK_EQ(m.mmu.Read<u32>(DATA + 28), 0x00080000u);            // stfs denormalises 2^-130

  // fres and frsqrte of a denormal under NI=1 read it as a signed zero: ZX and an infinity, with
  // FPRF +inf (0x5) or -inf (0x9), and no VXSQRT for a negative one
  constexpr u32 FRES = (59u << 26) | (24 << 1);
  constexpr u32 FRSQRTE = (63u << 26) | (26 << 1);
  constexpr u32 FPSCR_ZX_BIT = 1u << (31 - 5);
  constexpr u32 FPSCR_VXSQRT = 1u << (31 - 22);
  constexpr u64 INF_BITS = 0x7ff0000000000000ull;
  constexpr u64 NINF_BITS = 0xfff0000000000000ull;
  Machine r;
  r.mmu.Write<u64>(denormal, DATA);
  r.mmu.Write<u64>(denormal | (u64(1) << 63), DATA + 8);
  // ZX and VXSQRT are sticky, so each case clears them first (fields 1 and 5)
  const std::vector<u32> clear = {mtfsfi(1, 0), mtfsfi(5, 0)};
  std::vector<u32> code = {li(4, DATA), lfd(1, 0, 4), lfd(2, 8, 4), mtfsfi(7, 4)};
  u32 offset = 16;
  for (const u32 op : {FRES, FRSQRTE})
  {
    for (const u32 src : {1u, 2u})
    {
      code.insert(code.end(), clear.begin(), clear.end());
      code.insert(code.end(), {op | (3u << 21) | (src << 11), mffs(9), stfd(9, s32(offset), 4),
                               stfd(3, s32(offset + 8), 4)});
      offset += 16;
    }
  }
  r.Run(code);
  const u32 fres_fpscrs[] = {u32(r.mmu.Read<u64>(DATA + 16)), u32(r.mmu.Read<u64>(DATA + 32)),
                             u32(r.mmu.Read<u64>(DATA + 48)), u32(r.mmu.Read<u64>(DATA + 64))};
  const u32 expected_fprf[] = {0x5, 0x9, 0x5, 0x9};
  for (int i = 0; i < 4; i++)
  {
    CHECK_EQ(((fres_fpscrs[i] & FPSCR_ZX_BIT) != 0), true);
    CHECK_EQ(((fres_fpscrs[i] >> 12) & 0x1f), expected_fprf[i]);
    CHECK_EQ(((fres_fpscrs[i] & FPSCR_VXSQRT) != 0), false);
  }
  CHECK_EQ(r.mmu.Read<u64>(DATA + 24), INF_BITS);
  CHECK_EQ(r.mmu.Read<u64>(DATA + 40), NINF_BITS);
  CHECK_EQ(r.mmu.Read<u64>(DATA + 56), INF_BITS);
  CHECK_EQ(r.mmu.Read<u64>(DATA + 72), NINF_BITS);

  // lfs of a negative denormal single and of -0.0f is exact under NI=1, so the sign survives
  Machine l;
  l.mmu.Write<u32>(0x80400000, DATA);
  l.mmu.Write<u32>(0x80000000, DATA + 4);
  l.Run({li(4, DATA), mtfsfi(7, 4), LFS | (1u << 21) | (4u << 16) | 0, stfd(1, 16, 4),
         LFS | (2u << 21) | (4u << 16) | 4, stfd(2, 24, 4)});
  CHECK_EQ(l.mmu.Read<u64>(DATA + 16), 0xB800000000000000ull);
  CHECK_EQ(l.mmu.Read<u64>(DATA + 24), 0x8000000000000000ull);

  // A denormal divisor is zero under NI=1: x / denormal raises ZX, denormal / denormal is 0 / 0
  // (VXZDZ, default NaN). Jit64 must not run these natively, where the flags would be lost.
  constexpr u32 FDIV = (63u << 26) | (18 << 1);
  constexpr u32 FPSCR_ZX = 1u << (31 - 5);
  constexpr u32 FPSCR_VXZDZ = 1u << (31 - 10);
  Machine d;
  d.mmu.Write<u64>(std::bit_cast<u64>(1.0), DATA);
  d.mmu.Write<u64>(denormal, DATA + 8);
  d.mmu.Write<u64>(denormal | (u64(1) << 63), DATA + 16);
  for (const u32 ni : {0u, 4u})
  {
    d.Run({li(4, DATA), lfd(1, 0, 4), lfd(2, 8, 4), lfd(3, 16, 4), mtfsfi(7, ni),
           FDIV | (5u << 21) | (1u << 16) | (2u << 11), mffs(9), stfd(9, 32, 4),
           stfd(5, 40, 4), mtfsfi(7, ni),
           FDIV | (6u << 21) | (2u << 16) | (3u << 11), mffs(10), stfd(10, 48, 4), stfd(6, 56, 4)});
    const u32 zero_divide_fpscr = u32(d.mmu.Read<u64>(DATA + 32));
    CHECK_EQ(((zero_divide_fpscr & FPSCR_ZX) != 0), (ni != 0));
    CHECK_EQ(d.mmu.Read<u64>(DATA + 40), 0x7ff0000000000000ull);
    const u32 zero_by_zero_fpscr = u32(d.mmu.Read<u64>(DATA + 48));
    CHECK_EQ(((zero_by_zero_fpscr & FPSCR_VXZDZ) != 0), (ni != 0));
    CHECK_EQ(d.mmu.Read<u64>(DATA + 56), (ni ? 0x7ff8000000000000ull : std::bit_cast<u64>(-1.0)));
  }
  Common::FPU::LoadDefaultSIMDState();
}

// fadd/fsub/fmul/fdiv raise OX on an overflow and UX on an underflow (Book I 4.4), judged on the
// result rounded with an unbounded exponent, with tininess before rounding. A disabled overflow
// stores +-Inf or +-DBL_MAX by the rounding mode with FR=0; a disabled underflow stores the
// rounded result and raises UX only when it is inexact. Expected values are worked out by hand.
// With OE or UE the double ops store the result scaled by 2^-1536 or 2^1536 (Book I 4.4.3, 4.4.4),
// rounded with an unbounded exponent; XX, FI and FR describe that rounding. The single ops scale
// by 2^-192 or 2^192 and round to 24 bits.
void TestArithOverflowUnderflow()
{
  constexpr u32 FX = 0x80000000, FEX = 0x40000000, OX = 0x10000000, UX = 0x08000000;
  constexpr u32 XX = 0x02000000, FR = 0x00040000, FI = 0x00020000, ZX = 0x04000000;
  constexpr u32 PLUS_INF = 5 << 12, MINUS_INF = 9 << 12, PLUS_NORMAL = 4 << 12;
  constexpr u32 MINUS_NORMAL = 8 << 12, PLUS_DENORMAL = 0x14 << 12, MINUS_DENORMAL = 0x18 << 12;
  constexpr u32 PLUS_ZERO = 2 << 12, MINUS_ZERO = 0x12 << 12;
  constexpr u32 OE = 4, UE = 2, NI = 4;
  constexpr u64 MAX = 0x7fefffffffffffff, MIN_NORMAL = 0x0010000000000000;
  constexpr u64 INF = 0x7ff0000000000000, MINUS = 0x8000000000000000;
  constexpr u64 QUARTER_ULP = 0x7c80000000000000;        // 2^969, a quarter of an ulp of DBL_MAX
  constexpr u64 THREE_QUARTER_ULP = 0x7c98000000000000;  // 3 * 2^969
  constexpr u64 TWO_512 = 0x5ff0000000000000, TWO_M600 = 0x1a70000000000000;
  constexpr u64 TWO_600 = 0x6570000000000000, TWO_M450 = 0x23d0000000000000;
  constexpr u64 ONE_LESS_2_M53 = 0x3fefffffffffffff, HALF = 0x3fe0000000000000;
  constexpr u64 ONE = 0x3ff0000000000000, TWO = 0x4000000000000000;
  constexpr u64 LARGEST_DENORMAL = 0x000fffffffffffff, SMALLEST_DENORMAL = 1;
  // Single precision, as the doubles that a single register holds
  constexpr u64 FLT_MAX_BITS = 0x47efffffe0000000, TWO_103 = 0x4660000000000000;
  constexpr u64 TWO_100 = 0x4630000000000000, TWO_M100 = 0x39b0000000000000;
  constexpr u64 TWO_M126 = 0x3810000000000000, TWO_M149 = 0x36a0000000000000;
  constexpr u64 TWO_M180 = 0x34b0000000000000, TWO_M140 = 0x3730000000000000;
  constexpr u64 TWO_M140_UP = 0x3730080000000000;       // 2^-140 + 2^-149
  constexpr u64 TWO_M40_PLUS = 0x3d70000020000000;      // 2^-40 * (1 + 2^-23)
  constexpr u64 ONE_LESS_2_M24 = 0x3fefffffe0000000;    // 1 - 2^-24
  constexpr u64 LARGEST_SINGLE_DENORMAL = 0x380fffffc0000000;  // 2^-126 - 2^-149
  // The single FMA tie cases: a * c = 2^-150 - 2^-196 and b = 0x00080001 (2^-130 + 2^-149), so the
  // exact sum is just below the tie 0x80001.5 * 2^-149, which the double fma rounds onto
  constexpr u64 TIE_A = 0x3b40000020000000, TIE_C = 0x3b3fffffc0000000;  // 2^-75 * (1 +- 2^-23)
  constexpr u64 TIE_B = 0x37d0000200000000;                              // 0x80001 * 2^-149
  constexpr u64 TIE_B_UP = 0x37d0000400000000;                           // 0x80002 * 2^-149
  constexpr u64 TIE_B127 = 0x3800000040000000;                           // 0x400001 * 2^-149
  constexpr u64 TWO_M110 = 0x3910000000000000, TWO_M150 = 0x3690000000000000;
  // 2^-100 * (1 + 2^-23) * 2^-26 + (2^-150 - 2^-203): a tie of the normal single result
  constexpr u64 NORM_A = 0x39b0000020000000, NORM_C = 0x3e50000000000000;
  constexpr u64 NORM_B = 0x368fffffffffffff, NORM_RESULT = 0x3810000020000000;
  constexpr u64 A_18631 = 0x40d231c000000000;  // 18631
  constexpr u64 C_1801_2_103 = 0x470c240000000000;  // 1801 * 2^103
  enum Op
  {
    ADD,
    SUB,
    MUL,
    DIV,
    DIVS,
    ADDS,
    SUBS,
    MULS,
    FMADDS,
    FMSUBS,
    FNMADDS,
    FNMSUBS,
    FMADD,   // a * b + addend
    FMSUB,   // a * b - addend
    FNMADD,  // -(a * b + addend)
    FNMSUB   // -(a * b - addend)
  };
  struct Case
  {
    const char* name;
    Op op;
    u64 a;
    u64 b;
    u32 rn;       // FPSCR[RN], with FPSCR[NI] as bit 2
    u32 enables;  // FPSCR[VE OE UE ZE], as the field 6 immediate
    u64 result;
    u32 fpscr;    // everything but RN, NI and the enable bits
    u64 addend = 0;  // the fused ops' frB
  };
  const Case cases[] = {
      // Overflow, by rounding mode: DBL_MAX plus 3/4 ulp is above the RN tie and above DBL_MAX
      {"max+3/4ulp RN", ADD, MAX, THREE_QUARTER_ULP, 0, 0, INF, FX | OX | XX | FI | PLUS_INF},
      {"max+3/4ulp RZ", ADD, MAX, THREE_QUARTER_ULP, 1, 0, MAX, PLUS_NORMAL},
      {"max+3/4ulp RP", ADD, MAX, THREE_QUARTER_ULP, 2, 0, INF, FX | OX | XX | FI | PLUS_INF},
      {"max+3/4ulp RM", ADD, MAX, THREE_QUARTER_ULP, 3, 0, MAX, PLUS_NORMAL},
      // Below the tie only RP overflows
      {"max+1/4ulp RN", ADD, MAX, QUARTER_ULP, 0, 0, MAX, PLUS_NORMAL},
      {"max+1/4ulp RP", ADD, MAX, QUARTER_ULP, 2, 0, INF, FX | OX | XX | FI | PLUS_INF},
      // x >= 2^1024: DBL_MAX for the modes that round toward zero
      {"max+max RN", ADD, MAX, MAX, 0, 0, INF, FX | OX | XX | FI | PLUS_INF},
      {"max+max RZ", ADD, MAX, MAX, 1, 0, MAX, FX | OX | XX | FI | PLUS_NORMAL},
      {"max+max RP", ADD, MAX, MAX, 2, 0, INF, FX | OX | XX | FI | PLUS_INF},
      {"max+max RM", ADD, MAX, MAX, 3, 0, MAX, FX | OX | XX | FI | PLUS_NORMAL},
      {"-max-max RN", SUB, MINUS | MAX, MAX, 0, 0, MINUS | INF, FX | OX | XX | FI | MINUS_INF},
      {"-max-max RZ", SUB, MINUS | MAX, MAX, 1, 0, MINUS | MAX, FX | OX | XX | FI | MINUS_NORMAL},
      {"-max-max RP", SUB, MINUS | MAX, MAX, 2, 0, MINUS | MAX, FX | OX | XX | FI | MINUS_NORMAL},
      {"-max-max RM", SUB, MINUS | MAX, MAX, 3, 0, MINUS | INF, FX | OX | XX | FI | MINUS_INF},
      {"2^512*2^512 RN", MUL, TWO_512, TWO_512, 0, 0, INF, FX | OX | XX | FI | PLUS_INF},
      {"max/0.5 RZ", DIV, MAX, HALF, 1, 0, MAX, FX | OX | XX | FI | PLUS_NORMAL},
      {"max/0.5 RP", DIV, MAX, HALF, 2, 0, INF, FX | OX | XX | FI | PLUS_INF},
      {"max+max OE", ADD, MAX, MAX, 0, OE, 0x1fffffffffffffff, FX | FEX | OX | PLUS_NORMAL},
      // Infinity from a finite operand over zero is a divide by zero, not an overflow
      {"1/0", DIV, ONE, 0, 0, 0, INF, FX | ZX | PLUS_INF},
      // Underflow, by rounding mode: 2^-1200 is below half the smallest denormal
      {"2^-1200 RN", MUL, TWO_M600, TWO_M600, 0, 0, 0, FX | UX | XX | FI | PLUS_ZERO},
      {"2^-1200 RZ", MUL, TWO_M600, TWO_M600, 1, 0, 0, FX | UX | XX | FI | PLUS_ZERO},
      {"2^-1200 RP", MUL, TWO_M600, TWO_M600, 2, 0, SMALLEST_DENORMAL,
       FX | UX | XX | FI | FR | PLUS_DENORMAL},
      {"2^-1200 RM", MUL, TWO_M600, TWO_M600, 3, 0, 0, FX | UX | XX | FI | PLUS_ZERO},
      {"-2^-1200 RN", MUL, MINUS | TWO_M600, TWO_M600, 0, 0, MINUS, FX | UX | XX | FI | MINUS_ZERO},
      {"-2^-1200 RM", MUL, MINUS | TWO_M600, TWO_M600, 3, 0, MINUS | SMALLEST_DENORMAL,
       FX | UX | XX | FI | FR | MINUS_DENORMAL},
      {"2^-600/2^600 RP", DIV, TWO_M600, TWO_600, 2, 0, SMALLEST_DENORMAL,
       FX | UX | XX | FI | FR | PLUS_DENORMAL},
      {"2^-1200 UE", MUL, TWO_M600, TWO_M600, 0, UE, 0x54f0000000000000,
       FX | FEX | UX | PLUS_NORMAL},
      // Exact tiny results: no UX with UE=0, UX and no XX with UE=1
      {"2^-1050 exact", MUL, TWO_M600, TWO_M450, 0, 0, 0x0000000001000000, PLUS_DENORMAL},
      {"min-2^-1074 exact", ADD, MIN_NORMAL, MINUS | SMALLEST_DENORMAL, 0, 0, LARGEST_DENORMAL,
       PLUS_DENORMAL},
      {"min-2^-1074 UE", ADD, MIN_NORMAL, MINUS | SMALLEST_DENORMAL, 0, UE, 0x600ffffffffffffe,
       FX | FEX | UX | PLUS_NORMAL},
      // x - x is an exact zero, not tiny
      {"x-x UE", SUB, MIN_NORMAL, MIN_NORMAL, 0, UE, 0, PLUS_ZERO},
      // (1 - 2^-53) * 2^-1022 is a tie below the smallest normal that RN and RP round up to it.
      // The host reports no underflow there (x86 judges tininess after rounding), so this is also
      // the canary for the guest and toward-zero runs being reordered or merged.
      {"round up to min RN", MUL, ONE_LESS_2_M53, MIN_NORMAL, 0, 0, MIN_NORMAL,
       FX | UX | XX | FI | FR | PLUS_NORMAL},
      {"round up to min RZ", MUL, ONE_LESS_2_M53, MIN_NORMAL, 1, 0, LARGEST_DENORMAL,
       FX | UX | XX | FI | PLUS_DENORMAL},
      {"round up to min RP", MUL, ONE_LESS_2_M53, MIN_NORMAL, 2, 0, MIN_NORMAL,
       FX | UX | XX | FI | FR | PLUS_NORMAL},
      {"round up to min RM", MUL, ONE_LESS_2_M53, MIN_NORMAL, 3, 0, LARGEST_DENORMAL,
       FX | UX | XX | FI | PLUS_DENORMAL},
      {"round up to min UE", MUL, ONE_LESS_2_M53, MIN_NORMAL, 0, UE, 0x600fffffffffffff,
       FX | FEX | UX | PLUS_NORMAL},
      // NI=1: a denormal result is flushed, which loses accuracy; a denormal operand is zero
      {"2^-1050 NI", MUL, TWO_M600, TWO_M450, NI, 0, 0, FX | UX | XX | FI | PLUS_ZERO},
      {"min+2^-1074 NI", ADD, MIN_NORMAL, SMALLEST_DENORMAL, NI, 0, MIN_NORMAL, PLUS_NORMAL},
      {"2^-1074+2^-1074 NI", ADD, SMALLEST_DENORMAL, SMALLEST_DENORMAL, NI, 0, 0, PLUS_ZERO},
      // NI: a sum that is an exact denormal is flushed, which loses accuracy
      {"1.5min-min NI", SUB, 0x0018000000000000, MIN_NORMAL, NI, 0, 0, FX | UX | XX | FI | PLUS_ZERO},
      {"1.5min-min", SUB, 0x0018000000000000, MIN_NORMAL, 0, 0, 0x0008000000000000, PLUS_DENORMAL},
      // NI: tiny before rounding is flushed even when it rounds up to the smallest normal
      {"round up to min NI", MUL, ONE_LESS_2_M53, MIN_NORMAL, NI, 0, 0,
       FX | UX | XX | FI | PLUS_ZERO},
      // NI: a denormal operand is zero, so this product is an exact zero and not tiny
      {"denormal*1 NI UE", MUL, SMALLEST_DENORMAL, ONE, NI, UE, 0, PLUS_ZERO},
      // NI: a denormal divisor is zero
      {"1/denormal NI", DIV, ONE, SMALLEST_DENORMAL, NI, 0, INF, FX | ZX | PLUS_INF},
      // NI: a denormal dividend is zero too, so denormal/denormal is 0/0
      {"denormal/denormal NI", DIV, SMALLEST_DENORMAL, SMALLEST_DENORMAL, NI, 0, 0x7ff8000000000000,
       FX | 0x20000000 | 0x00200000 | 0x11000},
      // NI: a denormal dividend is zero when the divisor is normal too
      {"denormal/min NI", DIV, LARGEST_DENORMAL, MIN_NORMAL, NI, 0, 0, PLUS_ZERO},
      {"denormal/min NI single", DIVS, LARGEST_DENORMAL, MIN_NORMAL, NI, 0, 0, PLUS_ZERO},
      // Single precision. Overflow is judged on the result rounded to 24 bits with an unbounded
      // exponent: FLT_MAX + 2^103 is half an ulp above FLT_MAX, a tie that RN rounds up to 2^128,
      // while RZ and RM round it down to FLT_MAX without overflow
      {"fadds max+tie RN", ADDS, FLT_MAX_BITS, TWO_103, 0, 0, INF, FX | OX | XX | FI | PLUS_INF},
      {"fadds max+tie RZ", ADDS, FLT_MAX_BITS, TWO_103, 1, 0, FLT_MAX_BITS, PLUS_NORMAL},
      {"fadds max+tie RP", ADDS, FLT_MAX_BITS, TWO_103, 2, 0, INF, FX | OX | XX | FI | PLUS_INF},
      {"fadds max+tie RM", ADDS, FLT_MAX_BITS, TWO_103, 3, 0, FLT_MAX_BITS, PLUS_NORMAL},
      // 2 * FLT_MAX is above 2^128: RZ and RM clamp to FLT_MAX, with OX
      {"fadds 2max RN", ADDS, FLT_MAX_BITS, FLT_MAX_BITS, 0, 0, INF,
       FX | OX | XX | FI | PLUS_INF},
      {"fadds 2max RZ", ADDS, FLT_MAX_BITS, FLT_MAX_BITS, 1, 0, FLT_MAX_BITS,
       FX | OX | XX | FI | PLUS_NORMAL},
      {"fadds 2max RM", ADDS, FLT_MAX_BITS, FLT_MAX_BITS, 3, 0, FLT_MAX_BITS,
       FX | OX | XX | FI | PLUS_NORMAL},
      {"fsubs -2max RP", SUBS, MINUS | FLT_MAX_BITS, FLT_MAX_BITS, 2, 0, MINUS | FLT_MAX_BITS,
       FX | OX | XX | FI | MINUS_NORMAL},
      {"fsubs -2max RM", SUBS, MINUS | FLT_MAX_BITS, FLT_MAX_BITS, 3, 0, MINUS | INF,
       FX | OX | XX | FI | MINUS_INF},
      {"fmuls 2^200 RN", MULS, TWO_100, TWO_100, 0, 0, INF, FX | OX | XX | FI | PLUS_INF},
      {"fmuls 2^200 RZ", MULS, TWO_100, TWO_100, 1, 0, FLT_MAX_BITS, FX | OX | XX | FI | PLUS_NORMAL},
      {"fdivs 2^200 RP", DIVS, TWO_100, TWO_M100, 2, 0, INF, FX | OX | XX | FI | PLUS_INF},
      {"fdivs 2^200 RZ", DIVS, TWO_100, TWO_M100, 1, 0, FLT_MAX_BITS, FX | OX | XX | FI | PLUS_NORMAL},
      {"fmuls 2^200 OE", MULS, TWO_100, TWO_100, 0, OE, 0x4070000000000000,
       FX | FEX | OX | PLUS_NORMAL},
      {"fmadds 2max RN", FMADDS, FLT_MAX_BITS, TWO, 0, 0, INF, FX | OX | XX | FI | PLUS_INF},
      {"fmadds 2max RZ", FMADDS, FLT_MAX_BITS, TWO, 1, 0, FLT_MAX_BITS,
       FX | OX | XX | FI | PLUS_NORMAL},
      {"fmsubs 2max RM", FMSUBS, FLT_MAX_BITS, TWO, 3, 0, FLT_MAX_BITS,
       FX | OX | XX | FI | PLUS_NORMAL},
      {"fnmadds 2max RN", FNMADDS, FLT_MAX_BITS, TWO, 0, 0, MINUS | INF,
       FX | OX | XX | FI | MINUS_INF},
      {"fnmadds 2max RM", FNMADDS, FLT_MAX_BITS, TWO, 3, 0, MINUS | FLT_MAX_BITS,
       FX | OX | XX | FI | MINUS_NORMAL},
      {"fnmsubs 2max RZ", FNMSUBS, FLT_MAX_BITS, TWO, 1, 0, MINUS | FLT_MAX_BITS,
       FX | OX | XX | FI | MINUS_NORMAL},
      // 18631 * 1801 * 2^103 = FLT_MAX + 2^103, a tie to 2^128; minus 1 it is just below the tie, so
      // the single result is FLT_MAX with no overflow (the double fma alone rounds to the tie)
      {"fmadds below tie RN", FMADDS, A_18631, C_1801_2_103, 0, 0, FLT_MAX_BITS,
       FI | PLUS_NORMAL, MINUS | ONE},
      // fnmadds does not set FI on the ordinary path (known quirk), so none is expected here
      {"fnmadds below tie RN", FNMADDS, A_18631, C_1801_2_103, 0, 0, MINUS | FLT_MAX_BITS,
       MINUS_NORMAL, MINUS | ONE},
      // Underflow: 2^-200 is below half the smallest single denormal, 2^-150
      {"fmuls 2^-200 RN", MULS, TWO_M100, TWO_M100, 0, 0, 0, FX | UX | XX | FI | PLUS_ZERO},
      {"fmuls 2^-200 RZ", MULS, TWO_M100, TWO_M100, 1, 0, 0, FX | UX | XX | FI | PLUS_ZERO},
      {"fmuls 2^-200 RP", MULS, TWO_M100, TWO_M100, 2, 0, TWO_M149,
       FX | UX | XX | FI | FR | PLUS_DENORMAL},
      {"fmuls 2^-200 RM", MULS, TWO_M100, TWO_M100, 3, 0, 0, FX | UX | XX | FI | PLUS_ZERO},
      {"fmuls 2^-200 UE", MULS, TWO_M100, TWO_M100, 0, UE, 0x3f70000000000000,
       FX | FEX | UX | PLUS_NORMAL},
      {"fdivs 2^-200 RP", DIVS, TWO_M100, TWO_100, 2, 0, TWO_M149,
       FX | UX | XX | FI | FR | PLUS_DENORMAL},
      {"fmadds 2^-200 RN", FMADDS, TWO_M100, TWO_M100, 0, 0, 0, FX | UX | XX | FI | PLUS_ZERO},
      {"fmsubs 2^-200 RP", FMSUBS, TWO_M100, TWO_M100, 2, 0, TWO_M149,
       FX | UX | XX | FI | FR | PLUS_DENORMAL},
      {"fnmadds 2^-200 RN", FNMADDS, TWO_M100, TWO_M100, 0, 0, MINUS,
       FX | UX | XX | FI | MINUS_ZERO},
      {"fnmsubs 2^-200 RP", FNMSUBS, TWO_M100, TWO_M100, 2, 0, MINUS | TWO_M149,
       FX | UX | XX | FI | FR | MINUS_DENORMAL},
      // 2^-140 * (1 + 2^-23) is exact in double but not in single (the single denormals are
      // multiples of 2^-149), so UX comes from float(D) != D alone
      {"fmuls inexact in single RN", MULS, TWO_M100, TWO_M40_PLUS, 0, 0, TWO_M140,
       FX | UX | XX | FI | PLUS_DENORMAL},
      {"fmuls inexact in single RP", MULS, TWO_M100, TWO_M40_PLUS, 2, 0, TWO_M140_UP,
       FX | UX | XX | FI | FR | PLUS_DENORMAL},
      {"fmadds inexact in single RZ", FMADDS, TWO_M100, TWO_M40_PLUS, 1, 0, TWO_M140,
       FX | UX | XX | FI | PLUS_DENORMAL},
      {"fnmadds inexact in single RP", FNMADDS, TWO_M100, TWO_M40_PLUS, 2, 0, MINUS | TWO_M140_UP,
       FX | UX | XX | FI | FR | MINUS_DENORMAL},
      {"fmsubs inexact in single RM", FMSUBS, TWO_M100, TWO_M40_PLUS, 3, 0, TWO_M140,
       FX | UX | XX | FI | PLUS_DENORMAL},
      {"fnmsubs inexact in single RN", FNMSUBS, TWO_M100, TWO_M40_PLUS, 0, 0, MINUS | TWO_M140,
       FX | UX | XX | FI | MINUS_DENORMAL},
      // Double rounding on a single denormal result: the double fma lands on a tie of the single
      // denormal grid, which only the exact sum resolves
      {"fmadds denormal tie below RN", FMADDS, TIE_A, TIE_C, 0, 0, TIE_B,
       FX | UX | XX | FI | PLUS_DENORMAL, TIE_B},
      {"fmsubs denormal tie above RN", FMSUBS, TIE_A, TIE_C, 0, 0, MINUS | TIE_B,
       FX | UX | XX | FI | FR | MINUS_DENORMAL, TIE_B},
      {"fnmadds denormal tie below RN", FNMADDS, TIE_A, TIE_C, 0, 0, MINUS | TIE_B,
       FX | UX | XX | FI | MINUS_DENORMAL, TIE_B},
      {"fnmsubs denormal tie above RN", FNMSUBS, TIE_A, TIE_C, 0, 0, TIE_B,
       FX | UX | XX | FI | FR | PLUS_DENORMAL, TIE_B},
      {"fmadds denormal tie 2^-127 RN", FMADDS, TIE_A, TIE_C, 0, 0, TIE_B127,
       FX | UX | XX | FI | PLUS_DENORMAL, TIE_B127},
      {"fmsubs denormal tie 2^-127 RN", FMSUBS, TIE_A, TIE_C, 0, 0, MINUS | TIE_B127,
       FX | UX | XX | FI | FR | MINUS_DENORMAL, TIE_B127},
      // 2^-150 + 2^-210 is above the tie between 0 and 2^-149; the double fma gives 2^-150 itself
      {"fmadds denormal tie 2^-150 RN", FMADDS, TWO_M100, TWO_M110, 0, 0, TWO_M149,
       FX | UX | XX | FI | FR | PLUS_DENORMAL, TWO_M150},
      // The directed modes never double round
      {"fmadds denormal tie RZ", FMADDS, TIE_A, TIE_C, 1, 0, TIE_B,
       FX | UX | XX | FI | PLUS_DENORMAL, TIE_B},
      {"fmadds denormal tie RP", FMADDS, TIE_A, TIE_C, 2, 0, TIE_B_UP,
       FX | UX | XX | FI | FR | PLUS_DENORMAL, TIE_B},
      {"fmadds denormal tie RM", FMADDS, TIE_A, TIE_C, 3, 0, TIE_B,
       FX | UX | XX | FI | PLUS_DENORMAL, TIE_B},
      // NI=1 flushes the tiny result either way
      {"fmadds denormal tie NI", FMADDS, TIE_A, TIE_C, NI, 0, 0, FX | UX | XX | FI | PLUS_ZERO,
       TIE_B},
      // A tie of a normal result: the fix for it must stay as it was
      {"fmadds normal tie above 2^-126 RN", FMADDS, NORM_A, NORM_C, 0, 0, NORM_RESULT,
       FI | PLUS_NORMAL, NORM_B},
      // (1 - 2^-24) * 2^-126 is a tie between the largest denormal and 2^-126, which RN and RP
      // round up to the smallest normal
      {"fmuls round up to min RN", MULS, ONE_LESS_2_M24, TWO_M126, 0, 0, TWO_M126,
       FX | UX | XX | FI | FR | PLUS_NORMAL},
      {"fmuls round up to min RZ", MULS, ONE_LESS_2_M24, TWO_M126, 1, 0, LARGEST_SINGLE_DENORMAL,
       FX | UX | XX | FI | PLUS_DENORMAL},
      {"fmuls round up to min RP", MULS, ONE_LESS_2_M24, TWO_M126, 2, 0, TWO_M126,
       FX | UX | XX | FI | FR | PLUS_NORMAL},
      {"fmuls round up to min RM", MULS, ONE_LESS_2_M24, TWO_M126, 3, 0, LARGEST_SINGLE_DENORMAL,
       FX | UX | XX | FI | PLUS_DENORMAL},
      {"fmuls round up to min UE", MULS, ONE_LESS_2_M24, TWO_M126, 0, UE, 0x440fffffe0000000,
       FX | FEX | UX | PLUS_NORMAL},
      {"fmadds round up to min RN", FMADDS, ONE_LESS_2_M24, TWO_M126, 0, 0, TWO_M126,
       FX | UX | XX | FI | FR | PLUS_NORMAL},
      // 2^-126 - 2^-180 is below 2^-126, but the double sum is a tie that rounds to 2^-126
      // itself: the JIT must not take that result as an ordinary normal one
      {"fadds 2^-126-2^-180 RN", ADDS, TWO_M126, MINUS | TWO_M180, 0, 0, TWO_M126,
       FX | UX | XX | FI | FR | PLUS_NORMAL},
      {"fsubs 2^-126-2^-180 RP", SUBS, TWO_M126, TWO_M180, 2, 0, TWO_M126,
       FX | UX | XX | FI | FR | PLUS_NORMAL},
      {"fadds 2^-126-2^-180 RZ", ADDS, TWO_M126, MINUS | TWO_M180, 1, 0, LARGEST_SINGLE_DENORMAL,
       FX | UX | XX | FI | PLUS_DENORMAL},
      {"fadds 2^-126-2^-180 UE", ADDS, TWO_M126, MINUS | TWO_M180, 0, UE, 0x4410000000000000,
       FX | FEX | UX | XX | FI | FR | PLUS_NORMAL},
      // An exact tiny sum: no UX with UE=0, UX and no XX with UE=1
      {"fadds exact tiny", ADDS, TWO_M126, MINUS | TWO_M149, 0, 0, LARGEST_SINGLE_DENORMAL,
       PLUS_DENORMAL},
      {"fsubs exact tiny UE", SUBS, TWO_M126, TWO_M149, 0, UE, 0x440fffffc0000000,
       FX | FEX | UX | PLUS_NORMAL},
      // x - x is an exact zero, not tiny
      {"fsubs x-x UE", SUBS, TWO_M126, TWO_M126, 0, UE, 0, PLUS_ZERO},
      // NI=1: a tiny result is flushed, even when it rounds up to 2^-126 (in the double or the
      // single), and an exact tiny one loses accuracy by it
      {"fmuls round up to min NI", MULS, ONE_LESS_2_M24, TWO_M126, NI, 0, 0,
       FX | UX | XX | FI | PLUS_ZERO},
      {"fadds 2^-126-2^-180 NI", ADDS, TWO_M126, MINUS | TWO_M180, NI, 0, 0,
       FX | UX | XX | FI | PLUS_ZERO},
      {"fadds exact tiny NI", ADDS, TWO_M126, MINUS | TWO_M149, NI, 0, 0,
       FX | UX | XX | FI | PLUS_ZERO},
      {"fmuls inexact in single NI", MULS, TWO_M100, TWO_M40_PLUS, NI, 0, 0,
       FX | UX | XX | FI | PLUS_ZERO},
      {"fnmadds 2^-200 NI", FNMADDS, TWO_M100, TWO_M100, NI, 0, MINUS, FX | UX | XX | FI | MINUS_ZERO},
      // The fused ops: one rounding of a * b + addend, then the sign of fnm*. Overflow by mode
      {"fmadd 2max RN", FMADD, MAX, TWO, 0, 0, INF, FX | OX | XX | FI | PLUS_INF},
      {"fmadd 2max RZ", FMADD, MAX, TWO, 1, 0, MAX, FX | OX | XX | FI | PLUS_NORMAL},
      {"fmsub 2max RP", FMSUB, MAX, TWO, 2, 0, INF, FX | OX | XX | FI | PLUS_INF},
      {"fmsub 2max RM", FMSUB, MAX, TWO, 3, 0, MAX, FX | OX | XX | FI | PLUS_NORMAL},
      {"fnmadd 2max RN", FNMADD, MAX, TWO, 0, 0, MINUS | INF, FX | OX | XX | FI | MINUS_INF},
      {"fnmadd 2max RP", FNMADD, MAX, TWO, 2, 0, MINUS | INF, FX | OX | XX | FI | MINUS_INF},
      {"fnmadd 2max RM", FNMADD, MAX, TWO, 3, 0, MINUS | MAX, FX | OX | XX | FI | MINUS_NORMAL},
      {"fnmsub 2max RN", FNMSUB, MAX, TWO, 0, 0, MINUS | INF, FX | OX | XX | FI | MINUS_INF},
      {"fnmsub 2max RZ", FNMSUB, MAX, TWO, 1, 0, MINUS | MAX, FX | OX | XX | FI | MINUS_NORMAL},
      // The addend overflows the sum, or brings the product back in range (no overflow)
      {"fmadd max*1+max RN", FMADD, MAX, ONE, 0, 0, INF, FX | OX | XX | FI | PLUS_INF, MAX},
      {"fmsub max*1+max RN", FMSUB, MAX, ONE, 0, 0, INF, FX | OX | XX | FI | PLUS_INF,
       MINUS | MAX},
      {"fmadd max*2-max", FMADD, MAX, TWO, 0, 0, MAX, PLUS_NORMAL, MINUS | MAX},
      {"fmadd 2max OE", FMADD, MAX, TWO, 0, OE, 0x1fffffffffffffff, FX | FEX | OX | PLUS_NORMAL},
      // Underflow: 2^-1200 is below half the smallest denormal
      {"fmadd 2^-1200 RN", FMADD, TWO_M600, TWO_M600, 0, 0, 0, FX | UX | XX | FI | PLUS_ZERO},
      {"fmadd 2^-1200 RP", FMADD, TWO_M600, TWO_M600, 2, 0, SMALLEST_DENORMAL,
       FX | UX | XX | FI | FR | PLUS_DENORMAL},
      {"fmsub 2^-1200 RM", FMSUB, TWO_M600, TWO_M600, 3, 0, 0, FX | UX | XX | FI | PLUS_ZERO},
      {"fnmadd 2^-1200 RN", FNMADD, TWO_M600, TWO_M600, 0, 0, MINUS,
       FX | UX | XX | FI | MINUS_ZERO},
      {"fnmsub 2^-1200 RP", FNMSUB, TWO_M600, TWO_M600, 2, 0, MINUS | SMALLEST_DENORMAL,
       FX | UX | XX | FI | FR | MINUS_DENORMAL},
      {"fmadd 2^-1200 UE", FMADD, TWO_M600, TWO_M600, 0, UE, 0x54f0000000000000,
       FX | FEX | UX | PLUS_NORMAL},
      // Exact tiny sum of a normal product and a denormal addend: no UX with UE=0
      {"fmadd min*1-2^-1074", FMADD, MIN_NORMAL, ONE, 0, 0, LARGEST_DENORMAL, PLUS_DENORMAL,
       MINUS | SMALLEST_DENORMAL},
      {"fmadd min*1-2^-1074 UE", FMADD, MIN_NORMAL, ONE, 0, UE, 0x600ffffffffffffe,
       FX | FEX | UX | PLUS_NORMAL, MINUS | SMALLEST_DENORMAL},
      // (1 - 2^-53) * 2^-1022 rounds up to the smallest normal under RN and RP
      {"fmadd round up to min RN", FMADD, ONE_LESS_2_M53, MIN_NORMAL, 0, 0, MIN_NORMAL,
       FX | UX | XX | FI | FR | PLUS_NORMAL},
      {"fmsub round up to min RZ", FMSUB, ONE_LESS_2_M53, MIN_NORMAL, 1, 0, LARGEST_DENORMAL,
       FX | UX | XX | FI | PLUS_DENORMAL},
      {"fnmadd round up to min RP", FNMADD, ONE_LESS_2_M53, MIN_NORMAL, 2, 0, MINUS | MIN_NORMAL,
       FX | UX | XX | FI | FR | MINUS_NORMAL},
      {"fnmsub round up to min RM", FNMSUB, ONE_LESS_2_M53, MIN_NORMAL, 3, 0,
       MINUS | LARGEST_DENORMAL, FX | UX | XX | FI | MINUS_DENORMAL},
      // NI=1: a denormal addend is zero, and a tiny result is flushed
      {"fmsub min*1-2^-1074 NI", FMSUB, MIN_NORMAL, ONE, NI, 0, MIN_NORMAL, PLUS_NORMAL,
       SMALLEST_DENORMAL},
      {"fmadd 2^-1050 NI", FMADD, TWO_M600, TWO_M450, NI, 0, 0, FX | UX | XX | FI | PLUS_ZERO},
      {"fmsub 2^-1050 NI", FMSUB, TWO_M600, TWO_M450, NI, 0, 0, FX | UX | XX | FI | PLUS_ZERO},
      {"fnmadd 2^-1050 NI", FNMADD, TWO_M600, TWO_M450, NI, 0, MINUS,
       FX | UX | XX | FI | MINUS_ZERO},
      {"fnmsub 2^-1050 NI", FNMSUB, TWO_M600, TWO_M450, NI, 0, MINUS,
       FX | UX | XX | FI | MINUS_ZERO},
      {"fmadd round up to min NI", FMADD, ONE_LESS_2_M53, MIN_NORMAL, NI, 0, 0,
       FX | UX | XX | FI | PLUS_ZERO},
      // a * b == -addend exactly (2^-600 * 2^600 == 1): an exact zero is not tiny, -0 under RM
      {"fmadd cancel RN", FMADD, TWO_M600, TWO_600, 0, UE, 0, PLUS_ZERO, MINUS | ONE},
      {"fmadd cancel RM", FMADD, TWO_M600, TWO_600, 3, UE, MINUS, MINUS_ZERO, MINUS | ONE},
      {"fmsub cancel RN", FMSUB, TWO_M600, TWO_600, 0, UE, 0, PLUS_ZERO, ONE},
      {"fnmadd cancel RN", FNMADD, TWO_M600, TWO_600, 0, UE, MINUS, MINUS_ZERO, MINUS | ONE},
      {"fnmsub cancel RM", FNMSUB, TWO_M600, TWO_600, 3, 0, 0, PLUS_ZERO, ONE},
      // OE=1: the result is scaled by 2^-1536; XX, FI and FR describe the unbounded rounding
      {"fmul 2^1000*2^100 RN", MUL, 0x7e70000000000000, 0x4630000000000000, 0, OE,
       0x24b0000000000000, FX | FEX | OX | PLUS_NORMAL},
      {"fmul -2^1000*2^100 RN", MUL, 0xfe70000000000000, 0x4630000000000000, 0, OE,
       0xa4b0000000000000, FX | FEX | OX | MINUS_NORMAL},
      {"fmul U2^1000*U2^100 RN", MUL, 0x7e70000000000001, 0x4630000000000001, 0, OE,
       0x24b0000000000002, FX | FEX | OX | XX | FI | PLUS_NORMAL},
      {"fmul U2^1000*U2^100 RZ", MUL, 0x7e70000000000001, 0x4630000000000001, 1, OE,
       0x24b0000000000002, FX | FEX | OX | XX | FI | PLUS_NORMAL},
      {"fmul U2^1000*U2^100 RP", MUL, 0x7e70000000000001, 0x4630000000000001, 2, OE,
       0x24b0000000000003, FX | FEX | OX | XX | FI | FR | PLUS_NORMAL},
      {"fmul U2^1000*U2^100 RM", MUL, 0x7e70000000000001, 0x4630000000000001, 3, OE,
       0x24b0000000000002, FX | FEX | OX | XX | FI | PLUS_NORMAL},
      {"fmul carry RN", MUL, 0x7e76a09e667f3bcf, 0x4636a09e667f3bca, 0, OE,
       0x24c0000000000000, FX | FEX | OX | XX | FI | FR | PLUS_NORMAL},
      {"fmul carry RZ", MUL, 0x7e76a09e667f3bcf, 0x4636a09e667f3bca, 1, OE,
       0x24bfffffffffffff, FX | FEX | OX | XX | FI | PLUS_NORMAL},
      {"fmul carry RP", MUL, 0x7e76a09e667f3bcf, 0x4636a09e667f3bca, 2, OE,
       0x24c0000000000000, FX | FEX | OX | XX | FI | FR | PLUS_NORMAL},
      {"fmul carry RM", MUL, 0x7e76a09e667f3bcf, 0x4636a09e667f3bca, 3, OE,
       0x24bfffffffffffff, FX | FEX | OX | XX | FI | PLUS_NORMAL},
      {"fdiv 2^1000/2^-1074 RN", DIV, 0x7e70000000000000, 0x0000000000000001, 0, OE,
       0x6190000000000000, FX | FEX | OX | PLUS_NORMAL},
      {"fadd max+3/4ulp RN", ADD, 0x7fefffffffffffff, 0x7c98000000000000, 0, OE,
       0x1ff0000000000000, FX | FEX | OX | XX | FI | FR | PLUS_NORMAL},
      {"fadd max+3/4ulp RZ", ADD, 0x7fefffffffffffff, 0x7c98000000000000, 1, OE,
       0x7fefffffffffffff, PLUS_NORMAL},
      {"fadd max+3/4ulp RP", ADD, 0x7fefffffffffffff, 0x7c98000000000000, 2, OE,
       0x1ff0000000000000, FX | FEX | OX | XX | FI | FR | PLUS_NORMAL},
      {"fadd max+3/4ulp RM", ADD, 0x7fefffffffffffff, 0x7c98000000000000, 3, OE,
       0x7fefffffffffffff, PLUS_NORMAL},
      {"fadd max+2^-1000 RN", ADD, 0x7fefffffffffffff, 0x0170000000000000, 0, OE,
       0x7fefffffffffffff, PLUS_NORMAL},
      {"fadd max+2^-1000 RZ", ADD, 0x7fefffffffffffff, 0x0170000000000000, 1, OE,
       0x7fefffffffffffff, PLUS_NORMAL},
      {"fadd max+2^-1000 RP", ADD, 0x7fefffffffffffff, 0x0170000000000000, 2, OE,
       0x1ff0000000000000, FX | FEX | OX | XX | FI | FR | PLUS_NORMAL},
      {"fadd max+2^-1000 RM", ADD, 0x7fefffffffffffff, 0x0170000000000000, 3, OE,
       0x7fefffffffffffff, PLUS_NORMAL},
      {"fadd 2^-1000+max RP", ADD, 0x0170000000000000, 0x7fefffffffffffff, 2, OE,
       0x1ff0000000000000, FX | FEX | OX | XX | FI | FR | PLUS_NORMAL},
      {"fsub -max-2^-1000 RM", SUB, 0xffefffffffffffff, 0x0170000000000000, 3, OE,
       0x9ff0000000000000, FX | FEX | OX | XX | FI | FR | MINUS_NORMAL},
      {"fmadd 2^1000*2^24-2^-1000 RN", FMADD, 0x7e70000000000000, 0x4170000000000000, 0, OE,
       0x1ff0000000000000, FX | FEX | OX | XX | FI | FR | PLUS_NORMAL, 0x8170000000000000},
      {"fmadd 2^1000*2^24-2^-1000 RZ", FMADD, 0x7e70000000000000, 0x4170000000000000, 1, OE,
       0x7fefffffffffffff, PLUS_NORMAL, 0x8170000000000000},
      {"fmadd 2^1000*2^24-2^-1000 RM", FMADD, 0x7e70000000000000, 0x4170000000000000, 3, OE,
       0x7fefffffffffffff, PLUS_NORMAL, 0x8170000000000000},
      {"fmsub max*2-2^-1000 RZ", FMSUB, 0x7fefffffffffffff, 0x4000000000000000, 1, OE,
       0x1ffffffffffffffe, FX | FEX | OX | XX | FI | PLUS_NORMAL, 0x0170000000000000},
      {"fmadd clamp RN", FMADD, 0x7e70000000000001, 0x416fffffffffffff, 0, OE,
       0x1ff0000000000000, FX | FEX | OX | XX | FI | PLUS_NORMAL, 0x0170000000000000},
      // UE=1: the result is scaled by 2^1536 and rounded at 53 bits, not as a denormal
      {"fmul U2^-600^2 RN", MUL, 0x1a70000000000001, 0x1a70000000000001, 0, UE,
       0x54f0000000000002, FX | FEX | UX | XX | FI | PLUS_NORMAL},
      {"fmul U2^-600^2 RZ", MUL, 0x1a70000000000001, 0x1a70000000000001, 1, UE,
       0x54f0000000000002, FX | FEX | UX | XX | FI | PLUS_NORMAL},
      {"fmul U2^-600^2 RP", MUL, 0x1a70000000000001, 0x1a70000000000001, 2, UE,
       0x54f0000000000003, FX | FEX | UX | XX | FI | FR | PLUS_NORMAL},
      {"fmul U2^-600^2 RM", MUL, 0x1a70000000000001, 0x1a70000000000001, 3, UE,
       0x54f0000000000002, FX | FEX | UX | XX | FI | PLUS_NORMAL},
      {"fmul U2^-700*2^-330 RN", MUL, 0x1430000000000001, 0x2b50000000000000, 0, UE,
       0x5f90000000000001, FX | FEX | UX | PLUS_NORMAL},
      {"fmul 2^-1074^2 RN", MUL, 0x0000000000000001, 0x0000000000000001, 0, UE,
       0x19b0000000000000, FX | FEX | UX | PLUS_NORMAL},
      {"fdiv 2^-1074/1 RN", DIV, 0x0000000000000001, 0x3ff0000000000000, 0, UE,
       0x5cd0000000000000, FX | FEX | UX | PLUS_NORMAL},
      {"fsub min-2^-1074 RN", SUB, 0x0010000000000000, 0x0000000000000001, 0, UE,
       0x600ffffffffffffe, FX | FEX | UX | PLUS_NORMAL},
      {"fmadd 2^-600^2+2^-1030 RN", FMADD, 0x1a70000000000000, 0x1a70000000000000, 0, UE,
       0x5f90000000000000, FX | FEX | UX | XX | FI | PLUS_NORMAL, 0x0000100000000000},
      {"fmadd 2^-600^2+2^-1030 RZ", FMADD, 0x1a70000000000000, 0x1a70000000000000, 1, UE,
       0x5f90000000000000, FX | FEX | UX | XX | FI | PLUS_NORMAL, 0x0000100000000000},
      {"fmadd 2^-600^2+2^-1030 RP", FMADD, 0x1a70000000000000, 0x1a70000000000000, 2, UE,
       0x5f90000000000001, FX | FEX | UX | XX | FI | FR | PLUS_NORMAL, 0x0000100000000000},
      {"fmadd 2^-600^2+2^-1030 RM", FMADD, 0x1a70000000000000, 0x1a70000000000000, 3, UE,
       0x5f90000000000000, FX | FEX | UX | XX | FI | PLUS_NORMAL, 0x0000100000000000},
      {"fmadd -2^-600*2^-600+2^-1030 RN", FMADD, 0x9a70000000000000, 0x1a70000000000000, 0, UE,
       0x5f90000000000000, FX | FEX | UX | XX | FI | FR | PLUS_NORMAL, 0x0000100000000000},
      {"fmadd -2^-600*2^-600+2^-1030 RZ", FMADD, 0x9a70000000000000, 0x1a70000000000000, 1, UE,
       0x5f8fffffffffffff, FX | FEX | UX | XX | FI | PLUS_NORMAL, 0x0000100000000000},
      {"fmadd -2^-600*2^-600+2^-1030 RP", FMADD, 0x9a70000000000000, 0x1a70000000000000, 2, UE,
       0x5f90000000000000, FX | FEX | UX | XX | FI | FR | PLUS_NORMAL, 0x0000100000000000},
      {"fmadd -2^-600*2^-600+2^-1030 RM", FMADD, 0x9a70000000000000, 0x1a70000000000000, 3, UE,
       0x5f8fffffffffffff, FX | FEX | UX | XX | FI | PLUS_NORMAL, 0x0000100000000000},
      {"fmadd 2^-600^2-2^-1030 RN", FMADD, 0x1a70000000000000, 0x1a70000000000000, 0, UE,
       0xdf90000000000000, FX | FEX | UX | XX | FI | FR | MINUS_NORMAL, 0x8000100000000000},
      {"fmadd 2^-600^2-2^-1030 RZ", FMADD, 0x1a70000000000000, 0x1a70000000000000, 1, UE,
       0xdf8fffffffffffff, FX | FEX | UX | XX | FI | MINUS_NORMAL, 0x8000100000000000},
      {"fmadd 2^-600^2-2^-1030 RP", FMADD, 0x1a70000000000000, 0x1a70000000000000, 2, UE,
       0xdf8fffffffffffff, FX | FEX | UX | XX | FI | MINUS_NORMAL, 0x8000100000000000},
      {"fmadd 2^-600^2-2^-1030 RM", FMADD, 0x1a70000000000000, 0x1a70000000000000, 3, UE,
       0xdf90000000000000, FX | FEX | UX | XX | FI | FR | MINUS_NORMAL, 0x8000100000000000},
      // NI=1: a tiny result stays flushed to zero, it is not scaled
      {"fmul 2^-1200 NI UE", MUL, TWO_M600, TWO_M600, NI, UE, 0,
       FX | FEX | UX | XX | FI | PLUS_ZERO},
      // Single ops: 2^-192 / 2^192, rounded to 24 bits. The tie row needs the bit-28 tie fix.
      {"fmuls S1 2^100^2 RN", MULS, 0x4630000020000000, 0x4630000020000000, 0, OE,
       0x4070000040000000, FX | FEX | OX | XX | FI | PLUS_NORMAL},
      {"fmuls S1 2^100^2 RP", MULS, 0x4630000020000000, 0x4630000020000000, 2, OE,
       0x4070000060000000, FX | FEX | OX | XX | FI | FR | PLUS_NORMAL},
      {"fdivs 2^100/2^-149 RN", DIVS, 0x4630000000000000, 0x36a0000000000000, 0, OE,
       0x4380000000000000, FX | FEX | OX | PLUS_NORMAL},
      {"fadds FLT_MAX+2^-100 RN", ADDS, 0x47efffffe0000000, 0x39b0000000000000, 0, OE,
       0x47efffffe0000000, PLUS_NORMAL},
      {"fadds FLT_MAX+2^-100 RP", ADDS, 0x47efffffe0000000, 0x39b0000000000000, 2, OE,
       0x3bf0000000000000, FX | FEX | OX | XX | FI | FR | PLUS_NORMAL},
      {"fadds FLT_MAX*2 RN", ADDS, 0x47efffffe0000000, 0x47efffffe0000000, 0, OE,
       0x3bffffffe0000000, FX | FEX | OX | PLUS_NORMAL},
      {"fmadds FLT_MAX*2+0 RN", FMADDS, 0x47efffffe0000000, 0x4000000000000000, 0, OE,
       0x3bffffffe0000000, FX | FEX | OX | PLUS_NORMAL, 0x0000000000000000},
      {"fmadds FLT_MAX*2+0 RZ", FMADDS, 0x47efffffe0000000, 0x4000000000000000, 1, OE,
       0x3bffffffe0000000, FX | FEX | OX | PLUS_NORMAL, 0x0000000000000000},
      {"fmuls S1 2^-100^2 RM", MULS, 0x39b0000020000000, 0x39b0000020000000, 3, UE,
       0x3f70000040000000, FX | FEX | UX | XX | FI | PLUS_NORMAL},
      {"fmuls S1 2^-100^2 RP", MULS, 0x39b0000020000000, 0x39b0000020000000, 2, UE,
       0x3f70000060000000, FX | FEX | UX | XX | FI | FR | PLUS_NORMAL},
      {"fmadds 2^-100^2+2^-149 RN", FMADDS, 0x39b0000000000000, 0x39b0000000000000, 0, UE,
       0x42a0000000000000, FX | FEX | UX | XX | FI | PLUS_NORMAL, 0x36a0000000000000},
      {"fmadds 2^-100^2+2^-149 RP", FMADDS, 0x39b0000000000000, 0x39b0000000000000, 2, UE,
       0x42a0000020000000, FX | FEX | UX | XX | FI | FR | PLUS_NORMAL, 0x36a0000000000000},
      {"fmadds tie RN", FMADDS, 0x3b3ffe0820000000, 0x3b3000fc00000000, 0, UE,
       0x4400181ca0000000, FX | FEX | UX | XX | FI | FR | PLUS_NORMAL, 0x3800181c80000000},
      // A zero product leaves the addend as the sum, which is still rounded to 24 bits
      {"fmadds 0+c UE", FMADDS, 0, 0x36ae039020000000, 0, UE, 0x42a0000020000000,
       FX | FEX | UX | XX | FI | FR | PLUS_NORMAL, 0x36a0000010000001},
      {"fadds 0+(1+2^-52)2^-140 UE", ADDS, 0, 0x3730000000000001, 0, UE, 0x4330000000000000,
       FX | FEX | UX | XX | FI | PLUS_NORMAL},
      {"fmsubs 0-c OE", FMSUBS, 0, ONE, 0, OE, 0xbbf0000000000000,
       FX | FEX | OX | XX | FI | FR | MINUS_NORMAL, 0x47efffffffffff26},
      // The JIT runs these ops natively only for operands that are zero or have an exponent field
      // in a window per op (FPArithWindow.h): add and sub [53, 0x7FD], mul and fma [512, 1534], div
      // [512, 1533]. Each pair of rows is just inside, and just outside, an edge of a window.
      // add and sub, lower edge: operands with exponent field 53 sum to the smallest normal,
      // those with field 52 to 2^-1023, which is tiny
      {"fadd e53 UE", ADD, 0x0350000000000001, MINUS | 0x0350000000000000, 0, UE, MIN_NORMAL,
       PLUS_NORMAL},
      {"fadd e52 NI", ADD, 0x0340000000000001, MINUS | 0x0340000000000000, NI, 0, 0,
       FX | UX | XX | FI | PLUS_ZERO},
      {"fsub e53 UE", SUB, 0x0350000000000001, 0x0350000000000000, 0, UE, MIN_NORMAL, PLUS_NORMAL},
      {"fsub e52 NI", SUB, 0x0340000000000001, 0x0340000000000000, NI, 0, 0,
       FX | UX | XX | FI | PLUS_ZERO},
      // Upper edge: the largest operands with field 0x7FD sum to DBL_MAX
      {"fadd e7FD", ADD, 0x7FDFFFFFFFFFFFFF, 0x7FDFFFFFFFFFFFFF, 0, 0, MAX, PLUS_NORMAL},
      {"fadd e7FE", ADD, 0x7FE0000000000000, 0x7FE0000000000000, 0, 0, INF,
       FX | OX | XX | FI | PLUS_INF},
      {"fsub e7FD", SUB, 0x7FDFFFFFFFFFFFFF, MINUS | 0x7FDFFFFFFFFFFFFF, 0, 0, MAX, PLUS_NORMAL},
      {"fsub e7FE", SUB, 0x7FE0000000000000, MINUS | 0x7FE0000000000000, 0, 0, INF,
       FX | OX | XX | FI | PLUS_INF},
      // mul: field sums 1024 (2^-1022) and 1023 (2^-1023); 2^1022 and 2^1024
      {"fmul e512 UE", MUL, 0x2000000000000000, 0x2000000000000000, 0, UE, MIN_NORMAL, PLUS_NORMAL},
      {"fmul e511 NI", MUL, 0x1FF0000000000000, 0x2000000000000000, NI, 0, 0,
       FX | UX | XX | FI | PLUS_ZERO},
      {"fmul e1534", MUL, 0x5FE0000000000000, 0x5FE0000000000000, 0, 0, 0x7FD0000000000000,
       PLUS_NORMAL},
      {"fmul e1535 RZ", MUL, TWO_512, TWO_512, 1, 0, MAX, FX | OX | XX | FI | PLUS_NORMAL},
      // div: 2^-511 / 2^510 is 2^-1021 and passes. 2^-511 / (1.5 * 2^511) and 2^-512 / (1.5 * 2^510)
      // are tiny: their fields differ by 1022
      {"fdiv e512/e1533", DIV, 0x2000000000000000, 0x5FD0000000000000, 0, 0, 0x0020000000000000,
       PLUS_NORMAL},
      {"fdiv e512/e1534 RZ", DIV, 0x2000000000000000, 0x5FE8000000000000, 1, 0, 0x000AAAAAAAAAAAAA,
       FX | UX | XX | FI | PLUS_DENORMAL},
      {"fdiv e511/e1533 RZ", DIV, 0x1FF0000000000000, 0x5FD8000000000000, 1, 0, 0x000AAAAAAAAAAAAA,
       FX | UX | XX | FI | PLUS_DENORMAL},
      {"fdiv e1533/e512", DIV, 0x5FD0000000000000, 0x2000000000000000, 0, 0, 0x7FC0000000000000,
       PLUS_NORMAL},
      // fmadd family, as mul with a zero addend
      {"fmadd e512 UE", FMADD, 0x2000000000000000, 0x2000000000000000, 0, UE, MIN_NORMAL,
       PLUS_NORMAL},
      {"fmadd e511 NI", FMADD, 0x1FF0000000000000, 0x2000000000000000, NI, 0, 0,
       FX | UX | XX | FI | PLUS_ZERO},
      {"fmsub e1534", FMSUB, 0x5FE0000000000000, 0x5FE0000000000000, 0, 0, 0x7FD0000000000000,
       PLUS_NORMAL},
      {"fnmadd e1535 RN", FNMADD, TWO_512, TWO_512, 0, 0, MINUS | INF,
       FX | OX | XX | FI | MINUS_INF},
      {"fnmsub e1535 RZ", FNMSUB, TWO_512, TWO_512, 1, 0, MINUS | MAX,
       FX | OX | XX | FI | MINUS_NORMAL},
      // A zero operand is exact and stays native next to an operand in the window; next to one
      // outside it (a denormal, here) it runs the interpreter
      {"0+1", ADD, 0, ONE, 0, 0, ONE, PLUS_NORMAL},
      {"-0*1", MUL, MINUS, ONE, 0, 0, MINUS, MINUS_ZERO},
      {"0/1", DIV, 0, ONE, 0, 0, 0, PLUS_ZERO},
      {"fmadd 0*1+1", FMADD, 0, ONE, 0, 0, ONE, PLUS_NORMAL, ONE},
      {"fmadd 1*1+0", FMADD, ONE, ONE, 0, 0, ONE, PLUS_NORMAL, 0},
      {"0+denormal UE", ADD, 0, SMALLEST_DENORMAL, 0, UE, 0x5cd0000000000000,
       FX | FEX | UX | PLUS_NORMAL},
      {"0-denormal UE", SUB, 0, SMALLEST_DENORMAL, 0, UE, 0xdcd0000000000000,
       FX | FEX | UX | MINUS_NORMAL},
      {"fmadd 0*32+denormal UE", FMADD, 0, 0x4040000000000000, 0, UE, 0x5cd0000000000000,
       FX | FEX | UX | PLUS_NORMAL, SMALLEST_DENORMAL},
      {"denormal*0 NI", MUL, SMALLEST_DENORMAL, 0, NI, 0, 0, PLUS_ZERO},
  };
  for (const Case& c : cases)
  {
    Machine m;
    m.mmu.Write<u64>(c.a, DATA);
    m.mmu.Write<u64>(c.b, DATA + 8);
    m.mmu.Write<u64>(c.addend, DATA + 32);
    u32 op;
    switch (c.op)
    {
    case ADD:
      op = fadd(2, 1, 3);
      break;
    case SUB:
      op = fsub(2, 1, 3);
      break;
    case MUL:
      op = fmul(2, 1, 3);
      break;
    case DIV:
      op = fdiv(2, 1, 3);
      break;
    case DIVS:
      op = fdivs(2, 1, 3);
      break;
    case ADDS:
      op = fadds(2, 1, 3);
      break;
    case SUBS:
      op = fsubs(2, 1, 3);
      break;
    case MULS:
      op = fmuls(2, 1, 3);
      break;
    case FMADDS:
      op = fmadds(2, 1, 3, 5);
      break;
    case FMSUBS:
      op = fmsubs(2, 1, 3, 5);
      break;
    case FNMADDS:
      op = fnmadds(2, 1, 3, 5);
      break;
    case FNMSUBS:
      op = fnmsubs(2, 1, 3, 5);
      break;
    case FMADD:
      op = fmadd(2, 1, 3, 5);
      break;
    case FMSUB:
      op = fmsub(2, 1, 3, 5);
      break;
    case FNMADD:
      op = fnmadd(2, 1, 3, 5);
      break;
    default:
      op = fnmsub(2, 1, 3, 5);
      break;
    }
    m.Run({li(4, DATA), lfd(1, 0, 4), lfd(3, 8, 4), lfd(5, 32, 4), mtfsfi(6, c.enables),
           mtfsfi(7, c.rn), op, mffs(4), stfd(2, 16, 4), stfd(4, 24, 4)});
    const int failures = s_failures;
    CHECK_EQ(m.mmu.Read<u64>(DATA + 16), c.result);
    CHECK_EQ(u32(m.mmu.Read<u64>(DATA + 24)) & ~0xffu, c.fpscr);
    if (s_failures != failures)
      std::printf("arith case \"%s\"\n", c.name);
  }
  Common::FPU::LoadDefaultSIMDState();
}

// Pins a documented deviation from Book I 4.4.5: an ordinary inexact result (no overflow, no
// underflow) never sets XX or FR, on any core, as upstream Dolphin. fadd, fdiv, fmadd and fadds
// leave FI and FR alone; fmul and fmuls always clear them. (fmadds sets FI on an inexact single
// rounding; it has no row here.) Setting them per operation would cost the JIT FP kernels an
// estimated 1.5 to 2.2 times (decision D1 in the inexact-fi-fr plan). A future change that
// maintains them must update these rows on purpose. The operands sit inside the JIT native
// windows, so the "jit" core runs them natively (jit-cold runs each block once, in the
// interpreter). Results are correctly rounded values from an exact reference (Python floats,
// math.fma, Fractions); the fmadd row does not tell a fused from an unfused multiply-add.
void TestInexactLeavesFlagsAlone()
{
  constexpr u32 XX = 0x02000000, FR_FI = 0x00060000, PLUS_NORMAL = 4 << 12;
  enum Op
  {
    ADD,
    MUL,
    DIV,
    FMADD,
    ADDS,
    MULS
  };
  struct Case
  {
    const char* name;
    Op op;
    u64 a;
    u64 b;
    u64 addend;
    u64 result;
    bool xx_first;    // XX is already set, and must stay set
    bool fifr_first;  // FI and FR are already set: fmul and fmuls clear them, the rest keep them
  };
  const Case cases[] = {
      {"fadd 1+0.1", ADD, 0x3ff0000000000000, 0x3fb999999999999a, 0, 0x3ff199999999999a, false,
       false},
      {"fmul 0.1*0.3", MUL, 0x3fb999999999999a, 0x3fd3333333333333, 0, 0x3f9eb851eb851eb8, false,
       false},
      {"fdiv 1/3", DIV, 0x3ff0000000000000, 0x4008000000000000, 0, 0x3fd5555555555555, false,
       false},
      {"fmadd 0.1*0.3+0.7", FMADD, 0x3fb999999999999a, 0x3fd3333333333333, 0x3fe6666666666666,
       0x3fe75c28f5c28f5c, false, false},
      {"fadds 0.1f+0.3f", ADDS, 0x3fb99999a0000000, 0x3fd3333340000000, 0, 0x3fd99999a0000000,
       false, false},
      {"fmuls 0.1f*0.3f", MULS, 0x3fb99999a0000000, 0x3fd3333340000000, 0, 0x3f9eb85200000000,
       false, false},
      {"fadd XX stays", ADD, 0x3ff0000000000000, 0x3fb999999999999a, 0, 0x3ff199999999999a, true,
       false},
      {"fmul XX stays", MUL, 0x3fb999999999999a, 0x3fd3333333333333, 0, 0x3f9eb851eb851eb8, true,
       false},
      {"fadd FI FR stay", ADD, 0x3ff0000000000000, 0x3fb999999999999a, 0, 0x3ff199999999999a,
       false, true},
      {"fdiv FI FR stay", DIV, 0x3ff0000000000000, 0x4008000000000000, 0, 0x3fd5555555555555,
       false, true},
      {"fmul FI FR cleared", MUL, 0x3fb999999999999a, 0x3fd3333333333333, 0, 0x3f9eb851eb851eb8,
       false, true},
      {"fmuls FI FR cleared", MULS, 0x3fb99999a0000000, 0x3fd3333340000000, 0, 0x3f9eb85200000000,
       false, true},
  };
  for (const Case& c : cases)
  {
    Machine m;
    m.mmu.Write<u64>(c.a, DATA);
    m.mmu.Write<u64>(c.b, DATA + 8);
    m.mmu.Write<u64>(c.addend, DATA + 32);
    u32 op;
    switch (c.op)
    {
    case ADD:
      op = fadd(2, 1, 3);
      break;
    case MUL:
      op = fmul(2, 1, 3);
      break;
    case DIV:
      op = fdiv(2, 1, 3);
      break;
    case FMADD:
      op = fmadd(2, 1, 3, 5);
      break;
    case ADDS:
      op = fadds(2, 1, 3);
      break;
    default:
      op = fmuls(2, 1, 3);
      break;
    }
    // mtfsfi 1, 2 sets XX (field 1 holds UX ZX XX VXSNAN); mtfsfi 3, 6 sets FR and FI (field 3
    // holds VXVC FR FI FPRF.C); mffs before and after the op
    m.Run({li(4, DATA), lfd(1, 0, 4), lfd(3, 8, 4), lfd(5, 32, 4),
           c.xx_first ? mtfsfi(1, 2) : mtfsfi(7, 0), mtfsfi(3, c.fifr_first ? 6 : 0), mffs(6), op,
           mffs(4), stfd(2, 16, 4), stfd(4, 24, 4), stfd(6, 40, 4)});
    const int failures = s_failures;
    const u32 before = u32(m.mmu.Read<u64>(DATA + 40));
    const u32 after = u32(m.mmu.Read<u64>(DATA + 24));
    const bool clears = c.op == MUL || c.op == MULS;
    CHECK_EQ(m.mmu.Read<u64>(DATA + 16), c.result);
    CHECK_EQ(before & XX, c.xx_first ? XX : 0u);
    CHECK_EQ(before & FR_FI, c.fifr_first ? FR_FI : 0u);
    // Only FPRF changes, and FI and FR when the op clears them; XX is what the preset left it
    const u32 changes = 0x1f000u | (clears ? FR_FI : 0u);
    CHECK_EQ(after & ~changes, before & ~changes);
    CHECK_EQ(after & FR_FI, clears ? 0u : before & FR_FI);
    CHECK_EQ(after & 0x1f000u, PLUS_NORMAL);
    if (s_failures != failures)
      std::printf("inexact case \"%s\"\n", c.name);
  }
  Common::FPU::LoadDefaultSIMDState();
}

// The guest idiom lwz; cmpw; bne; isync; lwz is an acquire: a guest thread that reads a flag and
// then, after the isync, the data the flag guards, must not see data older than the flag. A branch
// does not order loads on aarch64, so the interpreter's isync has to be a real fence. The writer
// keeps storing increasing values with no handshake, so the reader's branch is always predicted
// right and its loads can run out of order. Without the fence this fails only on weakly ordered
// hardware, and only some of the time.
void TestIsyncAcquire()
{
  constexpr u32 FLAG = DATA;
  constexpr u32 DATA_WORD = DATA + 0x100;  // another cache line
  constexpr s32 READS_HIGH = 0x100;        // 0x1000000 reads

  // r3 is the flag, r5 the data read after it, r9 counts the reads where the data is older
  const std::vector<u32> code = {
      li(4, DATA), li(9, 0), addis(5, 0, READS_HIGH), mtspr(SPR_CTR, 5),
      lwz(3, FLAG - DATA, 4),              // loop:
      cmpw(0, 3, 3),
      bne(4),                              // never taken: makes the isync's control dependency
      isync(),
      lwz(5, DATA_WORD - DATA, 4),
      cmpw(0, 5, 3),
      bge(8),
      addi(9, 9, 1),                       // stale data
      bdnz(-32),                           // loop
  };

  // The reader is a guest thread of the writer's process: it makes its own context
  Machine writer;
  writer.Load(code);
  std::atomic<bool> done = false;
  u32 end_pc = 0;
  u32 stale_reads = 0;
  std::thread reader_thread([&] {
    Machine reader(writer);
    end_pc = reader.RunLoaded(code.size(), 1 << 30);
    stale_reads = reader.state.gpr[9];
    done.store(true, std::memory_order_relaxed);
  });
  auto word = [&](u32 address) {
    return std::atomic_ref<u32>(*reinterpret_cast<u32*>(writer.mmu.HostAddress(address)));
  };
  // i stays below 2^31, as cmpw compares signed
  for (u32 i = 1; !done.load(std::memory_order_relaxed); i += i < 0x7fffffff)
  {
    word(DATA_WORD).store(std::byteswap(i), std::memory_order_relaxed);
    word(FLAG).store(std::byteswap(i), std::memory_order_release);
  }
  reader_thread.join();
  CHECK_EQ(end_pc, CODE + u32(code.size()) * 4);
  CHECK_EQ(stale_reads, 0u);
}

// Records the exceptions of a guest whose memory has a hole, and stops at an ISI
class FaultHost final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override {}

  void Exception(PowerPC::PowerPCState& ppc_state) override
  {
    exceptions.push_back(ppc_state.Exceptions);
    pcs.push_back(ppc_state.pc);
    dars.push_back(ppc_state.spr[SPR_DAR]);
    const bool isi = (ppc_state.Exceptions & EXCEPTION_ISI) != 0;
    ppc_state.Exceptions = 0;
    ppc_state.npc = ppc_state.pc + 4;
    if (isi)
      context->Stop();
  }

  u64 TimeBase() override { return 0; }

  PowerPC::CPUContext* context = nullptr;
  std::vector<u32> exceptions;
  std::vector<u32> pcs;
  std::vector<u32> dars;
};

// Whether the last fault was handled on the thread's alternate signal stack
std::atomic<bool> g_fault_on_altstack = false;

void HostFaultHandler(int sig, siginfo_t* info, void* context)
{
  stack_t altstack;
  sigaltstack(nullptr, &altstack);
  const char* const here = reinterpret_cast<const char*>(&altstack);
  g_fault_on_altstack = !(altstack.ss_flags & SS_DISABLE) &&
                        here >= static_cast<const char*>(altstack.ss_sp) &&
                        here < static_cast<const char*>(altstack.ss_sp) + altstack.ss_size;
  if (!PowerPC::HandleHostFault(info->si_addr, context))
    std::signal(sig, SIG_DFL);  // not the guest's: the fault happens again and ends the test
}

void TestHostFault()
{
  // A multiple of every host page up to 16 KiB: qemu-user reports 4 KiB pages but cannot protect
  // less than one host page. Three blocks of guest memory, the middle one inaccessible.
  constexpr u32 BLOCK = 0x4000;  // li takes at most 0x7fff
  CHECK_EQ(sysconf(_SC_PAGESIZE) <= BLOCK, true);
  if (sysconf(_SC_PAGESIZE) > BLOCK)
    return;
  u8* memory = static_cast<u8*>(
      mmap(nullptr, 3 * BLOCK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  CHECK_EQ(memory != MAP_FAILED, true);
  CHECK_EQ(mprotect(memory + BLOCK, BLOCK, PROT_NONE), 0);

  struct sigaction action = {}, old_segv, old_bus;
  action.sa_sigaction = HostFaultHandler;
  action.sa_flags = SA_SIGINFO | SA_NODEFER | SA_ONSTACK;
  sigemptyset(&action.sa_mask);
  sigaction(SIGSEGV, &action, &old_segv);
  sigaction(SIGBUS, &action, &old_bus);

  PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory), g_core);
  PowerPC::PowerPCState& state = context.GetPPCState();
  PowerPC::MMU& mmu = context.GetMMU();
  FaultHost host;
  host.context = &context;
  const std::vector<u32> code = {li(4, BLOCK), lwz(3, 0, 4), stw(3, 4, 4), lwzu(6, 8, 4), li(5, 7),
                                 b(BLOCK - 5 * 4)};
  for (size_t i = 0; i < code.size(); i++)
    mmu.Write<u32>(code[i], u32(i) * 4);
  state.gpr[3] = 0x55;
  state.pc = 0;
  context.Run(host);

  sigaction(SIGSEGV, &old_segv, nullptr);
  sigaction(SIGBUS, &old_bus, nullptr);

  // The handler ran on the alternate stack that the run gave this thread
  CHECK_EQ(g_fault_on_altstack.load(), true);
  // lwz, stw and lwzu raise a DSI with the guest address in DAR, the branch an ISI at its target
  CHECK_EQ(host.exceptions.size(), size_t(4));
  if (host.exceptions.size() == 4)
  {
    CHECK_EQ(host.exceptions[0], u32(EXCEPTION_DSI));
    CHECK_EQ(host.pcs[0], 4u);
    CHECK_EQ(host.dars[0], BLOCK);
    CHECK_EQ(host.exceptions[1], u32(EXCEPTION_DSI));
    CHECK_EQ(host.dars[1], BLOCK + 4);
    CHECK_EQ(host.exceptions[2], u32(EXCEPTION_DSI));
    CHECK_EQ(host.dars[2], BLOCK + 8);
    CHECK_EQ(host.exceptions[3], u32(EXCEPTION_ISI));
    CHECK_EQ(host.pcs[3], BLOCK);
  }
  // The faulting instructions changed no register; the one after them ran
  CHECK_EQ(state.gpr[3], 0x55u);
  CHECK_EQ(state.gpr[4], BLOCK);
  CHECK_EQ(state.gpr[5], 7u);
  munmap(memory, 3 * BLOCK);
}

// The JIT's slow path of an access: a fault is a DSI in the state, with the guest address in DAR
void TestSlowPathAccess()
{
  constexpr u32 BLOCK = 0x4000;
  CHECK_EQ(sysconf(_SC_PAGESIZE) <= BLOCK, true);
  if (sysconf(_SC_PAGESIZE) > BLOCK)
    return;
  u8* memory = static_cast<u8*>(
      mmap(nullptr, 3 * BLOCK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  CHECK_EQ(memory != MAP_FAILED, true);
  CHECK_EQ(mprotect(memory + BLOCK, BLOCK, PROT_NONE), 0);

  struct sigaction action = {}, old_segv, old_bus;
  action.sa_sigaction = HostFaultHandler;
  action.sa_flags = SA_SIGINFO | SA_NODEFER;
  sigemptyset(&action.sa_mask);
  sigaction(SIGSEGV, &action, &old_segv);
  sigaction(SIGBUS, &action, &old_bus);

  PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory), g_core);
  PowerPC::PowerPCState& state = context.GetPPCState();
  PowerPC::MMU& mmu = context.GetMMU();
  mmu.Write<u32>(0x01020304, 0x10);

  CHECK_EQ(PowerPC::ReadFromJit<u32>(mmu, 0x10), 0x01020304u);
  CHECK_EQ(PowerPC::ReadFromJit<u8>(mmu, 0x10), 1u);
  CHECK_EQ(state.Exceptions, 0u);
  PowerPC::WriteU16SwapFromJit(mmu, 0x0102, 0x20);
  CHECK_EQ(mmu.Read<u16>(0x20), 0x0201u);

  CHECK_EQ(PowerPC::ReadFromJit<u32>(mmu, BLOCK + 8), 0u);
  CHECK_EQ(state.Exceptions, u32(EXCEPTION_DSI));
  CHECK_EQ(state.spr[SPR_DAR], BLOCK + 8);
  state.Exceptions = 0;
  PowerPC::WriteFromJit<u16>(mmu, 7, BLOCK + 2);
  CHECK_EQ(state.Exceptions, u32(EXCEPTION_DSI));
  CHECK_EQ(state.spr[SPR_DAR], BLOCK + 2);
  state.Exceptions = 0;
  PowerPC::ClearDCacheLineFromJit(mmu, BLOCK + 0x20);
  CHECK_EQ(state.Exceptions, u32(EXCEPTION_DSI));
  // The host's memset may fault anywhere in the line
  CHECK_EQ(state.spr[SPR_DAR] >= BLOCK + 0x20 && state.spr[SPR_DAR] < BLOCK + 0x40, true);

  sigaction(SIGSEGV, &old_segv, nullptr);
  sigaction(SIGBUS, &old_bus, nullptr);
  munmap(memory, 3 * BLOCK);
}

// Snapshots the registers at each exception, skips the instruction that raised it and stops at sc
class SnapshotHost final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override { context->Stop(); }

  void Exception(PowerPC::PowerPCState& ppc_state) override
  {
    exceptions.push_back(ppc_state.Exceptions);
    pcs.push_back(ppc_state.pc);
    dars.push_back(ppc_state.spr[SPR_DAR]);
    gprs.push_back(std::vector<u32>(std::begin(ppc_state.gpr), std::end(ppc_state.gpr)));
    ppc_state.Exceptions = 0;
    ppc_state.npc = ppc_state.pc + 4;
  }

  u64 TimeBase() override { return 0; }

  PowerPC::CPUContext* context = nullptr;
  std::vector<u32> exceptions;
  std::vector<u32> pcs;
  std::vector<u32> dars;
  std::vector<std::vector<u32>> gprs;
};

// A load, a store and a load with update fault in the middle of a block. The DSI is precise: pc is
// the faulting instruction, the registers hold what the instructions before it left, and the
// instruction itself changed nothing. The same block then runs again, after the host has patched
// its accesses to the slow path: the same DSIs, and an access that works.
void TestDsiInBlock()
{
  constexpr u32 BLOCK = 0x4000;
  CHECK_EQ(sysconf(_SC_PAGESIZE) <= BLOCK, true);
  if (sysconf(_SC_PAGESIZE) > BLOCK)
    return;
  u8* memory = static_cast<u8*>(
      mmap(nullptr, 3 * BLOCK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  CHECK_EQ(memory != MAP_FAILED, true);
  CHECK_EQ(mprotect(memory + BLOCK, BLOCK, PROT_NONE), 0);

  struct sigaction action = {}, old_segv, old_bus;
  action.sa_sigaction = HostFaultHandler;
  action.sa_flags = SA_SIGINFO | SA_NODEFER;
  sigemptyset(&action.sa_mask);
  sigaction(SIGSEGV, &action, &old_segv);
  sigaction(SIGBUS, &action, &old_bus);

  PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory), g_core);
  PowerPC::PowerPCState& state = context.GetPPCState();
  PowerPC::MMU& mmu = context.GetMMU();
  SnapshotHost host;
  host.context = &context;
  const std::vector<u32> code = {li(3, 0x11),     li(5, 0x22),      addi(5, 5, 1),
                                 lwz(6, 0, 9),    li(7, 0x33),      stw(5, 8, 9),
                                 lwzu(8, 4, 9),   SC};
  for (size_t i = 0; i < code.size(); i++)
    mmu.Write<u32>(code[i], u32(i) * 4);
  mmu.Write<u32>(0xaabbccdd, 0x100);
  mmu.Write<u32>(0x01020304, 0x104);

  // Three runs: the host faults the first time, then the patched slow path faults, then it works
  for (int run = 0; run < 3; run++)
  {
    const u32 base = run < 2 ? BLOCK : 0x100;
    host = SnapshotHost();
    host.context = &context;
    state.gpr[3] = state.gpr[5] = state.gpr[7] = 0;
    state.gpr[6] = 0x66;
    state.gpr[8] = 0x88;
    state.gpr[9] = base;
    state.pc = 0;
    context.Run(host);

    if (run < 2)
    {
      CHECK_EQ(host.exceptions.size(), size_t(3));
      if (host.exceptions.size() == 3)
      {
        CHECK_EQ(host.exceptions[0], u32(EXCEPTION_DSI));
        CHECK_EQ(host.pcs[0], 12u);
        CHECK_EQ(host.dars[0], BLOCK);
        CHECK_EQ(host.pcs[1], 20u);
        CHECK_EQ(host.dars[1], BLOCK + 8);
        CHECK_EQ(host.pcs[2], 24u);
        CHECK_EQ(host.dars[2], BLOCK + 4);
        // At the first DSI: li r3, li r5 and addi r5 ran, lwz did not
        CHECK_EQ(host.gprs[0][3], 0x11u);
        CHECK_EQ(host.gprs[0][5], 0x23u);
        CHECK_EQ(host.gprs[0][6], 0x66u);
        CHECK_EQ(host.gprs[0][7], 0u);
        CHECK_EQ(host.gprs[0][9], BLOCK);
        // At the last one: li r7 ran, and neither the store nor the update did
        CHECK_EQ(host.gprs[2][7], 0x33u);
        CHECK_EQ(host.gprs[2][8], 0x88u);
        CHECK_EQ(host.gprs[2][9], BLOCK);
      }
      CHECK_EQ(state.gpr[6], 0x66u);
      CHECK_EQ(state.gpr[8], 0x88u);
      CHECK_EQ(state.gpr[9], BLOCK);
    }
    else
    {
      CHECK_EQ(host.exceptions.size(), size_t(0));
      CHECK_EQ(state.gpr[6], 0xaabbccddu);
      CHECK_EQ(state.gpr[8], 0x01020304u);
      CHECK_EQ(state.gpr[9], 0x104u);
      CHECK_EQ(mmu.Read<u32>(0x108), 0x23u);
    }
  }

  sigaction(SIGSEGV, &old_segv, nullptr);
  sigaction(SIGBUS, &old_bus, nullptr);
  munmap(memory, 3 * BLOCK);
}

// A data store to the instruction's own read-only address raises a DSI, not an ISI
void TestStoreToPcIsDsi()
{
  constexpr u32 BLOCK = 0x4000;
  CHECK_EQ(sysconf(_SC_PAGESIZE) <= BLOCK, true);
  if (sysconf(_SC_PAGESIZE) > BLOCK)
    return;
  u8* memory = static_cast<u8*>(
      mmap(nullptr, BLOCK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  CHECK_EQ(memory != MAP_FAILED, true);

  struct sigaction action = {}, old_segv, old_bus;
  action.sa_sigaction = HostFaultHandler;
  action.sa_flags = SA_SIGINFO | SA_NODEFER;
  sigemptyset(&action.sa_mask);
  sigaction(SIGSEGV, &action, &old_segv);
  sigaction(SIGBUS, &action, &old_bus);

  PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory), g_core);
  PowerPC::PowerPCState& state = context.GetPPCState();
  PowerPC::MMU& mmu = context.GetMMU();
  mmu.Write<u32>(stw(5, 0, 9), 0);
  mmu.Write<u32>(SC, 4);
  CHECK_EQ(mprotect(memory, BLOCK, PROT_READ), 0);

  SnapshotHost host;
  host.context = &context;
  state.gpr[5] = 0x12345678;
  state.gpr[9] = 0;
  state.pc = 0;
  context.Run(host);

  CHECK_EQ(host.exceptions.size(), size_t(1));
  if (host.exceptions.size() == 1)
  {
    CHECK_EQ(host.exceptions[0], u32(EXCEPTION_DSI));
    CHECK_EQ(host.pcs[0], 0u);
    CHECK_EQ(host.dars[0], 0u);
  }

  sigaction(SIGSEGV, &old_segv, nullptr);
  sigaction(SIGBUS, &old_bus, nullptr);
  munmap(memory, BLOCK);
}

// The effective address wraps at 4 GiB: a base near the top plus a displacement reaches the bottom,
// and a negative displacement from rA = 0 is the top (a 64-bit sum would leave the guest's memory)
void TestEffectiveAddressWrap()
{
  constexpr u32 BLOCK = 0x4000;
  CHECK_EQ(sysconf(_SC_PAGESIZE) <= BLOCK, true);
  if (sysconf(_SC_PAGESIZE) > BLOCK)
    return;
  u8* memory = static_cast<u8*>(
      mmap(nullptr, 3 * BLOCK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  CHECK_EQ(memory != MAP_FAILED, true);

  struct sigaction action = {}, old_segv, old_bus;
  action.sa_sigaction = HostFaultHandler;
  action.sa_flags = SA_SIGINFO | SA_NODEFER;
  sigemptyset(&action.sa_mask);
  sigaction(SIGSEGV, &action, &old_segv);
  sigaction(SIGBUS, &action, &old_bus);

  PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory), g_core);
  PowerPC::PowerPCState& state = context.GetPPCState();
  PowerPC::MMU& mmu = context.GetMMU();
  SnapshotHost host;
  host.context = &context;
  const std::vector<u32> code = {lwz(6, 8, 9), stw(5, 12, 9), lwz(7, -4, 0), SC};
  for (size_t i = 0; i < code.size(); i++)
    mmu.Write<u32>(code[i], 0x100 + u32(i) * 4);
  mmu.Write<u32>(0x01020304, 4);
  state.gpr[9] = 0xfffffffc;
  state.gpr[5] = 0x55;
  state.gpr[7] = 0x77;
  state.pc = 0x100;
  context.Run(host);

  sigaction(SIGSEGV, &old_segv, nullptr);
  sigaction(SIGBUS, &old_bus, nullptr);

  CHECK_EQ(state.gpr[6], 0x01020304u);
  CHECK_EQ(mmu.Read<u32>(8), 0x55u);
  CHECK_EQ(host.exceptions.size(), size_t(1));
  if (host.exceptions.size() == 1)
  {
    CHECK_EQ(host.exceptions[0], u32(EXCEPTION_DSI));
    CHECK_EQ(host.pcs[0], 0x108u);
    CHECK_EQ(host.dars[0], 0xfffffffcu);
  }
  CHECK_EQ(state.gpr[7], 0x77u);
  munmap(memory, 3 * BLOCK);
}

// dcbz in the middle of a block, at an address in a page that the host will not let it store to: a
// protected page, a read-only page and an unmapped one. Each is a precise DSI with DAR in the line
// and no register changed. Each kind runs three times on a context of its own: the JIT's fault is
// patched to the slow path, the patched slow path faults again, and then a good line is cleared.
void TestDcbzFault()
{
  constexpr u32 BLOCK = 0x4000;
  CHECK_EQ(sysconf(_SC_PAGESIZE) <= BLOCK, true);
  if (sysconf(_SC_PAGESIZE) > BLOCK)
    return;

  struct sigaction action = {}, old_segv, old_bus;
  action.sa_sigaction = HostFaultHandler;
  action.sa_flags = SA_SIGINFO | SA_NODEFER;
  sigemptyset(&action.sa_mask);
  sigaction(SIGSEGV, &action, &old_segv);
  sigaction(SIGBUS, &action, &old_bus);

  // Blocks: 0 good, 1 PROT_NONE, 2 read-only, 3 unmapped
  for (int kind = 1; kind <= 3; kind++)
  {
    u8* memory = static_cast<u8*>(
        mmap(nullptr, 4 * BLOCK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    CHECK_EQ(memory != MAP_FAILED, true);
    CHECK_EQ(kind == 1 ? mprotect(memory + BLOCK, BLOCK, PROT_NONE) :
             kind == 2 ? mprotect(memory + 2 * BLOCK, BLOCK, PROT_READ) :
                         munmap(memory + 3 * BLOCK, BLOCK),
             0);

    PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory), g_core);
    PowerPC::PowerPCState& state = context.GetPPCState();
    PowerPC::MMU& mmu = context.GetMMU();
    SnapshotHost host;
    host.context = &context;
    const std::vector<u32> code = {li(3, 0x11), addi(3, 3, 1), dcbz(10, 9), li(4, 0x22), SC};
    for (size_t i = 0; i < code.size(); i++)
      mmu.Write<u32>(code[i], u32(i) * 4);
    for (u32 i = 0; i < 96; i += 4)
      mmu.Write<u32>(0xffffffff, 0x100 + i);

    for (int run = 0; run < 3; run++)
    {
      const u32 line = kind * BLOCK;
      const u32 ea = run < 2 ? line + 8 : 0x128;
      host = SnapshotHost();
      host.context = &context;
      state.gpr[3] = state.gpr[4] = 0;
      state.gpr[9] = ea;
      state.gpr[10] = 0;
      state.gpr[11] = 0x77;
      state.pc = 0;
      context.Run(host);

      if (run < 2)
      {
        CHECK_EQ(host.exceptions.size(), size_t(1));
        if (host.exceptions.size() == 1)
        {
          CHECK_EQ(host.exceptions[0], u32(EXCEPTION_DSI));
          CHECK_EQ(host.pcs[0], 8u);
          // The host's access may fault anywhere in the line
          CHECK_EQ(host.dars[0] >= line && host.dars[0] < line + 32, true);
          CHECK_EQ(host.gprs[0][3], 0x12u);
          CHECK_EQ(host.gprs[0][4], 0u);
          CHECK_EQ(host.gprs[0][9], ea);
          CHECK_EQ(host.gprs[0][11], 0x77u);
        }
      }
      else
      {
        CHECK_EQ(host.exceptions.size(), size_t(0));
        CHECK_EQ(mmu.Read<u32>(0x11c), 0xffffffffu);
        CHECK_EQ(mmu.Read<u32>(0x120), 0u);
        CHECK_EQ(mmu.Read<u32>(0x13c), 0u);
        CHECK_EQ(mmu.Read<u32>(0x140), 0xffffffffu);
      }
      CHECK_EQ(state.gpr[4], 0x22u);
    }
    munmap(memory, 4 * BLOCK);
  }

  sigaction(SIGSEGV, &old_segv, nullptr);
  sigaction(SIGBUS, &old_bus, nullptr);
}

// dcbz never stores outside the guest's 4 GiB: the effective address is the 32-bit sum, aligned down
// to the line. At the top, the last line is cleared and the host page after it is not touched; a sum
// above 4 GiB wraps to the bottom.
void TestDcbzBounds()
{
  constexpr u32 BLOCK = 0x4000;
  CHECK_EQ(sysconf(_SC_PAGESIZE) <= BLOCK, true);
  if (sysconf(_SC_PAGESIZE) > BLOCK)
    return;

  struct sigaction action = {}, old_segv, old_bus;
  action.sa_sigaction = HostFaultHandler;
  action.sa_flags = SA_SIGINFO | SA_NODEFER;
  sigemptyset(&action.sa_mask);
  sigaction(SIGSEGV, &action, &old_segv);
  sigaction(SIGBUS, &action, &old_bus);

  // The last block of the guest's memory, with a protected host page right after it
  constexpr u32 TOP = 0u - BLOCK;
  u8* memory = static_cast<u8*>(
      mmap(nullptr, 2 * BLOCK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  CHECK_EQ(memory != MAP_FAILED, true);
  CHECK_EQ(mprotect(memory + BLOCK, BLOCK, PROT_NONE), 0);
  {
    PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory) - TOP, g_core);
    PowerPC::MMU& mmu = context.GetMMU();
    SnapshotHost host;
    host.context = &context;
    const std::vector<u32> code = {dcbz(0, 9), SC};
    for (size_t i = 0; i < code.size(); i++)
      mmu.Write<u32>(code[i], TOP + u32(i) * 4);
    for (u32 address = 0xffffff80; address != 0; address += 4)
      mmu.Write<u32>(0xffffffff, address);
    context.GetPPCState().gpr[9] = 0xffffffe5;
    context.GetPPCState().pc = TOP;
    context.Run(host);
    CHECK_EQ(host.exceptions.size(), size_t(0));
    for (u32 address = 0xffffff80; address != 0; address += 4)
      CHECK_EQ(mmu.Read<u32>(address), address >= 0xffffffe0 ? 0u : 0xffffffffu);
  }
  munmap(memory, 2 * BLOCK);

  // The sum wraps: rA + rB = 0x1_0000_0120 is the line at 0x120
  memory = static_cast<u8*>(
      mmap(nullptr, 3 * BLOCK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  CHECK_EQ(memory != MAP_FAILED, true);
  {
    PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory), g_core);
    PowerPC::MMU& mmu = context.GetMMU();
    SnapshotHost host;
    host.context = &context;
    const std::vector<u32> code = {dcbz(10, 11), SC};
    for (size_t i = 0; i < code.size(); i++)
      mmu.Write<u32>(code[i], u32(i) * 4);
    for (u32 i = 0; i < 0x80; i += 4)
      mmu.Write<u32>(0xffffffff, 0x100 + i);
    context.GetPPCState().gpr[10] = 0xfffffff0;
    context.GetPPCState().gpr[11] = 0x130;
    context.GetPPCState().pc = 0;
    context.Run(host);
    CHECK_EQ(host.exceptions.size(), size_t(0));
    for (u32 address = 0x100; address < 0x180; address += 4)
      CHECK_EQ(mmu.Read<u32>(address), (address >= 0x120 && address < 0x140) ? 0u : 0xffffffffu);
  }
  munmap(memory, 3 * BLOCK);

  sigaction(SIGSEGV, &old_segv, nullptr);
  sigaction(SIGBUS, &old_bus, nullptr);
}

// An update form with rA = 0 or rA = rD is invalid, and the interpreter defines it: rD gets the
// word, then rA gets the address (so rA = rD ends with the address). A JIT leaves it to the
// interpreter, with or without an offset, and does not abort.
void TestInvalidUpdateForms()
{
  struct Case
  {
    u32 inst;
    u32 reg;  // rA's value (r0 or r3)
    u32 want_r3;
    u32 want_r0;
  };
  const Case cases[] = {
      {lwzu(3, 4, 3), 0x200, 0x204, 0},
      {lwzu(3, 4, 0), 0x200, 0xaabbccdd, 0x204},
      {lwzu(3, 0, 0), 0x200, 0xaabbccdd, 0x200},
      {lwzu(3, 0, 3), 0x200, 0x200, 0},
  };
  for (const Case& c : cases)
  {
    Machine m;
    const bool ra_is_r0 = ((c.inst >> 16) & 31) == 0;
    m.state.gpr[ra_is_r0 ? 0 : 3] = c.reg;
    m.mmu.Write<u32>(0xaabbccdd, c.reg + (c.inst & 0xffff));
    m.mmu.Write<u32>(0x11111111, 0);
    m.Run({c.inst});
    CHECK_EQ(m.state.gpr[3], c.want_r3);
    CHECK_EQ(m.state.gpr[0], ra_is_r0 ? c.want_r0 : 0u);
  }
}

#if defined(_M_X86_64) || defined(_M_ARM_64)
#ifdef _M_ARM_64
// Reaches the protected fault table, to get the pc of a fastmem access the JIT emitted
struct JitArm64Peek : JitArm64
{
  static u8* FirstFastmemSite(JitArm64& jit)
  {
    const auto& table = jit.*(&JitArm64Peek::m_fault_to_handler);
    return table.empty() ? nullptr : table.begin()->second.front().fast_access_start;
  }
};
#endif

// The JIT claims a host fault only inside the guest's 4 GiB and the page after it. One outside it
// is the host's, even at a pc in the JIT's code: BackPatch would abort for it (x86), or patch the
// access at the pc (arm64, which the test gives the pc of a real fastmem access).
class ForeignFaultHost final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override { context->Stop(); }
  void Exception(PowerPC::PowerPCState& ppc_state) override {}

  // Called from inside a block, where the run's JIT is known
  u64 TimeBase() override
  {
    JitBase* const jit = Interpreter::RunningJit();
    SContext ctx = {};
#ifdef _M_X86_64
    ctx.CTX_PC = reinterpret_cast<u64>(static_cast<Jit64*>(jit)->GetCodePtr() - 16);
#else
    const u8* const site = JitArm64Peek::FirstFastmemSite(*static_cast<JitArm64*>(jit));
    have_site = site != nullptr;
    ctx.CTX_PC = reinterpret_cast<u64>(site);
#endif
    const uintptr_t base = mmu->GetBase();
    below = jit->HandleFault(base - 1, &ctx);
    above = jit->HandleFault(base + (uintptr_t(1) << 32) + PowerPC::MMU::MAX_ACCESS, &ctx);
#ifdef _M_ARM_64
    // The page right after the guest's 4 GiB is claimed: this backpatches the access at the pc
    first_page_after = jit->HandleFault(base + (uintptr_t(1) << 32), &ctx);
#endif
    return 0;
  }

  PowerPC::CPUContext* context = nullptr;
  PowerPC::MMU* mmu = nullptr;
  bool below = true;
  bool above = true;
  bool have_site = true;
  bool first_page_after = true;
};

void TestFaultOutsideGuest()
{
  if (g_core != PowerPC::CoreType::JIT)
    return;
  // Created before the context, which reads the setting; the block has to be translated
  const TranslateAtOnce translate_at_once;
  Machine m;
  ForeignFaultHost host;
  host.context = &m.context;
  host.mmu = &m.mmu;
  // A fastmem access before the host call gives arm64 a pc the JIT would backpatch
  m.state.gpr[9] = CODE;
  m.mmu.Write<u32>(lwz(4, 0, 9), CODE);
  m.mmu.Write<u32>(mftb(3, 268), CODE + 4);
  m.mmu.Write<u32>(SC, CODE + 8);
  m.state.pc = CODE;
  m.context.Run(host);
  CHECK_EQ(host.have_site, true);
  CHECK_EQ(host.below, false);
  CHECK_EQ(host.above, false);
#ifdef _M_ARM_64
  CHECK_EQ(host.first_page_after, true);
#endif
}
#else
void TestFaultOutsideGuest()
{
}
#endif

// Guest memory with a hole, the way Darling's backend runs a nested guest: the first system call
// runs a second guest on the same interpreter, on the same state that is saved and restored around
// it, and stops only that run; the next one stops the outer run.
class NestedHost final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override
  {
    syscalls++;
    if (syscalls == 1)
    {
      PowerPC::PowerPCState saved(ppc_state);
      ppc_state.pc = nested_pc;
      if (nested_r6_in)
        ppc_state.gpr[6] = *nested_r6_in;
      blocks_before = context->GetTranslationCounts().blocks;
      depth++;
      context->Run();
      depth--;
      blocks_after = context->GetTranslationCounts().blocks;
      nested_r10 = ppc_state.gpr[10];
      nested_r6 = ppc_state.gpr[6];
      PowerPC::CopyState(ppc_state, saved);
    }
    else
    {
      // Any depth: the outer run sits in its loop and finds its blocks again by pc
      if (clear_cache)
        context->ClearCache();
      context->Stop();
    }
  }

  void Exception(PowerPC::PowerPCState& ppc_state) override
  {
    exceptions.push_back(ppc_state.Exceptions);
    dars.push_back(ppc_state.spr[SPR_DAR]);
    depths.push_back(depth);
    ppc_state.Exceptions = 0;
    ppc_state.npc = ppc_state.pc + 4;
  }

  u64 TimeBase() override { return 0; }

  static constexpr u32 NESTED_CODE = 0x100;
  static constexpr u32 BLOCK = 0x4000;  // li takes at most 0x7fff
  PowerPC::CPUContext* context = nullptr;
  bool clear_cache = false;  // in the nested run's last system call
  u32 nested_pc = NESTED_CODE;
  std::optional<u32> nested_r6_in;  // the nested run's own r6
  int syscalls = 0;
  int depth = 0;
  u32 nested_r10 = 0;
  u32 nested_r6 = 0;
  u64 blocks_before = 0;  // what the context had translated when the nested run started and ended
  u64 blocks_after = 0;
  std::vector<u32> exceptions;
  std::vector<u32> dars;
  std::vector<int> depths;
};

// Runs `outer` from 0 and `nested` from NESTED_CODE, in memory whose second BLOCK is inaccessible.
// Returns the registers when the outer run ended.
PowerPC::PowerPCState RunNested(NestedHost& host, const std::vector<u32>& outer,
                                const std::vector<u32>& nested, u32 initial_r6 = 0)
{
  constexpr u32 BLOCK = NestedHost::BLOCK;
  CHECK_EQ(sysconf(_SC_PAGESIZE) <= BLOCK, true);
  if (sysconf(_SC_PAGESIZE) > BLOCK)
    return PowerPC::PowerPCState();
  u8* memory = static_cast<u8*>(
      mmap(nullptr, 3 * BLOCK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  CHECK_EQ(memory != MAP_FAILED, true);
  CHECK_EQ(mprotect(memory + BLOCK, BLOCK, PROT_NONE), 0);

  struct sigaction action = {}, old_segv, old_bus;
  action.sa_sigaction = HostFaultHandler;
  action.sa_flags = SA_SIGINFO | SA_NODEFER;
  sigemptyset(&action.sa_mask);
  sigaction(SIGSEGV, &action, &old_segv);
  sigaction(SIGBUS, &action, &old_bus);

  PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory), g_core);
  PowerPC::PowerPCState& state = context.GetPPCState();
  PowerPC::MMU& mmu = context.GetMMU();
  host.context = &context;
  state.gpr[6] = initial_r6;
  for (size_t i = 0; i < outer.size(); i++)
    mmu.Write<u32>(outer[i], u32(i) * 4);
  for (size_t i = 0; i < nested.size(); i++)
    mmu.Write<u32>(nested[i], NestedHost::NESTED_CODE + u32(i) * 4);
  state.pc = 0;
  context.Run(host);

  sigaction(SIGSEGV, &old_segv, nullptr);
  sigaction(SIGBUS, &old_bus, nullptr);
  PowerPC::PowerPCState result(state);
  munmap(memory, 3 * BLOCK);
  return result;
}

void TestNestedRun()
{
  NestedHost host;
  // The nested run's sc stops only that run. The outer run then executes another block (the one
  // after its sc), and a second sc stops it with its own registers.
  const PowerPC::PowerPCState state =
      RunNested(host, {li(3, 5), SC, li(4, 7), addi(3, 3, 1), SC}, {li(10, 99), li(3, 1000), SC});
  CHECK_EQ(host.syscalls, 3);
  CHECK_EQ(host.nested_r10, 99u);
  CHECK_EQ(state.gpr[10], 0u);
  CHECK_EQ(state.gpr[3], 6u);
  CHECK_EQ(state.gpr[4], 7u);
  CHECK_EQ(state.pc, 5u * 4);
}

// The nested run clears the cache, as a run that fills the code space does, in its own system
// call: the outer run, in the middle of its own, goes on from the host call and compiles again.
void TestClearCacheInNestedRun()
{
  NestedHost host;
  host.clear_cache = true;
  const PowerPC::PowerPCState state =
      RunNested(host, {li(3, 5), SC, li(4, 7), addi(3, 3, 1), SC}, {li(10, 99), li(3, 1000), SC});
  CHECK_EQ(host.syscalls, 3);
  CHECK_EQ(host.nested_r10, 99u);
  CHECK_EQ(state.gpr[3], 6u);
  CHECK_EQ(state.gpr[4], 7u);
  CHECK_EQ(state.pc, 5u * 4);
}

// The nested run starts at the outer run's own first block, which the outer run translated: it finds
// that block, runs it on its own registers, and the outer run goes on with its own.
void TestNestedSharedBlock()
{
  const TranslateAtOnce translate_at_once;
  NestedHost host;
  host.nested_pc = 0;
  host.nested_r6_in = 100;
  const PowerPC::PowerPCState state =
      RunNested(host, {addi(6, 6, 1), SC, addi(6, 6, 1), SC}, {}, 10);
  CHECK_EQ(host.syscalls, 3);
  CHECK_EQ(host.nested_r6, 101u);
  CHECK_EQ(state.gpr[6], 12u);
  CHECK_EQ(state.pc, 4u * 4);
  if (BlockBased())
    CHECK_EQ(host.blocks_before > 0, true);
  CHECK_EQ(host.blocks_after, host.blocks_before);
}

// The host stack pointer at each system call of the outer run, as a host function sees it
class StackHost final : public PowerPC::Host
{
public:
  static constexpr u32 NESTED_CODE = 0x2000;
  static constexpr int CALLS = 4;

  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override
  {
    if (depth > 0)
    {
      context->Stop();
      return;
    }
    const uintptr_t sp = reinterpret_cast<uintptr_t>(__builtin_frame_address(0));
    if (++calls == 1)
    {
      first_sp = sp;
      PowerPC::PowerPCState saved(ppc_state);
      ppc_state.pc = NESTED_CODE;
      depth = 1;
      context->Run();
      depth = 0;
      // The host puts back the registers of the outer run, but the stored stack pointer is not
      // the host's to put back: the run has to leave it as it found it.
      u8* const stored_stack_pointer = ppc_state.stored_stack_pointer;
      PowerPC::CopyState(ppc_state, saved);
      ppc_state.stored_stack_pointer = stored_stack_pointer;
      return;
    }
    // Each later call is made after a block that was translated since the run began: the
    // dispatcher has put the stack pointer back to the one the run stored
    CHECK_EQ(sp, first_sp);
    if (calls == CALLS)
      context->Stop();
  }

  void Exception(PowerPC::PowerPCState& ppc_state) override {}
  u64 TimeBase() override { return 0; }

  PowerPC::CPUContext* context = nullptr;
  int depth = 0;
  int calls = 0;
  uintptr_t first_sp = 0;
};

// The JIT's run enters its asm routine, which stores the host stack pointer that every exit and
// every translation goes back to. A nested run stores its own, so the outer run, which executes
// more blocks and translates them after the nested run, would go back to a dead frame unless the
// nested run puts the stored pointer back.
void TestNestedRunStack()
{
  Machine m;
  for (u32 i = 0; i < u32(StackHost::CALLS); i++)
  {
    m.mmu.Write<u32>(addi(7, 7, 1), CODE + i * 8);
    m.mmu.Write<u32>(SC, CODE + i * 8 + 4);
  }
  m.mmu.Write<u32>(addi(6, 6, 1), StackHost::NESTED_CODE);
  m.mmu.Write<u32>(SC, StackHost::NESTED_CODE + 4);
  StackHost host;
  host.context = &m.context;
  m.state.pc = CODE;
  CHECK_EQ(m.context.Run(host, 100000) == PowerPC::RunEnd::Stop, true);
  CHECK_EQ(host.calls, StackHost::CALLS);
  CHECK_EQ(m.state.gpr[7], u32(StackHost::CALLS));
  CHECK_EQ(m.state.gpr[6], 0u);
}

void TestFaultAfterNestedRun()
{
  NestedHost host;
  constexpr u32 BLOCK = NestedHost::BLOCK;
  // A fault in the nested run is taken by its guard; after it returns, one in the outer run is
  // taken by the outer guard, with its own DAR.
  const PowerPC::PowerPCState state =
      RunNested(host, {li(3, 5), SC, li(4, BLOCK), lwz(6, 8, 4), li(7, 9), SC},
                {li(4, BLOCK), lwz(6, 0, 4), li(10, 99), SC}, 0x55);
  CHECK_EQ(host.syscalls, 3);
  CHECK_EQ(host.exceptions.size(), size_t(2));
  if (host.exceptions.size() == 2)
  {
    CHECK_EQ(host.exceptions[0], u32(EXCEPTION_DSI));
    CHECK_EQ(host.dars[0], BLOCK);
    CHECK_EQ(host.depths[0], 1);
    CHECK_EQ(host.exceptions[1], u32(EXCEPTION_DSI));
    CHECK_EQ(host.dars[1], BLOCK + 8);
    CHECK_EQ(host.depths[1], 0);
  }
  CHECK_EQ(host.nested_r10, 99u);
  CHECK_EQ(state.gpr[6], 0x55u);
  CHECK_EQ(state.gpr[7], 9u);
  CHECK_EQ(state.pc, 6u * 4);
}

// The outer run's first system call runs a nested guest of many small blocks, which fills a code
// space that is too small for them; its second one stops the outer run.
class FillHost final : public PowerPC::Host
{
public:
  static constexpr u32 NESTED_CODE = 0x2000;
  static constexpr int BLOCKS = 3000;

  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override
  {
    if (depth > 0)
    {
      if (++nested_syscalls == BLOCKS)
        context->Stop();
      return;
    }
    if (++outer_syscalls > 1)
    {
      context->Stop();
      return;
    }
    PowerPC::PowerPCState saved(ppc_state);
    ppc_state.pc = NESTED_CODE;
    clears_before = context->GetTranslationCounts().cache_clears;
    depth = 1;
    context->Run();
    depth = 0;
    clears_after = context->GetTranslationCounts().cache_clears;
    nested_r6 = ppc_state.gpr[6];
    PowerPC::CopyState(ppc_state, saved);
  }

  void Exception(PowerPC::PowerPCState& ppc_state) override { exceptions++; }
  u64 TimeBase() override { return 0; }

  PowerPC::CPUContext* context = nullptr;
  int depth = 0;
  int outer_syscalls = 0;
  int nested_syscalls = 0;
  int exceptions = 0;
  u64 clears_before = 0;
  u64 clears_after = 0;
  u32 nested_r6 = 0;
};

// A block-based core's code space is 128 KiB, which 3000 blocks overflow: the nested run clears the
// cache while the outer run, which translated a block before, has a block of its own in it. The
// outer run goes on, translates that block again and ends with its own registers.
void TestTinyCodeSpace()
{
  const TranslateAtOnce translate_at_once;
  Machine m(MEMORY_SIZE, CODE, 128 * 1024);
  m.Load({addi(7, 7, 1), SC, b(-8)});
  for (u32 i = 0; i < u32(FillHost::BLOCKS); i++)
  {
    m.mmu.Write<u32>(addi(6, 6, 1), FillHost::NESTED_CODE + i * 8);
    m.mmu.Write<u32>(SC, FillHost::NESTED_CODE + i * 8 + 4);
  }
  FillHost host;
  host.context = &m.context;
  m.state.pc = CODE;
  CHECK_EQ(m.context.Run(host, 100000) == PowerPC::RunEnd::Stop, true);
  CHECK_EQ(host.outer_syscalls, 2);
  CHECK_EQ(host.nested_syscalls, FillHost::BLOCKS);
  CHECK_EQ(host.nested_r6, u32(FillHost::BLOCKS));
  CHECK_EQ(host.exceptions, 0);
  CHECK_EQ(m.state.gpr[6], 0u);
  CHECK_EQ(m.state.gpr[7], 2u);
  CHECK_EQ(m.state.pc, CODE + 8);
  const PowerPC::TranslationCounts counts = m.context.GetTranslationCounts();
  CHECK_EQ(host.clears_after > host.clears_before, BlockBased());
  CHECK_EQ(counts.blocks >= u64(FillHost::BLOCKS + 2), BlockBased());
}

// A system call stops the run it is made in
class StopHost final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override { context->Stop(); }
  void Exception(PowerPC::PowerPCState& ppc_state) override {}
  u64 TimeBase() override { return 0; }

  PowerPC::CPUContext* context = nullptr;
};

void TestCPUContext()
{
  std::vector<u8> memory(MEMORY_SIZE);
  PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory.data()), g_core);
  CHECK_EQ(context.GetCoreType() == g_core, true);
  PowerPC::PowerPCState& state = context.GetPPCState();
  CHECK_EQ(state.msr.PR, 1u);
  CHECK_EQ(state.msr.FP, 1u);
  CHECK_EQ(state.mem_ptr == memory.data(), true);
  CHECK_EQ(context.GetMMU().GetBase(), reinterpret_cast<uintptr_t>(memory.data()));

  // The host can be swapped between steps; Run(host) uses its own for that run only. A step is an
  // instruction on the interpreter and a block on a block-based core: li, sc | sc | li, sc.
  TestHost first, second;
  StopHost stop;
  stop.context = &context;
  const std::vector<u32> code = {li(3, 1), SC, SC, li(4, 4), SC};
  for (size_t i = 0; i < code.size(); i++)
    context.GetMMU().Write<u32>(code[i], CODE + u32(i) * 4);
  state.pc = CODE;
  context.SetHost(&first);
  context.SingleStep();
  if (!BlockBased())
    context.SingleStep();
  CHECK_EQ(first.syscalls, 1);
  context.SetHost(&second);
  context.SingleStep();
  CHECK_EQ(second.syscalls, 1);
  context.Run(stop);
  CHECK_EQ(&context.GetHost() == &second, true);
  CHECK_EQ(state.gpr[3], 3u);
  CHECK_EQ(state.gpr[4], 4u);
  CHECK_EQ(first.syscalls, 1);
  CHECK_EQ(second.syscalls, 1);
}

// A host that gives a context the state of another one, as a clone does: the dispatcher's pointers
// that the state holds are the context's own again by the next system call
class StateCopyHost final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override
  {
    syscalls++;
    if (syscalls == 1)
    {
      own_invalidations = ppc_state.pending_invalidations;
      own_map = ppc_state.fast_block_map;
      const u32 pc = ppc_state.pc, npc = ppc_state.npc;
      u8* const stack_pointer = ppc_state.stored_stack_pointer;
      const int downcount = ppc_state.downcount;
      PowerPC::CopyState(ppc_state, *donor);
      ppc_state.pc = pc;
      ppc_state.npc = npc;
      ppc_state.stored_stack_pointer = stack_pointer;
      ppc_state.downcount = downcount;
    }
    else
    {
      invalidations = ppc_state.pending_invalidations;
      map = ppc_state.fast_block_map;
      context->Stop();
    }
  }

  void Exception(PowerPC::PowerPCState& ppc_state) override {}
  u64 TimeBase() override { return 0; }

  PowerPC::CPUContext* context = nullptr;
  const PowerPC::PowerPCState* donor = nullptr;
  int syscalls = 0;
  const std::atomic<bool>* own_invalidations = nullptr;
  const std::atomic<bool>* invalidations = nullptr;
  JitBlock** own_map = nullptr;
  JitBlock** map = nullptr;
};

void TestDispatchPointersAfterStateCopy()
{
  if (g_core != PowerPC::CoreType::JIT)
    return;
  Machine m;
  Machine donor(m);
  donor.Run({li(3, 1)});
  CHECK_EQ(donor.state.fast_block_map != nullptr, true);
  CHECK_EQ(donor.state.pending_invalidations != nullptr, true);

  StateCopyHost host;
  host.context = &m.context;
  host.donor = &donor.state;
  m.Load({SC, li(3, 3), SC});
  m.state.pc = CODE;
  CHECK_EQ(m.context.Run(host) == PowerPC::RunEnd::Stop, true);
  CHECK_EQ(host.syscalls, 2);
  CHECK_EQ(host.own_map != nullptr && host.own_map != donor.state.fast_block_map, true);
  CHECK_EQ(host.map == host.own_map, true);
  CHECK_EQ(host.invalidations == host.own_invalidations, true);
  CHECK_EQ(host.invalidations != donor.state.pending_invalidations, true);
  CHECK_EQ(m.state.gpr[3], 3u);
}

// What the alternate signal stack of a thread was when its thread_locals were destroyed
std::atomic<void*> g_stack_at_exit = nullptr;
struct StackAtExit
{
  ~StackAtExit()
  {
    stack_t current;
    sigaltstack(nullptr, &current);
    g_stack_at_exit = (current.ss_flags & SS_DISABLE) ? nullptr : current.ss_sp;
  }
};

// A thread that runs guest code has an alternate signal stack for the host's fault handler: the run
// makes one if the host did not, leaves the host's own alone, and the thread gives its own back.
void TestSignalStack()
{
  const auto run_on_thread = [](char* own_stack, size_t own_size, stack_t& before, stack_t& after) {
    std::thread([&] {
      if (own_stack != nullptr)
      {
        stack_t own = {};
        own.ss_sp = own_stack;
        own.ss_size = own_size;
        CHECK_EQ(sigaltstack(&own, nullptr), 0);
      }
      sigaltstack(nullptr, &before);
      Machine m;
      m.Run({li(3, 1)});
      sigaltstack(nullptr, &after);
    }).join();
  };
  const auto mappings = [] {
    FILE* const maps = std::fopen("/proc/self/maps", "r");
    int lines = 0;
    for (int c; (c = std::fgetc(maps)) != EOF;)
      lines += c == '\n';
    std::fclose(maps);
    return lines;
  };

  stack_t before, after;
  run_on_thread(nullptr, 0, before, after);
  CHECK_EQ(before.ss_flags & SS_DISABLE, SS_DISABLE);
  CHECK_EQ(after.ss_flags & SS_DISABLE, 0);
  CHECK_EQ(after.ss_size >= MINSIGSTKSZ, true);

  std::vector<char> own(1 << 16);
  run_on_thread(own.data(), own.size(), before, after);
  CHECK_EQ(after.ss_sp == own.data(), true);

  // A stack that the host installs after the run's is not disabled when the thread ends. This
  // thread_local is made first, so it is destroyed after the run's own.
  g_stack_at_exit = nullptr;
  std::thread([&] {
    static thread_local StackAtExit at_exit;
    (void)&at_exit;
    Machine m;
    m.Run({li(3, 1)});
    stack_t host_stack = {};
    host_stack.ss_sp = own.data();
    host_stack.ss_size = own.size();
    CHECK_EQ(sigaltstack(&host_stack, nullptr), 0);
  }).join();
  CHECK_EQ(g_stack_at_exit.load() == own.data(), true);

  // A leaked stack and its guard page would add two mappings for every thread
  const int mappings_before = mappings();
  for (int i = 0; i < 100; i++)
    run_on_thread(nullptr, 0, before, after);
  CHECK_EQ(mappings() < mappings_before + 20, true);
}

void TestInstructionBudget()
{
  // The loop is addi, b: after 101 instructions the addi has run 51 times and the b 50
  Machine m;
  m.Load({addi(3, 3, 1), b(-4)});
  m.state.pc = CODE;
  m.state.downcount = 77;
  CHECK_EQ(m.context.Run(101) == PowerPC::RunEnd::Budget, true);
  // A block-based core counts cycles a block at a time: it stops at a block's end, never short
  CHECK_EQ(m.state.gpr[3], 51u);
  CHECK_EQ(m.state.pc, BlockBased() ? CODE : CODE + 4);
  CHECK_EQ(m.state.downcount, 77);  // put back
  CHECK_EQ(m.host.syscalls, 0);

  // `b .` is the runaway the harness guards against
  Machine spin;
  spin.Load({b(0)});
  spin.state.pc = CODE;
  CHECK_EQ(spin.context.Run(10000) == PowerPC::RunEnd::Budget, true);
  CHECK_EQ(spin.state.pc, CODE);

  // A run that stops before its budget runs out ends with Stop, and one without a budget has none
  StopHost stop;
  Machine stopping;
  stop.context = &stopping.context;
  stopping.Load({li(3, 5), SC, li(3, 6)});
  stopping.state.pc = CODE;
  CHECK_EQ(stopping.context.Run(stop, 100) == PowerPC::RunEnd::Stop, true);
  CHECK_EQ(stopping.state.gpr[3], 5u);
  stopping.state.pc = CODE;
  CHECK_EQ(stopping.context.Run(stop) == PowerPC::RunEnd::Stop, true);

  // The sc counts as an instruction: with a host that does not stop on it, a budget of 2 ends
  // after the sc, before the instruction that follows it
  Machine counting;
  counting.Load({li(3, 1), SC, li(4, 2), li(5, 3)});
  counting.state.pc = CODE;
  CHECK_EQ(counting.context.Run(2) == PowerPC::RunEnd::Budget, true);
  CHECK_EQ(counting.host.syscalls, 1);
  CHECK_EQ(counting.state.pc, CODE + 8);
  CHECK_EQ(counting.state.gpr[4], 0u);
}

// bdnz to itself costs one instruction, and one cycle on a block-based core, so a budget is used up
// exactly: around the slice a block-based core hands out at a time, and over several of them
void TestBudgetCount()
{
  constexpr u32 START = 1000000;
  constexpr int S = JitBase::DOWNCOUNT_SLICE;
  for (const int budget : {1, 2, 999, 1000, 1001, 2000, 2500, 3017, S - 1, S, S + 1, 2 * S + 17})
  {
    Machine m;
    m.Load({bdnz(0)});
    m.state.pc = CODE;
    m.state.spr[SPR_CTR] = START;
    CHECK_EQ(m.context.Run(budget) == PowerPC::RunEnd::Budget, true);
    if (START - m.state.spr[SPR_CTR] != u32(budget))
      std::printf("budget %d ran %u iterations\n", budget, START - m.state.spr[SPR_CTR]);
    CHECK_EQ(START - m.state.spr[SPR_CTR], u32(budget));
  }
}

// A host that gives an exception back to the instruction (npc = pc), as one that fixes the cause
// can; the cap keeps a budget that fails to bound the run from hanging the suite
class RetryHost final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override { context->Stop(); }
  void Exception(PowerPC::PowerPCState& ppc_state) override
  {
    ppc_state.Exceptions = 0;
    ppc_state.npc = ppc_state.pc;
    if (++calls >= 1000)
      context->Stop();
  }
  u64 TimeBase() override { return 0; }

  PowerPC::CPUContext* context = nullptr;
  int calls = 0;
};

// An ISI that the host retries, and an illegal instruction (0 cycles in PPCTables) that it
// retries, each use up the budget of a run, as they do on the interpreter
void TestRetryBudget()
{
  constexpr u32 BLOCK = 0x4000;
  CHECK_EQ(sysconf(_SC_PAGESIZE) <= BLOCK, true);
  if (sysconf(_SC_PAGESIZE) > BLOCK)
    return;
  u8* memory = static_cast<u8*>(
      mmap(nullptr, 3 * BLOCK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  CHECK_EQ(memory != MAP_FAILED, true);
  CHECK_EQ(mprotect(memory + BLOCK, BLOCK, PROT_NONE), 0);
  struct sigaction action = {}, old_segv, old_bus;
  action.sa_sigaction = HostFaultHandler;
  action.sa_flags = SA_SIGINFO | SA_NODEFER;
  sigemptyset(&action.sa_mask);
  sigaction(SIGSEGV, &action, &old_segv);
  sigaction(SIGBUS, &action, &old_bus);
  {
    // The branch lands in the inaccessible block, where the first word cannot be read
    PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory), g_core);
    RetryHost host;
    host.context = &context;
    context.GetMMU().Write<u32>(b(BLOCK), 0);
    context.GetPPCState().pc = 0;
    CHECK_EQ(context.Run(host, 100) == PowerPC::RunEnd::Budget, true);
    CHECK_EQ(host.calls < 1000, true);

    // A DSI from a load that faults in the host: the instruction is retried, and each retry
    // charges a cycle
    RetryHost dsi;
    dsi.context = &context;
    context.GetMMU().Write<u32>(li(4, BLOCK), 0x100);
    context.GetMMU().Write<u32>(lwz(3, 0, 4), 0x104);
    context.GetPPCState().pc = 0x100;
    CHECK_EQ(context.Run(dsi, 100) == PowerPC::RunEnd::Budget, true);
    CHECK_EQ(dsi.calls < 1000, true);
  }
  sigaction(SIGSEGV, &old_segv, nullptr);
  sigaction(SIGBUS, &old_bus, nullptr);
  munmap(memory, 3 * BLOCK);

  Machine m;
  RetryHost illegal;
  illegal.context = &m.context;
  m.mmu.Write<u32>(0x10000000, CODE);  // an illegal instruction
  m.state.pc = CODE;
  CHECK_EQ(m.context.Run(illegal, 100) == PowerPC::RunEnd::Budget, true);
  CHECK_EQ(illegal.calls < 1000, true);
}

// A nested run with a budget of its own, started from the host's system call on the same state
class NestingHost final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override
  {
    const u32 pc = ppc_state.pc, npc = ppc_state.npc;
    before = ppc_state.downcount;
    ppc_state.pc = CODE + 0x100;  // b .
    nested_end = context->Run(*this, 5);
    after = ppc_state.downcount;
    ppc_state.pc = pc;
    ppc_state.npc = npc;
  }
  void Exception(PowerPC::PowerPCState& ppc_state) override { context->Stop(); }
  u64 TimeBase() override { return 0; }

  PowerPC::CPUContext* context = nullptr;
  PowerPC::RunEnd nested_end = PowerPC::RunEnd::Stop;
  int before = 0;
  int after = 0;
};

void TestNestedBudget()
{
  Machine m;
  NestingHost host;
  host.context = &m.context;
  m.Load({li(3, 1), SC, li(4, 2), 0});  // the zero is an illegal instruction
  m.mmu.Write<u32>(b(0), CODE + 0x100);
  m.state.pc = CODE;
  CHECK_EQ(m.context.Run(host, 10) == PowerPC::RunEnd::Stop, true);
  CHECK_EQ(host.nested_end == PowerPC::RunEnd::Budget, true);
  CHECK_EQ(host.after, host.before);
  // The outer run has taken li and sc: an instruction each on the interpreter, 1 + 2 cycles on a
  // block-based core
  CHECK_EQ(host.before, BlockBased() ? 7 : 8);
  CHECK_EQ(m.state.gpr[4], 2u);
}

// What a forked child that ran a function did: the signal that ended it (0 if it exited) and what
// it wrote to stderr
struct ChildResult
{
  int signal = 0;
  int exit_code = 0;
  std::string output;
};

ChildResult RunInChild(void (*function)())
{
  int pipe_fds[2];
  CHECK_EQ(pipe(pipe_fds), 0);
  const pid_t pid = fork();
  if (pid == 0)
  {
    const rlimit no_core = {0, 0};
    setrlimit(RLIMIT_CORE, &no_core);
    dup2(pipe_fds[1], STDERR_FILENO);
    close(pipe_fds[0]);
    close(pipe_fds[1]);
    s_failures = 0;
    function();
    _exit(s_failures != 0 ? 1 : 0);
  }
  close(pipe_fds[1]);
  ChildResult result;
  char buffer[256];
  ssize_t count;
  while ((count = read(pipe_fds[0], buffer, sizeof(buffer))) > 0)
    result.output.append(buffer, size_t(count));
  close(pipe_fds[0]);
  int status = 0;
  CHECK_EQ(waitpid(pid, &status, 0), pid);
  result.signal = WIFSIGNALED(status) ? WTERMSIG(status) : 0;
  result.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 0;
  return result;
}

#ifdef _M_ARM_64
// Counts system calls and stops the run at the last of `limit`; at each one, notes the code
// regions of the JIT that have no free byte left
class CountHost final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override
  {
    for (const auto& [name, free_bytes] : context->GetFreeCodeBytes())
    {
      bool& full = name.substr(0, 4) == "near" ? near_full : far_full;
      if (free_bytes != 0 || full)
        continue;
      // At once: the run may crash in the block that follows
      std::fprintf(stderr, "%s full, code space size %zu\n", name.data(), code_size);
      full = true;
    }
    if (++syscalls == limit)
      context->Stop();
  }
  void Exception(PowerPC::PowerPCState& ppc_state) override {}
  u64 TimeBase() override { return 0; }

  PowerPC::CPUContext* context = nullptr;
  int syscalls = 0;
  int limit = 0;
  size_t code_size = 0;
  bool near_full = false;
  bool far_full = false;
};

// Many identical blocks fill the code regions: when a block ends exactly at the end of a region,
// that region has no free range left, and the next block must go to another one (or clear the
// cache) instead of reading the empty range. The sweep moves the region ends by 4 bytes per step,
// and the sweep ends once a near and a far region were seen full (the block sizes, which vary with
// the address space layout, decide which of them are). The child reports each to stderr as it sees
// it, and the parent requires one: a change to the emitted code that no longer fills a region
// exactly must fail the test, not pass it.
void FillRegionsExactly()
{
  constexpr int BLOCKS = 3000;
  bool near_full = false, far_full = false;
  for (size_t size = 128 * 1024; size < 128 * 1024 + 256 * 16 && !(near_full && far_full);
       size += 16)
  {
    Machine m(MEMORY_SIZE, CODE, size);
    for (u32 i = 0; i < u32(BLOCKS); i++)
    {
      m.mmu.Write<u32>(isync(), CODE + i * 8);
      m.mmu.Write<u32>(SC, CODE + i * 8 + 4);
    }
    CountHost host;
    host.context = &m.context;
    host.limit = BLOCKS;
    host.code_size = size;
    m.state.pc = CODE;
    m.context.Run(host, 100000);
    if (host.syscalls != BLOCKS)
      std::abort();
    near_full |= host.near_full;
    far_full |= host.far_full;
  }
}

// The JIT that translates at once is the one with regions
void TestFullCodeRegion()
{
  if (g_core != PowerPC::CoreType::JIT || g_interpreted_hits != 0)
    return;
  const ChildResult result = RunInChild(FillRegionsExactly);
  CHECK_EQ(result.signal, 0);
  const bool filled = result.output.find(" full, code space size ") != std::string::npos;
  if (!filled)
    std::fputs(result.output.c_str(), stdout);
  CHECK_EQ(filled, true);
}

// JitArm64 emits farcode for every loadstore slow path, so far regions must be sized larger than
// near regions (5:3 split) to avoid flushing while near regions are still mostly empty.
void TestFarCodeRegionBudget()
{
  if (g_core != PowerPC::CoreType::JIT)
    return;
  Machine m;
  size_t near_free = 0, far_free = 0;
  for (const auto& [name, free_bytes] : m.context.GetFreeCodeBytes())
  {
    if (name.starts_with("near"))
      near_free += free_bytes;
    else if (name.starts_with("far"))
      far_free += free_bytes;
  }
  // At 64 MiB default (24 MiB near + 40 MiB far), verify both sides of the 3:5 budget.
  CHECK_EQ(near_free >= 22 * 1024 * 1024, true);
  CHECK_EQ(far_free > near_free, true);
  CHECK_EQ(far_free >= 38 * 1024 * 1024, true);
}
#endif

// What a host does in TimeBase, which a block-based core calls from inside a block (mftb)
enum class TimeBaseAction
{
  Run,
  ClearCache,
  InvalidateCode,
};
TimeBaseAction g_time_base_action;

class TimeBaseHost final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override { context->Stop(); }
  void Exception(PowerPC::PowerPCState& ppc_state) override { context->Stop(); }
  u64 TimeBase() override
  {
    switch (g_time_base_action)
    {
    case TimeBaseAction::Run:
      context->Run(*this, 1);
      break;
    case TimeBaseAction::ClearCache:
      context->ClearCache();
      break;
    case TimeBaseAction::InvalidateCode:
      context->InvalidateCode(CODE, 12);
      break;
    }
    return 5;
  }

  PowerPC::CPUContext* context = nullptr;
};

// Runs mftb, addi, sc twice, with the action on in TimeBase
void RunTimeBaseCode()
{
  Machine m;
  TimeBaseHost host;
  host.context = &m.context;
  m.Load({mftb(3, 268), addi(4, 4, 1)});
  for (int i = 1; i <= 2; i++)
  {
    m.state.pc = CODE;
    m.context.Run(host);
    CHECK_EQ(m.state.gpr[3], 5u);
    CHECK_EQ(m.state.gpr[4], u32(i));
  }
}

// A run, or a ClearCache, from inside a block aborts a block-based core, naming the cause; an
// InvalidateCode does not, and the code is translated again. The interpreter has no blocks.
void TestTimeBaseInBlock()
{
  g_time_base_action = TimeBaseAction::InvalidateCode;
  RunTimeBaseCode();
  if (!BlockBased())
    return;
  const std::pair<TimeBaseAction, const char*> aborts[] = {
      {TimeBaseAction::Run, "a run was entered from inside a block"},
      {TimeBaseAction::ClearCache, "ClearCache was called from inside a block"},
  };
  for (const auto& [action, message] : aborts)
  {
    g_time_base_action = action;
    const ChildResult result = RunInChild(RunTimeBaseCode);
    CHECK_EQ(result.signal, SIGABRT);
    CHECK_EQ(result.output.find(message) != std::string::npos, true);
  }
}

// The accesses that straddle the top of the 4 GiB space wrap to address 0, byte by byte, as the
// address arithmetic does. The caller keeps the host page after base + 2^32 inaccessible, and the
// fastmem access that reaches it falls back to the slow path. Runs in a child with the host fault
// handler: where the wrap is missing the access reads or writes host memory, or ends the process.
constexpr u32 STRADDLE_BLOCK = 0x4000;  // a multiple of every host page up to 16 KiB

// Which of the two blocks next to the wrap the child makes inaccessible while the access runs
enum class StraddleHole
{
  NONE,
  LOW,  // the first block: the bytes that wrap are the ones that fault
  TOP,  // the last block: the access faults at its own first byte
};
StraddleHole g_straddle_hole = StraddleHole::NONE;

struct StraddleCase
{
  const char* name;
  u32 ea;
  u32 size;
  bool store;
  bool fp;
  bool constant_ea;  // the address is built in the block, so the JIT knows it
};

void RunTopOfMemoryStraddle()
{
  // Created before the context, which reads the setting
  const TranslateAtOnce translate_at_once;
  constexpr u64 FOUR_GIB = u64(1) << 32;
  // Three blocks at an address of our own: the guest's first block, its last block and the
  // inaccessible block after base + 2^32. The 4 GiB between them stay unmapped (a 4 GiB
  // reservation would not fit the address-space limit the tests run under). The search starts
  // below where the kernel places mappings, so it works with any virtual address width.
  void* const probe = mmap(nullptr, STRADDLE_BLOCK, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  CHECK_EQ(probe != MAP_FAILED, true);
  if (probe == MAP_FAILED)
    return;
  const uintptr_t start = reinterpret_cast<uintptr_t>(probe) & ~(FOUR_GIB - 1);
  munmap(probe, STRADDLE_BLOCK);
  uintptr_t base = 0;
  for (uintptr_t k = 1; k <= 16 && start > k * 2 * FOUR_GIB; k++)
  {
    const uintptr_t candidate = start - k * 2 * FOUR_GIB;
    const int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE;
    void* const low = mmap(reinterpret_cast<void*>(candidate), STRADDLE_BLOCK,
                           PROT_READ | PROT_WRITE, flags, -1, 0);
    void* const top = mmap(reinterpret_cast<void*>(candidate + FOUR_GIB - STRADDLE_BLOCK),
                           STRADDLE_BLOCK, PROT_READ | PROT_WRITE, flags, -1, 0);
    void* const guard = mmap(reinterpret_cast<void*>(candidate + FOUR_GIB), STRADDLE_BLOCK,
                             PROT_NONE, flags, -1, 0);
    if (low == reinterpret_cast<void*>(candidate) &&
        top == reinterpret_cast<void*>(candidate + FOUR_GIB - STRADDLE_BLOCK) &&
        guard == reinterpret_cast<void*>(candidate + FOUR_GIB))
    {
      base = candidate;
      break;
    }
    if (low != MAP_FAILED)
      munmap(low, STRADDLE_BLOCK);
    if (top != MAP_FAILED)
      munmap(top, STRADDLE_BLOCK);
    if (guard != MAP_FAILED)
      munmap(guard, STRADDLE_BLOCK);
  }
  CHECK_EQ(base != 0, true);
  if (base == 0)
    return;

  struct sigaction action = {};
  action.sa_sigaction = HostFaultHandler;
  action.sa_flags = SA_SIGINFO | SA_NODEFER | SA_ONSTACK;
  sigemptyset(&action.sa_mask);
  sigaction(SIGSEGV, &action, nullptr);
  sigaction(SIGBUS, &action, nullptr);

  const StraddleCase cases[] = {
      {"lwz at -2", 0xfffffffe, 4, false, false, false},
      {"lwz at -3", 0xfffffffd, 4, false, false, false},
      {"lhz at -1", 0xffffffff, 2, false, false, false},
      {"sth at -1", 0xffffffff, 2, true, false, false},
      {"stw at -2", 0xfffffffe, 4, true, false, false},
      {"lfd at -4", 0xfffffffc, 8, false, true, false},
      {"stfd at -4", 0xfffffffc, 8, true, true, false},
      {"lwz at constant -2", 0xfffffffe, 4, false, false, true},
  };
  // The code is in the block that stays accessible
  const u32 CODE_AT = g_straddle_hole == StraddleHole::LOW ? 0xffffe000 : 0x100;
  constexpr u64 STORED = 0x0102030405060708;
  const auto byte_at = [&](u32 address) -> u8& { return *reinterpret_cast<u8*>(base + address); };
  const auto in_hole = [&](u32 address) {
    return (g_straddle_hole == StraddleHole::LOW && address < STRADDLE_BLOCK) ||
           (g_straddle_hole == StraddleHole::TOP && address >= 0u - STRADDLE_BLOCK);
  };
  const auto set_hole = [&](int prot) {
    if (g_straddle_hole == StraddleHole::NONE)
      return;
    const uintptr_t at =
        g_straddle_hole == StraddleHole::LOW ? base : base + FOUR_GIB - STRADDLE_BLOCK;
    CHECK_EQ(mprotect(reinterpret_cast<void*>(at), STRADDLE_BLOCK, prot), 0);
  };

  for (const StraddleCase& c : cases)
  {
    // The last 8 and the first 8 bytes of memory hold a pattern, the same for every case
    u8 before[16];
    for (u32 i = 0; i < 16; i++)
    {
      before[i] = u8((i < 8 ? 0xa0 : 0xb0 - 8) + i);
      byte_at(i < 8 ? 0xfffffff8 + i : i - 8) = before[i];
    }

    PowerPC::CPUContext context(base, g_core);
    PowerPC::PowerPCState& state = context.GetPPCState();
    PowerPC::MMU& mmu = context.GetMMU();
    SnapshotHost host;
    host.context = &context;
    // The address comes from a register the state sets, so a JIT emits a fastmem access
    u32 inst;
    if (c.fp)
      inst = c.store ? stfd(5, 0, 9) : lfd(3, 0, 9);
    else if (c.size == 2)
      inst = c.store ? sth(5, 0, 9) : lhz(3, 0, 9);
    else
      inst = c.store ? stw(5, 0, 9) : lwz(3, 0, 9);
    std::vector<u32> code;
    if (c.constant_ea)
      code = {addis(9, 0, s32(s16(c.ea >> 16))), ori(9, 9, c.ea & 0xffff)};
    code.push_back(inst);
    code.push_back(SC);
    for (size_t i = 0; i < code.size(); i++)
      mmu.Write<u32>(code[i], CODE_AT + u32(i) * 4);
    state.gpr[9] = c.ea;
    state.gpr[5] = u32(STORED >> 32);
    state.ps[5].SetPS0(STORED);
    state.pc = CODE_AT;
    set_hole(PROT_NONE);
    context.Run(host);
    set_hole(PROT_READ | PROT_WRITE);

    // What the access reads or writes: the bytes at ea + k, each wrapped to 32 bits, up to the
    // first one that is in the hole. That one is the DSI's DAR, and the bytes before it are stored.
    u8 expected[16];
    std::memcpy(expected, before, sizeof(expected));
    u64 loaded = 0;
    bool faulted = false;
    u32 dar = 0;
    for (u32 k = 0; k < c.size; k++)
    {
      const u32 address = c.ea + k;
      if (in_hole(address))
      {
        faulted = true;
        dar = address;
        break;
      }
      const u32 index = address >= 0xfffffff8 ? address - 0xfffffff8 : 8 + address;
      if (c.store)
        expected[index] = u8((c.fp ? STORED : u64(u32(STORED >> 32))) >> (8 * (c.size - 1 - k)));
      else
        loaded = (loaded << 8) | before[index];
    }
    if (!c.store)  // a load that faults leaves its register alone
      CHECK_EQ(c.fp ? state.ps[3].PS0AsU64() : u64(state.gpr[3]), faulted ? u64(0) : loaded);
    for (u32 i = 0; i < 16; i++)
    {
      const u32 address = i < 8 ? 0xfffffff8 + i : i - 8;
      CHECK_EQ(byte_at(address), expected[i]);
    }
    CHECK_EQ(host.exceptions.size(), faulted ? size_t(1) : size_t(0));
    if (faulted && host.exceptions.size() == 1)
    {
      CHECK_EQ(host.exceptions[0], u32(EXCEPTION_DSI));
      CHECK_EQ(host.dars[0], dar);
    }
  }
}

// An access that wraps onto an inaccessible block, or starts in one, is a DSI. Its DAR is the
// address of the first byte, in ascending order, that is inaccessible: the access's own address when
// the top is the hole, address 0 when the low block is. The bytes before it are stored.
void TestTopOfMemoryStraddle()
{
  CHECK_EQ(sysconf(_SC_PAGESIZE) <= STRADDLE_BLOCK, true);
  if (sysconf(_SC_PAGESIZE) > STRADDLE_BLOCK)
    return;
  for (const StraddleHole hole : {StraddleHole::NONE, StraddleHole::LOW, StraddleHole::TOP})
  {
    g_straddle_hole = hole;
    const ChildResult result = RunInChild(RunTopOfMemoryStraddle);
    if (result.signal != 0 || result.exit_code != 0)
      std::printf("straddle child (hole %d): signal %d, exit %d\n", int(hole), result.signal,
                  result.exit_code);
    CHECK_EQ(result.signal, 0);
    CHECK_EQ(result.exit_code, 0);
  }
}

// Calls the function at `function` (it returns with blr) and returns its r3. The sc at `end` ends
// the run, as RunLoaded's does.
u32 CallFunction(Machine& m, u32 function)
{
  constexpr u32 end = CODE + 0x200;
  m.mmu.Write<u32>(SC, end);
  m.state.pc = function;
  m.state.spr[SPR_LR] = end;
  m.state.gpr[3] = 0;
  m.host.stop_pc = end;
  CHECK_EQ(m.context.Run(m.host, 1000) == PowerPC::RunEnd::Stop, true);
  return m.state.gpr[3];
}

// Guest code that stores a new first word over a function and icbis its address, with the address
// as rA|0 + rB in two ways, runs the new word, not the translated old one. The host sees each icbi.
void TestIcbi()
{
  constexpr u32 FUNCTION = CODE + 0x100;  // the start of a cache line
  Machine m;
  m.mmu.Write<u32>(BLR, FUNCTION + 4);
  m.mmu.Write<u32>(li(3, 1), FUNCTION);
  CHECK_EQ(CallFunction(m, FUNCTION), 1u);

  for (const bool with_ra : {false, true})
  {
    const u32 value = with_ra ? 3 : 2;
    const u32 word = li(3, value);
    // The address is r6, or r8 + r7 with r8 = CODE
    m.Run({addis(4, 0, s32(word >> 16)), addi(4, 4, s32(word & 0xffff)), li(6, FUNCTION + 28),
           li(8, CODE), li(7, FUNCTION + 28 - CODE), stw(4, -28, 6),
           with_ra ? icbi(8, 7) : icbi(0, 6)});
    CHECK_EQ(m.host.icbis, with_ra ? 2 : 1);
    CHECK_EQ(m.host.icbi_address, FUNCTION + 28);
    CHECK_EQ(CallFunction(m, FUNCTION), value);
  }
}

// A block that rewrites its own first word and icbis it: the first call returns the old result, the
// rest the new one. The block that invalidated itself runs on to its end.
void TestIcbiSelf()
{
  constexpr u32 FUNCTION = CODE + 0x100;
  Machine m;
  m.mmu.Write<u32>(li(3, 1), FUNCTION);
  m.mmu.Write<u32>(stw(4, 0, 6), FUNCTION + 4);
  m.mmu.Write<u32>(icbi(0, 6), FUNCTION + 8);
  m.mmu.Write<u32>(BLR, FUNCTION + 12);
  for (const u32 expect : {1u, 2u, 2u})
  {
    m.state.gpr[4] = li(3, 2);
    m.state.gpr[6] = FUNCTION;
    CHECK_EQ(CallFunction(m, FUNCTION), expect);
  }
}

// The code a host changes and invalidates (the mmap and mprotect hooks do this) is translated again.
void TestHostInvalidateCode()
{
  constexpr u32 FUNCTION = CODE + 0x100;
  Machine m;
  m.mmu.Write<u32>(BLR, FUNCTION + 4);
  m.mmu.Write<u32>(li(3, 1), FUNCTION);
  CHECK_EQ(CallFunction(m, FUNCTION), 1u);
  m.mmu.Write<u32>(li(3, 2), FUNCTION);
  m.context.InvalidateCode(FUNCTION, 4);
  CHECK_EQ(CallFunction(m, FUNCTION), 2u);
}

// Code that changes without an icbi or an invalidation (PEF "executable data" pages, trampolines a
// guest writes) runs as it changed, when its page is writable or nothing was reported for it. The
// second word is the last one of the block.
void TestVerifiedCode()
{
  constexpr u32 FUNCTION = CODE + 0x100;
  for (const int prot : {-1, PROT_READ | PROT_WRITE | PROT_EXEC})
  {
    if (prot >= 0)
      PowerPC::ProtectCode(CODE, 0x1000, prot);
    Machine m;
    m.mmu.Write<u32>(li(3, 1), FUNCTION);
    m.mmu.Write<u32>(BLR, FUNCTION + 4);
    CHECK_EQ(CallFunction(m, FUNCTION), 1u);
    m.mmu.Write<u32>(li(3, 2), FUNCTION);
    CHECK_EQ(CallFunction(m, FUNCTION), 2u);
    m.mmu.Write<u32>(b(0x80), FUNCTION + 4);  // to a blr
    m.mmu.Write<u32>(BLR, FUNCTION + 4 + 0x80);
    CHECK_EQ(CallFunction(m, FUNCTION), 2u);
    m.mmu.Write<u32>(li(3, 3), FUNCTION + 4 + 0x80 - 4);
    m.mmu.Write<u32>(BLR, FUNCTION + 4 + 0x80);
    m.mmu.Write<u32>(b(0x7c), FUNCTION + 4);  // the word before the blr
    CHECK_EQ(CallFunction(m, FUNCTION), 3u);
    PowerPC::ProtectCode(CODE, 0x1000, PROT_NONE);
  }
}

// A change to any word of a verified block is seen, whichever way the check reads it: blocks of
// 1 to 20 words (inline and shared checks, odd and even counts) and one of three runs of words that
// the core follows branches through. Each word that adds is rewritten to add more, each other word
// to a branch to a tail that adds 50, with no invalidation, and back.
void TestVerifyEveryWord()
{
  constexpr u32 FUNCTION = CODE + 0x100;
  constexpr u32 TAIL = CODE + 0x1c0;
  struct Word
  {
    u32 address;
    u32 hex;
    bool adds;
  };
  std::vector<std::vector<Word>> layouts;
  for (u32 length = 1; length <= 20; length++)
  {
    std::vector<Word> words;
    for (u32 i = 0; i + 1 < length; i++)
      words.push_back({FUNCTION + 4 * i, addi(3, 3, 1), true});
    words.push_back({FUNCTION + 4 * (length - 1), BLR, false});
    layouts.push_back(words);
  }
  {
    std::vector<Word> words;
    constexpr u32 lengths[] = {3, 2, 4};
    for (u32 segment = 0; segment < 3; segment++)
    {
      const u32 start = FUNCTION + 0x40 * segment;
      for (u32 i = 0; i + 1 < lengths[segment]; i++)
        words.push_back({start + 4 * i, addi(3, 3, 1), true});
      const u32 last = start + 4 * (lengths[segment] - 1);
      const u32 hex = segment == 2 ? BLR : b(0x40 - 4 * (lengths[segment] - 1));
      words.push_back({last, hex, false});
    }
    layouts.push_back(words);
  }
  for (const std::vector<Word>& words : layouts)
  {
    Machine m;
    m.mmu.Write<u32>(addi(3, 3, 50), TAIL);
    m.mmu.Write<u32>(BLR, TAIL + 4);
    u32 expected = 0;
    for (const Word& word : words)
    {
      m.mmu.Write<u32>(word.hex, word.address);
      expected += word.adds;
    }
    CHECK_EQ(CallFunction(m, FUNCTION), expected);
    u32 added_before = 0;
    for (const Word& word : words)
    {
      m.mmu.Write<u32>(word.adds ? addi(3, 3, 10) : b(s32(TAIL - word.address)), word.address);
      CHECK_EQ(CallFunction(m, FUNCTION), word.adds ? expected + 9 : added_before + 50);
      m.mmu.Write<u32>(word.hex, word.address);
      CHECK_EQ(CallFunction(m, FUNCTION), expected);
      added_before += word.adds;
    }
  }
}

// A start that was entered fewer times than the JIT's setting is interpreted and never translated,
// however often its code is rewritten and invalidated, because invalidating starts the count again;
// the entry that reaches the setting translates. The driver calls the function k times.
void TestColdStart()
{
  if (g_core != PowerPC::CoreType::JIT)
    return;
  constexpr u32 FUNCTION = CODE + 0x100;
  constexpr u32 HITS = 3;
  Machine m;
  CHECK_EQ(m.context.SetInterpretedHits(HITS), true);
  const auto call_function_times = [&](u32 times) {
    std::vector<u32> driver;
    for (u32 i = 0; i < times; i++)
      driver.push_back(bl(s32(FUNCTION - (CODE + 4 * i))));
    m.state.gpr[3] = 0;
    m.Load(driver);
    m.RunLoaded(driver.size(), 1000);
    return m.state.gpr[3];
  };

  for (u32 round = 1; round <= 5; round++)
  {
    m.mmu.Write<u32>(addi(3, 3, s32(round)), FUNCTION);
    m.mmu.Write<u32>(BLR, FUNCTION + 4);
    m.context.InvalidateCode(FUNCTION, 8);
    CHECK_EQ(call_function_times(HITS - 1), (HITS - 1) * round);
    CHECK_EQ(m.context.GetTranslationCounts().blocks, 0u);
  }

  m.context.InvalidateCode(FUNCTION, 8);
  CHECK_EQ(call_function_times(HITS), HITS * 5);
  CHECK_EQ(m.context.GetTranslationCounts().blocks, 0u);
  m.context.InvalidateCode(FUNCTION, 8);
  CHECK_EQ(call_function_times(HITS + 1), (HITS + 1) * 5);
  CHECK_EQ(m.context.GetTranslationCounts().blocks, 1u);
  CHECK_EQ(m.context.GetBlockCount(), size_t{1});

  m.context.InvalidateCode(FUNCTION, 8);
  CHECK_EQ(m.context.GetBlockCount(), size_t{0});
  CHECK_EQ(call_function_times(1), 5u);
  CHECK_EQ(m.context.GetTranslationCounts().blocks, 1u);
}

// A loop that is interpreted for its first entries and then translated ends in the interpreter's
// state, whichever entry is the first to translate (or none, or the first).
void TestColdLoop()
{
  if (g_core != PowerPC::CoreType::JIT)
    return;
  constexpr u32 ITERATIONS = 12;
  const std::vector<u32> code = {
      li(7, ITERATIONS),
      mtspr(SPR_CTR, 7),
      li(8, DATA),
      addi(3, 3, 3),
      add(4, 4, 3),
      stw(4, 0, 8),
      lwz(5, 0, 8),
      add(6, 6, 5),
      cmpwi(0, 6, 100),
      bge(8),
      addi(9, 9, 1),
      bdnz(-32),
      SC,
  };
  struct EndState
  {
    u32 pc;
    u32 gpr[32];
    u32 cr;
    u32 ctr;
  } end_states[2];
  int translated_downcount = 0;
  for (const u32 hits : {u32(0), u32(1), u32(2), u32(3), u32(4), u32(13)})
  {
    for (const PowerPC::CoreType core : {PowerPC::CoreType::Interpreter, PowerPC::CoreType::JIT})
    {
      std::vector<u8> memory(MEMORY_SIZE);
      PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory.data()), core);
      CHECK_EQ(context.SetInterpretedHits(hits), true);
      TestHost host;
      host.context = &context;
      host.stop_pc = CODE + u32(code.size() - 1) * 4;
      context.SetHost(&host);
      for (size_t i = 0; i < code.size(); i++)
        context.GetMMU().Write<u32>(code[i], CODE + u32(i) * 4);
      context.GetPPCState().pc = CODE;
      CHECK_EQ(context.Run(host, 10000) == PowerPC::RunEnd::Stop, true);
      const PowerPC::PowerPCState& ppc_state = context.GetPPCState();
      EndState& end = end_states[core == PowerPC::CoreType::JIT];
      end.pc = ppc_state.pc;
      std::memcpy(end.gpr, ppc_state.gpr, sizeof end.gpr);
      end.cr = ppc_state.cr.Get();
      end.ctr = ppc_state.spr[SPR_CTR];
      // Cycles are the same however many entries were interpreted first
      if (core == PowerPC::CoreType::JIT)
      {
        if (hits == 0)
          translated_downcount = host.stop_downcount;
        CHECK_EQ(host.stop_downcount, translated_downcount);
      }
    }
    const EndState& want = end_states[0];
    const EndState& got = end_states[1];
    CHECK_EQ(got.pc, want.pc);
    CHECK_EQ(std::memcmp(got.gpr, want.gpr, sizeof got.gpr), 0);
    CHECK_EQ(got.cr, want.cr);
    CHECK_EQ(got.ctr, want.ctr);
    CHECK_EQ(want.gpr[3], 3 * ITERATIONS);
  }
}

// Calls the function at `function` (it returns with blr) `times` times in a row from a driver of
// bl instructions at CODE, and returns the r3 it adds up.
u32 CallFunctionTimes(Machine& m, u32 function, u32 times)
{
  std::vector<u32> driver;
  for (u32 i = 0; i < times; i++)
    driver.push_back(bl(s32(function - (CODE + 4 * i))));
  m.state.gpr[3] = 0;
  m.Load(driver);
  m.RunLoaded(driver.size(), 100000);
  return m.state.gpr[3];
}

// Each way that a start's count is forgotten is needed: when the count is not forgotten, the start
// translates one entry early, which the translation and block counts show.
void TestColdForgets()
{
  if (g_core != PowerPC::CoreType::JIT)
    return;
  constexpr u32 FUNCTION = CODE + 0x800;
  constexpr u32 TARGET = CODE + 0x900;
  constexpr u32 HITS = 3;

  // Another context invalidated the start: this one forgets its count when it drains the range
  {
    Machine invalidator;
    Machine m(invalidator);
    CHECK_EQ(m.context.SetInterpretedHits(HITS), true);
    m.mmu.Write<u32>(addi(3, 3, 1), FUNCTION);
    m.mmu.Write<u32>(BLR, FUNCTION + 4);
    CHECK_EQ(CallFunctionTimes(m, FUNCTION, HITS), HITS);
    invalidator.context.InvalidateCode(FUNCTION, 8);
    CHECK_EQ(CallFunctionTimes(m, FUNCTION, 1), 1u);
    CHECK_EQ(m.context.GetTranslationCounts().blocks, 0u);
  }

  // A change to a later word of a translated block drops the block, whose start counts again
  {
    Machine m;
    CHECK_EQ(m.context.SetInterpretedHits(HITS), true);
    m.mmu.Write<u32>(addi(3, 3, 1), FUNCTION);
    m.mmu.Write<u32>(addi(3, 3, 1), FUNCTION + 4);
    m.mmu.Write<u32>(BLR, FUNCTION + 8);
    CHECK_EQ(CallFunctionTimes(m, FUNCTION, HITS + 1), 2 * (HITS + 1));
    CHECK_EQ(m.context.GetBlockCount(), size_t{1});
    m.mmu.Write<u32>(addi(3, 3, 5), FUNCTION + 4);
    m.context.InvalidateCode(FUNCTION + 4, 4);
    CHECK_EQ(m.context.GetBlockCount(), size_t{0});
    CHECK_EQ(CallFunctionTimes(m, FUNCTION, 1), 6u);
    CHECK_EQ(m.context.GetTranslationCounts().blocks, 1u);
    CHECK_EQ(m.context.GetBlockCount(), size_t{0});
  }

  // A block whose code changed without an invalidation fails its verification and is dropped; its
  // start counts again
  {
    Machine m;
    CHECK_EQ(m.context.SetInterpretedHits(HITS), true);
    m.mmu.Write<u32>(addi(3, 3, 1), FUNCTION);
    m.mmu.Write<u32>(BLR, FUNCTION + 4);
    CHECK_EQ(CallFunctionTimes(m, FUNCTION, HITS + 1), HITS + 1);
    CHECK_EQ(m.context.GetTranslationCounts().blocks, 1u);
    m.mmu.Write<u32>(addi(3, 3, 5), FUNCTION);
    CHECK_EQ(CallFunctionTimes(m, FUNCTION, 1), 5u);
    CHECK_EQ(m.context.GetTranslationCounts().blocks, 1u);
    CHECK_EQ(m.context.GetBlockCount(), size_t{0});
  }

  // A block follows a branch to a start that is not cold, and not to one that is: invalidating
  // the target drops the first block, and leaves the second
  for (const bool target_hot : {false, true})
  {
    Machine m;
    CHECK_EQ(m.context.SetInterpretedHits(HITS), true);
    m.mmu.Write<u32>(addi(3, 3, 1), FUNCTION);
    m.mmu.Write<u32>(b(s32(TARGET - (FUNCTION + 4))), FUNCTION + 4);
    m.mmu.Write<u32>(addi(3, 3, 2), TARGET);
    m.mmu.Write<u32>(BLR, TARGET + 4);
    CHECK_EQ(CallFunctionTimes(m, FUNCTION, HITS), 3 * HITS);
    if (!target_hot)
      m.context.InvalidateCode(TARGET, 8);
    CHECK_EQ(CallFunctionTimes(m, FUNCTION, 1), 3u);
    CHECK_EQ(m.context.GetTranslationCounts().blocks, 1u);
    CHECK_EQ(m.context.GetBlockCount(), size_t{1});
    m.context.InvalidateCode(TARGET, 8);
    CHECK_EQ(m.context.GetBlockCount(), target_hot ? size_t{0} : size_t{1});
  }
}

// A setting that could never translate (the counts saturate) is refused, by the context and by the
// default; a core that does not translate on demand ignores a valid one. The highest setting
// translates on its next entry.
void TestInterpretedHitsLimit()
{
  const bool jit = g_core == PowerPC::CoreType::JIT;
  constexpr u32 MAX = JitBase::MAX_INTERPRETED_HITS;
  Machine m;
  const u32 before = jit ? g_interpreted_hits : 0;
  CHECK_EQ(m.context.GetInterpretedHits(), before);
  CHECK_EQ(m.context.SetInterpretedHits(MAX + 1), false);
  CHECK_EQ(m.context.SetInterpretedHits(0xffffffff), false);
  CHECK_EQ(PowerPC::CPUContext::SetDefaultInterpretedHits(MAX + 1), false);
  CHECK_EQ(m.context.GetInterpretedHits(), before);
  CHECK_EQ(m.context.SetInterpretedHits(2), true);
  CHECK_EQ(m.context.GetInterpretedHits(), jit ? 2u : 0u);
  if (!jit)
    return;

  constexpr u32 FUNCTION = CODE + 0x800;
  CHECK_EQ(m.context.SetInterpretedHits(MAX), true);
  m.mmu.Write<u32>(addi(3, 3, 1), FUNCTION);
  m.mmu.Write<u32>(BLR, FUNCTION + 4);
  CHECK_EQ(CallFunctionTimes(m, FUNCTION, MAX), MAX);
  CHECK_EQ(m.context.GetTranslationCounts().blocks, 0u);
  CHECK_EQ(CallFunctionTimes(m, FUNCTION, 1), 1u);
  CHECK_EQ(m.context.GetTranslationCounts().blocks, 1u);
}

// A loop over more code pages than ColdHits holds tables for still translates what it runs: a start
// that cannot be counted is translated at once, and the others keep their counts.
void TestColdOverCapacity()
{
  if (g_core != PowerPC::CoreType::JIT)
    return;
  constexpr u32 PAGES = u32(ColdHits::MAX_PAGES) + 8;
  constexpr u32 FIRST = 0x10000;
  constexpr u32 HITS = 3;
  std::vector<u8> memory(FIRST + PAGES * 0x1000);
  PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory.data()), g_core);
  CHECK_EQ(context.SetInterpretedHits(HITS), true);
  TestHost host;
  host.context = &context;
  context.SetHost(&host);
  // The caller is a loop of indirect calls: a bl does not reach across this much code
  const u32 end = CODE + 20;
  host.stop_pc = end;
  for (u32 page = 0; page < PAGES; page++)
  {
    const u32 function = FIRST + page * 0x1000;
    context.GetMMU().Write<u32>(addi(3, 3, 1), function);
    context.GetMMU().Write<u32>(BLR, function + 4);
  }
  const u32 caller[] = {mtspr(SPR_CTR, 5), BCTRL, addi(5, 5, 0x1000), cmplw(0, 5, 6), bc(12, 0, -16), SC};
  for (u32 n = 0; n < std::size(caller); n++)
    context.GetMMU().Write<u32>(caller[n], CODE + 4 * n);
  for (u32 round = 0; round <= HITS; round++)
  {
    context.GetPPCState().gpr[3] = 0;
    context.GetPPCState().gpr[5] = FIRST;
    context.GetPPCState().gpr[6] = FIRST + PAGES * 0x1000;
    context.GetPPCState().pc = CODE;
    CHECK_EQ(context.Run(host, 1000000) == PowerPC::RunEnd::Stop, true);
    CHECK_EQ(context.GetPPCState().gpr[3], PAGES);
  }
  CHECK_EQ(context.GetBlockCount() >= PAGES, true);
}

// What a block verifies follows what ProtectCode reported about its pages: a block of read-only
// pages does not, and one that reaches a page not known to be read-only does. Each case runs a
// function that crosses from the page at CODE into the next, which makes two blocks: the function
// and the sc at CODE + 0x200 that ends the run (on the first page).
void TestUnverifiedCode()
{
  if (!BlockBased())
    return;
  const TranslateAtOnce translate_at_once;
  constexpr int RX = PROT_READ | PROT_EXEC;
  constexpr int RWX = PROT_READ | PROT_WRITE | PROT_EXEC;
  constexpr u32 NEXT = CODE + 0x1000;
  constexpr u32 FUNCTION = NEXT - 8;
  struct Case
  {
    int first;   // what was reported for the page at CODE and for the next one: -1 for nothing
    int second;
    u64 verified_blocks;
  };
  const Case cases[] = {
      {-1, -1, 2},
      {RX, RX, 0},
      {PROT_EXEC, PROT_EXEC, 0},
      {RWX, RWX, 2},
      {RX, -1, 1},   // the function reaches a page nothing was reported for
      {RX, RWX, 1},
      {-1, RX, 2},   // the function and the sc are on the unknown page
      {PROT_NONE, PROT_NONE, 2},  // munmap's report makes a page unknown
  };
  for (const auto& [first, second, verified_blocks] : cases)
  {
    if (first >= 0)
      PowerPC::ProtectCode(CODE, 0x1000, first);
    if (second >= 0)
      PowerPC::ProtectCode(NEXT, 0x1000, second);
    Machine m;
    m.mmu.Write<u32>(li(3, 1), FUNCTION);
    m.mmu.Write<u32>(addi(3, 3, 1), FUNCTION + 4);
    m.mmu.Write<u32>(addi(3, 3, 1), FUNCTION + 8);
    m.mmu.Write<u32>(BLR, FUNCTION + 12);
    CHECK_EQ(CallFunction(m, FUNCTION), 3u);
    const PowerPC::TranslationCounts counts = m.context.GetTranslationCounts();
    CHECK_EQ(counts.blocks, 2u);
    CHECK_EQ(counts.verified_blocks, verified_blocks);
    PowerPC::ProtectCode(CODE, 0x2000, PROT_NONE);
  }
}

// Another thread that keeps rewriting the first word of a verified block makes its check fail almost
// every time. Each failure charges a cycle, so the run still ends within its budget, with at most
// that many translations. The writer stops after a second, so a core that charges nothing ends with
// a count far past the budget instead of hanging.
void TestVerifyRaceBudget()
{
  if (!BlockBased())
    return;
  constexpr int BUDGET = 1000;
  Machine m;
  m.mmu.Write<u32>(li(3, 0), CODE);
  m.mmu.Write<u32>(b(-4), CODE + 4);
  std::atomic<bool> done{false};
  std::atomic<bool> started{false};
  std::thread writer([&] {
    const auto stop = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    for (u32 v = 0; !done && std::chrono::steady_clock::now() < stop;)
    {
      for (int i = 0; i < 1000; i++)
        std::atomic_ref<u32>(*reinterpret_cast<u32*>(m.mmu.HostAddress(CODE)))
            .store(std::byteswap(li(3, s32(++v & 0x7fff))), std::memory_order_relaxed);
      started = true;
    }
  });
  while (!started)
    std::this_thread::yield();
  m.state.pc = CODE;
  CHECK_EQ(m.context.Run(m.host, BUDGET) == PowerPC::RunEnd::Budget, true);
  done = true;
  writer.join();
  CHECK_EQ(m.context.GetTranslationCounts().blocks <= BUDGET + 2, true);
}

// Each system call rewrites the first word of the loop, which the core translated from the old one
class RewriteHost final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override
  {
    if (rewrite)
      context->GetMMU().Write<u32>(li(5, ++calls), CODE);
  }
  void Exception(PowerPC::PowerPCState& ppc_state) override {}
  u64 TimeBase() override { return 0; }

  PowerPC::CPUContext* context = nullptr;
  bool rewrite = false;
  int calls = 0;
};

// A verify that fails charges a cycle. The loop's first word is rewritten, with no invalidation, by
// every system call, so every entry of its block fails and is charged; the same loop that is not
// rewritten gets more iterations out of the same budget. Timing-free, unlike VerifyRaceBudget.
void TestVerifyMismatchCharge()
{
  if (!BlockBased())
    return;
  u32 iterations[2];
  for (const bool rewrite : {false, true})
  {
    Machine m;
    RewriteHost host;
    host.context = &m.context;
    host.rewrite = rewrite;
    m.mmu.Write<u32>(li(5, 0), CODE);
    m.mmu.Write<u32>(addi(7, 7, 1), CODE + 4);
    m.mmu.Write<u32>(SC, CODE + 8);
    m.mmu.Write<u32>(b(-12), CODE + 12);
    m.state.pc = CODE;
    CHECK_EQ(m.context.Run(host, 3000) == PowerPC::RunEnd::Budget, true);
    iterations[rewrite] = m.state.gpr[7];
    CHECK_EQ(host.calls > 0, rewrite);
  }
  CHECK_EQ(iterations[1] < iterations[0], true);
}

// A block of code that is unmapped, with no invalidation, is verified: the read of its words
// faults, which is not the guest's DSI, and the block is translated again. It runs the words that are
// still mapped and takes the ISI at the first that is not. The interpreter does the same on fetch.
// Started at the last word before the page, the first two words of the block are on both sides of
// the boundary, which one 64-bit read of them crosses.
void UnmappedCodeFrom(u32 start_offset)
{
  constexpr u32 BLOCK = 0x4000;
  CHECK_EQ(sysconf(_SC_PAGESIZE) <= BLOCK, true);
  if (sysconf(_SC_PAGESIZE) > BLOCK)
    return;
  u8* memory = static_cast<u8*>(
      mmap(nullptr, 2 * BLOCK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  CHECK_EQ(memory != MAP_FAILED, true);

  struct sigaction action = {}, old_segv, old_bus;
  action.sa_sigaction = HostFaultHandler;
  action.sa_flags = SA_SIGINFO | SA_NODEFER;
  sigemptyset(&action.sa_mask);
  sigaction(SIGSEGV, &action, &old_segv);
  sigaction(SIGBUS, &action, &old_bus);

  PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory), g_core);
  PowerPC::PowerPCState& state = context.GetPPCState();
  FaultHost host;
  host.context = &context;
  context.GetMMU().Write<u32>(li(3, 7), BLOCK - 8);
  context.GetMMU().Write<u32>(li(4, 8), BLOCK - 4);
  context.GetMMU().Write<u32>(b(0), BLOCK);  // spins until the budget ends
  state.pc = BLOCK - start_offset;
  CHECK_EQ(context.Run(host, 10) == PowerPC::RunEnd::Budget, true);
  CHECK_EQ(state.gpr[3], start_offset == 8 ? 7u : 0u);

  CHECK_EQ(mprotect(memory + BLOCK, BLOCK, PROT_NONE), 0);
  state.gpr[3] = 0;
  state.gpr[4] = 0;
  state.pc = BLOCK - start_offset;
  context.Run(host, 10);
  sigaction(SIGSEGV, &old_segv, nullptr);
  sigaction(SIGBUS, &old_bus, nullptr);
  CHECK_EQ(host.exceptions.size(), size_t(1));
  if (host.exceptions.size() == 1)
  {
    CHECK_EQ(host.exceptions[0], u32(EXCEPTION_ISI));
    CHECK_EQ(host.pcs[0], BLOCK);
  }
  CHECK_EQ(state.gpr[3], start_offset == 8 ? 7u : 0u);
  CHECK_EQ(state.gpr[4], 8u);
  munmap(memory, 2 * BLOCK);
}

void TestUnmappedCode()
{
  UnmappedCodeFrom(8);
  UnmappedCodeFrom(4);
}

// A mapping that is unmapped and mapped again at the same address with other code, and invalidated,
// runs the other code.
void TestRemappedCode()
{
  void* const memory = mmap(nullptr, MEMORY_SIZE, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  CHECK_EQ(memory != MAP_FAILED, true);
  PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory), g_core);
  TestHost host;
  host.context = &context;
  context.SetHost(&host);

  constexpr u32 FUNCTION = CODE + 0x100;
  constexpr u32 END = CODE + 0x200;
  for (u32 value = 1; value <= 2; value++)
  {
    if (value == 2)
    {
      CHECK_EQ(munmap(memory, MEMORY_SIZE), 0);
      CHECK_EQ(mmap(memory, MEMORY_SIZE, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == memory,
               true);
      context.InvalidateCode(0, MEMORY_SIZE);
    }
    context.GetMMU().Write<u32>(li(3, value), FUNCTION);
    context.GetMMU().Write<u32>(BLR, FUNCTION + 4);
    context.GetMMU().Write<u32>(SC, END);
    context.GetPPCState().pc = FUNCTION;
    context.GetPPCState().spr[SPR_LR] = END;
    host.stop_pc = END;
    CHECK_EQ(context.Run(host, 1000) == PowerPC::RunEnd::Stop, true);
    CHECK_EQ(context.GetPPCState().gpr[3], value);
  }
  munmap(memory, MEMORY_SIZE);
}

// Blocks whose pcs are equal modulo the 256 KiB fast block map evict each other from it. A miss
// must find the block again, not compile it again.
void TestCollidingBlocks()
{
  constexpr u32 A = 0x1000;
  constexpr u32 B = 0x41000;
  std::vector<u8> memory(B + 0x1000);
  PowerPC::CPUContext context(reinterpret_cast<uintptr_t>(memory.data()), g_core);
  TestHost host;
  host.context = &context;
  context.SetHost(&host);
  PowerPC::PowerPCState& state = context.GetPPCState();
  PowerPC::MMU& mmu = context.GetMMU();
  // A and B jump to each other through CTR, so that each is a block of its own
  mmu.Write<u32>(addi(3, 3, 1), A);
  mmu.Write<u32>(mtspr(SPR_CTR, 5), A + 4);
  mmu.Write<u32>(BCTR, A + 8);
  mmu.Write<u32>(addi(4, 4, 1), B);
  mmu.Write<u32>(mtspr(SPR_CTR, 6), B + 4);
  mmu.Write<u32>(BCTR, B + 8);
  state.gpr[5] = B;
  state.gpr[6] = A;
  state.pc = A;
  CHECK_EQ(context.Run(host, 200) == PowerPC::RunEnd::Budget, true);
  CHECK_EQ(state.gpr[3] > 10 && state.gpr[4] > 10, true);
  CHECK_EQ(context.GetBlockCount(), BlockBased() ? size_t{2} : size_t{0});
}

// Another thread's rewrite of code this thread has translated runs after this thread's isync. The
// reader calls a function, tells the writer, and waits for the writer's flag. The writer, once told,
// rewrites the function's first word, invalidates it (an icbi, or the host's InvalidateCode as the
// loader's hooks do), and sets the flag. The reader's isync, then a call to the function, run the
// new word. The code pages are reported read-only, so that no block verifies its words and only the
// invalidation can drop one.
void TestCrossThreadRewrite()
{
  constexpr u32 FUNCTION = CODE + 0x100;
  constexpr u32 READER = 0x2000;
  constexpr u32 READY = DATA;
  constexpr u32 FLAG = DATA + 4;
  const auto word = [](Machine& m, u32 address) {
    return std::atomic_ref<u32>(*reinterpret_cast<u32*>(m.mmu.HostAddress(address)));
  };

  PowerPC::ProtectCode(CODE, READER + 0x1000 - CODE, PROT_READ | PROT_EXEC);
  for (const bool with_icbi : {true, false})
  {
    Machine writer;
    Machine reader(writer);
    reader.code_start = READER;
    writer.mmu.Write<u32>(li(3, 1), FUNCTION);
    writer.mmu.Write<u32>(BLR, FUNCTION + 4);
    const u32 new_word = li(3, 2);
    // The reader's r10 is the first call's result, and r3 the second's
    const std::vector<u32> reader_code = {
        bl(FUNCTION - READER),
        addi(10, 3, 0),
        li(8, DATA),
        li(4, 1),
        stw(4, 0, 8),  // READY
        lwz(4, 4, 8),  // loop: FLAG
        cmpwi(0, 4, 0),
        beq(-8),
        isync(),
        bl(FUNCTION - (READER + 9 * 4)),
    };
    reader.Load(reader_code);
    writer.Load({addis(4, 0, s32(new_word >> 16)), addi(4, 4, s32(new_word & 0xffff)),
                 li(6, FUNCTION), stw(4, 0, 6), icbi(0, 6), sync(), li(7, 1), li(8, DATA),
                 stw(7, 4, 8)});

    u32 reader_end = 0;
    std::thread reader_thread([&] { reader_end = reader.RunLoaded(reader_code.size(), 1 << 30); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (word(reader, READY).load(std::memory_order_acquire) == 0 &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    CHECK_EQ(word(reader, READY).load(std::memory_order_acquire) != 0, true);

    if (with_icbi)
    {
      writer.RunLoaded(9, 1000);
    }
    else
    {
      writer.mmu.Write<u32>(new_word, FUNCTION);
      writer.context.InvalidateCode(FUNCTION, 4);
      std::atomic_thread_fence(std::memory_order_seq_cst);
      word(writer, FLAG).store(std::byteswap(u32{1}), std::memory_order_relaxed);
    }
    reader_thread.join();
    CHECK_EQ(reader_end, READER + u32(reader_code.size()) * 4);
    CHECK_EQ(reader.state.gpr[10], 1u);
    CHECK_EQ(reader.state.gpr[3], 2u);
  }
  PowerPC::ProtectCode(CODE, READER + 0x1000 - CODE, PROT_NONE);
}

// Threads that make a context, run on it and end, while another thread invalidates: no context stays
// registered, and every run sees the function.
void TestContextsComeAndGo()
{
  if (!BlockBased())
    return;
  constexpr u32 FUNCTION = CODE + 0x100;
  constexpr int THREADS = 100;
  Machine invalidator;
  invalidator.mmu.Write<u32>(li(3, 1), FUNCTION);
  invalidator.mmu.Write<u32>(BLR, FUNCTION + 4);
  const size_t registered = PowerPC::InvalidationQueue::RegisteredCount();

  for (int i = 0; i < THREADS; i++)
  {
    std::atomic<bool> ended{false};
    u32 result = 0;
    std::thread worker([&] {
      // Set after the context is gone, so that the invalidations overlap its destruction
      struct Ended
      {
        std::atomic<bool>& flag;
        ~Ended() { flag = true; }
      } on_exit{ended};
      Machine m(invalidator);
      result = CallFunction(m, FUNCTION);
    });
    while (!ended)
    {
      invalidator.context.InvalidateCode(FUNCTION, 4);
      std::this_thread::yield();
    }
    worker.join();
    CHECK_EQ(result, 1u);
  }
  CHECK_EQ(PowerPC::InvalidationQueue::RegisteredCount(), registered);
}

// A fork's child, with another thread's context left behind, invalidates and runs the new code
void TestForkInvalidate()
{
  if (!BlockBased())
    return;
  constexpr u32 FUNCTION = CODE + 0x100;
  Machine m;
  m.mmu.Write<u32>(li(3, 1), FUNCTION);
  m.mmu.Write<u32>(BLR, FUNCTION + 4);
  CHECK_EQ(CallFunction(m, FUNCTION), 1u);

  std::atomic<bool> other_ready{false};
  std::atomic<bool> release{false};
  std::thread other([&] {
    Machine other_machine(m);
    other_ready = true;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!release && std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
  });
  while (!other_ready)
    std::this_thread::yield();

  const pid_t pid = fork();
  if (pid == 0)
  {
    alarm(10);
    m.mmu.Write<u32>(li(3, 2), FUNCTION);
    m.context.InvalidateCode(FUNCTION, 4);
    _exit(CallFunction(m, FUNCTION) == 2u ? 0 : 1);
  }
  int status = 0;
  CHECK_EQ(waitpid(pid, &status, 0), pid);
  CHECK_EQ(WIFEXITED(status) && WEXITSTATUS(status) == 0, true);
  release = true;
  other.join();
}

// A context that is not run while others queue more invalidations than its queue holds drops every
// block, not only the ones in the ranges it saw. The function is outside all of them. The code pages
// are reported read-only, so no block verifies its words.
void TestInvalidationOverflow()
{
  if (!BlockBased())
    return;
  const TranslateAtOnce translate_at_once;
  constexpr u32 FUNCTION = CODE + 0x100;
  PowerPC::ProtectCode(CODE, 0x1000, PROT_READ | PROT_EXEC);
  Machine invalidator;
  Machine m(invalidator);
  m.mmu.Write<u32>(li(3, 1), FUNCTION);
  m.mmu.Write<u32>(BLR, FUNCTION + 4);
  CHECK_EQ(CallFunction(m, FUNCTION), 1u);
  m.mmu.Write<u32>(li(3, 2), FUNCTION);

  // Fewer than the queue holds, and elsewhere: the translated function stays
  for (u32 i = 0; i < PowerPC::InvalidationQueue::MAX_RANGES; i++)
    invalidator.context.InvalidateCode(0x20000 + i * 64, 32);
  CHECK_EQ(CallFunction(m, FUNCTION), 1u);

  for (u32 i = 0; i <= PowerPC::InvalidationQueue::MAX_RANGES; i++)
    invalidator.context.InvalidateCode(0x20000 + i * 64, 32);
  CHECK_EQ(CallFunction(m, FUNCTION), 2u);
  PowerPC::ProtectCode(CODE, 0x1000, PROT_NONE);
}

// TimeBase runs from inside the mftb block, without returning to the dispatcher: on the third call
// another context rewrites and invalidates target, while the links into isync and target are live.
class LinkedIsyncHost final : public PowerPC::Host
{
public:
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override
  {
    ppc_state.npc = ppc_state.pc;
    runner->Stop();
  }
  void Exception(PowerPC::PowerPCState& ppc_state) override { runner->Stop(); }
  u64 TimeBase() override
  {
    if (++calls != 3)
      return 0;
    invalidator->GetMMU().Write<u32>(li(3, 2), target);
    invalidator->InvalidateCode(target, 4);
    return 1;
  }

  PowerPC::CPUContext* runner = nullptr;
  PowerPC::CPUContext* invalidator = nullptr;
  u32 target = 0;
  int calls = 0;
};

// A linked mftb -> isync -> target loop runs twice within one slice so every block is translated
// unverified and linked, then TimeBase queues another context's invalidation of target; isync must
// drain it before jumping to target. Conditional branches keep the analyzer from merging the blocks.
void TestLinkedIsyncDrain()
{
  constexpr u32 TARGET = CODE + 0x100;
  constexpr u32 ISYNC = TARGET - 4;
  PowerPC::ProtectCode(CODE, 0x1000, PROT_READ | PROT_EXEC);
  Machine invalidator;
  Machine m(invalidator);
  LinkedIsyncHost host;
  host.runner = &m.context;
  host.invalidator = &invalidator.context;
  host.target = TARGET;

  m.mmu.Write<u32>(mftb(5, 268), CODE);
  m.mmu.Write<u32>(cmpwi(0, 5, 2), CODE + 4);
  m.mmu.Write<u32>(bne(ISYNC - (CODE + 8)), CODE + 8);
  m.mmu.Write<u32>(SC, CODE + 12);

  m.mmu.Write<u32>(isync(), ISYNC);

  m.mmu.Write<u32>(li(3, 1), TARGET);
  m.mmu.Write<u32>(cmpwi(0, 5, 0), TARGET + 4);
  m.mmu.Write<u32>(bne(12), TARGET + 8);
  m.mmu.Write<u32>(addi(10, 3, 0), TARGET + 12);
  m.mmu.Write<u32>(beq(CODE - (TARGET + 16)), TARGET + 16);
  m.mmu.Write<u32>(SC, TARGET + 20);

  m.state.pc = CODE;
  CHECK_EQ(m.context.Run(host, 1000) == PowerPC::RunEnd::Stop, true);
  CHECK_EQ(m.context.GetTranslationCounts().verified_blocks, 0u);
  CHECK_EQ(host.calls, 3);
  CHECK_EQ(m.state.pc, TARGET + 20);
  CHECK_EQ(m.state.gpr[10], 1u);
  CHECK_EQ(m.state.gpr[3], 2u);
  PowerPC::ProtectCode(CODE, 0x1000, PROT_NONE);
}

// The tests below run code through bctrl and blr, whose exits a JIT gives a cache of their own
// target. A site fills its cache from the second call on, so each test calls more than once first.

// A bctrl site that called a function again and again runs the function's new words after the host
// invalidates it, or, where nothing was reported for its page, after the block's own check fails.
void TestIndirectCacheInvalidate()
{
  constexpr u32 FUNCTION = CODE + 0x100;
  for (const int prot : {-1, PROT_READ | PROT_EXEC})
  {
    if (prot >= 0)
      PowerPC::ProtectCode(CODE, 0x1000, prot);
    Machine m;
    m.mmu.Write<u32>(li(3, 1), FUNCTION);
    m.mmu.Write<u32>(BLR, FUNCTION + 4);
    m.Load({mtspr(SPR_CTR, 7), BCTRL});
    m.state.gpr[7] = FUNCTION;
    for (u32 result = 1; result <= 4; result++)
    {
      for (int i = 0; i < 3; i++)
      {
        m.state.gpr[3] = 0;
        CHECK_EQ(m.RunLoaded(2, 1000), CODE + 8);
        CHECK_EQ(m.state.gpr[3], result);
      }
      m.mmu.Write<u32>(li(3, result + 1), FUNCTION);
      if (prot >= 0)
        m.context.InvalidateCode(FUNCTION, 4);
    }
    PowerPC::ProtectCode(CODE, 0x1000, PROT_NONE);
  }
}

// A function that the guest rewrites and icbis before each call, from the loop that calls it through
// bctrl, runs the word that was stored last. r10 sums the results 0 to 4.
void TestIndirectCacheIcbiLoop()
{
  constexpr u32 FUNCTION = CODE + 0x100;
  Machine m;
  m.mmu.Write<u32>(li(3, 100), FUNCTION);
  m.mmu.Write<u32>(BLR, FUNCTION + 4);
  m.Run({li(6, FUNCTION), li(5, 0), addis(4, 0, 0x3860), add(4, 4, 5), stw(4, 0, 6), icbi(0, 6),
         mtspr(SPR_CTR, 6), BCTRL, add(10, 10, 3), addi(5, 5, 1), cmpwi(0, 5, 5), bne(-36)});
  CHECK_EQ(m.state.gpr[10], 10u);
}

// A bctrl whose target changes at every call (cycling through five functions, so no call finds the
// last one's target), and a blr that returns now to the word after its call and now to the one after
// that, as a function that adjusts LR does: each exit follows its register each time.
void TestIndirectCachePolymorphic()
{
  constexpr u32 TABLE = DATA;
  constexpr u32 FUNCTIONS = CODE + 0x100;
  constexpr int COUNT = 5;
  Machine m;
  for (int i = 0; i < COUNT; i++)
  {
    m.mmu.Write<u32>(FUNCTIONS + 8 * i, TABLE + 4 * i);
    m.mmu.Write<u32>(addi(4, 4, i + 1), FUNCTIONS + 8 * i);
    m.mmu.Write<u32>(BLR, FUNCTIONS + 8 * i + 4);
  }
  // r5 is the table offset of the function to call, r3 counts the 23 calls down
  m.state.gpr[3] = 23;
  m.state.gpr[8] = TABLE;
  m.Run({lwzx(10, 8, 5), mtspr(SPR_CTR, 10), BCTRL, addi(5, 5, 4), cmpwi(0, 5, 20), bne(8),
         li(5, 0), addi(3, 3, -1), cmpwi(0, 3, 0), bne(-36)});
  u32 expected = 0;
  for (int i = 0, k = 0; i < 23; i++, k = (k + 1) % COUNT)
    expected += k + 1;
  CHECK_EQ(m.state.gpr[4], expected);
}

// A bctrl site that calls three functions in turn keeps getting the right one, and a JIT stops giving
// it a cache after its target changed JitBaseBlockCache::INDIRECT_MEGAMORPHIC_CHANGES times.
void TestIndirectCacheMegamorphic()
{
  constexpr u32 TABLE = DATA;
  constexpr u32 FUNCTIONS = CODE + 0x100;
  constexpr int COUNT = 3;
  constexpr int CALLS = 40;
  Machine m;
  for (int i = 0; i < COUNT; i++)
  {
    m.mmu.Write<u32>(FUNCTIONS + 8 * i, TABLE + 4 * i);
    m.mmu.Write<u32>(addi(4, 4, 1 << i), FUNCTIONS + 8 * i);
    m.mmu.Write<u32>(BLR, FUNCTIONS + 8 * i + 4);
  }
  m.state.gpr[3] = CALLS;
  m.state.gpr[8] = TABLE;
  m.Run({lwzx(10, 8, 5), mtspr(SPR_CTR, 10), BCTRL, addi(5, 5, 4), cmpwi(0, 5, 4 * COUNT), bne(8),
         li(5, 0), addi(3, 3, -1), cmpwi(0, 3, 0), bne(-36)});
  u32 expected = 0;
  for (int i = 0; i < CALLS; i++)
    expected += 1 << (i % COUNT);
  CHECK_EQ(m.state.gpr[4], expected);
  const bool jit = g_core == PowerPC::CoreType::JIT;
  CHECK_EQ(m.context.GetTranslationCounts().megamorphic_exits, jit ? 1u : 0u);
}

// A site that calls one function eight times, then another, and again, hits often enough to stay
// cached: only misses in a row count against a slot.
void TestIndirectCacheMostlyOneTarget()
{
  constexpr u32 TABLE = DATA;
  constexpr u32 FUNCTIONS = CODE + 0x100;
  constexpr int COUNT = 9;
  constexpr int SWEEPS = 7;
  Machine m;
  m.mmu.Write<u32>(addi(4, 4, 1), FUNCTIONS);
  m.mmu.Write<u32>(BLR, FUNCTIONS + 4);
  m.mmu.Write<u32>(addi(4, 4, 100), FUNCTIONS + 8);
  m.mmu.Write<u32>(BLR, FUNCTIONS + 12);
  for (int i = 0; i < COUNT; i++)
    m.mmu.Write<u32>(FUNCTIONS + (i == COUNT - 1 ? 8 : 0), TABLE + 4 * i);
  m.state.gpr[3] = SWEEPS * COUNT;
  m.state.gpr[8] = TABLE;
  m.Run({lwzx(10, 8, 5), mtspr(SPR_CTR, 10), BCTRL, addi(5, 5, 4), cmpwi(0, 5, 4 * COUNT), bne(8),
         li(5, 0), addi(3, 3, -1), cmpwi(0, 3, 0), bne(-36)});
  CHECK_EQ(m.state.gpr[4], u32(SWEEPS * (COUNT - 1 + 100)));
  CHECK_EQ(m.context.GetTranslationCounts().megamorphic_exits, 0u);
}

// A site whose function is invalidated again and again changes no target: the slot it fills anew each
// time is never counted against it.
void TestIndirectCacheInvalidatedNotMegamorphic()
{
  constexpr u32 FUNCTION = CODE + 0x100;
  PowerPC::ProtectCode(CODE, 0x1000, PROT_READ | PROT_EXEC);
  Machine m;
  m.mmu.Write<u32>(li(3, 1), FUNCTION);
  m.mmu.Write<u32>(BLR, FUNCTION + 4);
  m.Load({mtspr(SPR_CTR, 7), BCTRL});
  m.state.gpr[7] = FUNCTION;
  for (int i = 0; i < 4 * int(JitBaseBlockCache::INDIRECT_MEGAMORPHIC_CHANGES); i++)
  {
    m.state.gpr[3] = 0;
    CHECK_EQ(m.RunLoaded(2, 1000), CODE + 8);
    CHECK_EQ(m.state.gpr[3], 1u);
    m.context.InvalidateCode(FUNCTION, 4);
  }
  CHECK_EQ(m.context.GetTranslationCounts().megamorphic_exits, 0u);
  PowerPC::ProtectCode(CODE, 0x1000, PROT_NONE);
}

void TestIndirectCacheReturnsElsewhere()
{
  constexpr u32 FUNCTION = CODE + 0x100;
  Machine m;
  // Returns to the call's next word, or, when r6 is odd, to the one after it
  m.mmu.Write<u32>(mfspr(0, SPR_LR), FUNCTION);
  m.mmu.Write<u32>(rlwinm(9, 6, 2, 29, 29), FUNCTION + 4);
  m.mmu.Write<u32>(add(0, 0, 9), FUNCTION + 8);
  m.mmu.Write<u32>(mtspr(SPR_LR, 0), FUNCTION + 12);
  m.mmu.Write<u32>(BLR, FUNCTION + 16);
  m.Run({bl(FUNCTION - CODE), addi(5, 5, 1), addi(6, 6, 1), cmpwi(0, 6, 8), bne(-16)});
  CHECK_EQ(m.state.gpr[5], 4u);
  CHECK_EQ(m.state.gpr[6], 8u);
}

// The nested run rewrites and icbis a function that the outer run's bctrl site called three times:
// the outer run calls it again, from the same site, and runs the new word. The outer run's registers
// are its own, as the nested run restores them.
void TestIndirectCacheNested()
{
  constexpr u32 FUNCTION = NestedHost::NESTED_CODE + 0x40;
  const u32 word = addi(4, 4, 10);
  NestedHost host;
  std::vector<u32> nested = {addis(11, 0, s32(word >> 16)), addi(11, 11, s32(word & 0xffff)),
                             li(12, FUNCTION), stw(11, 0, 12), icbi(0, 12), SC};
  nested.resize(0x40 / 4, ori(0, 0, 0));
  nested.push_back(addi(4, 4, 1));
  nested.push_back(BLR);
  const PowerPC::PowerPCState state = RunNested(
      host,
      {li(8, FUNCTION), mtspr(SPR_CTR, 8), BCTRL, addi(5, 5, 1), cmpwi(0, 5, 3), bne(-16), SC,
       li(5, 2), b(-28)},
      nested);
  CHECK_EQ(host.syscalls, 3);
  CHECK_EQ(state.gpr[4], 13u);
  CHECK_EQ(state.gpr[5], 3u);
}

class IndirectClearHost final : public PowerPC::Host
{
public:
  static constexpr u32 FUNCTION = CODE + 0x100;

  // The first two system calls clear the cache, and rewrite the function without invalidating it:
  // after a clear nothing may run a block that was translated before it
  void SystemCall(PowerPC::PowerPCState& ppc_state, u32 inst) override
  {
    if (++syscalls > 2)
    {
      context->Stop();
      return;
    }
    context->ClearCache();
    mmu->Write<u32>(li(7, 1 + syscalls), FUNCTION);
  }

  void Exception(PowerPC::PowerPCState& ppc_state) override { exceptions++; }
  u64 TimeBase() override { return 0; }

  PowerPC::CPUContext* context = nullptr;
  PowerPC::MMU* mmu = nullptr;
  int syscalls = 0;
  int exceptions = 0;
};

// A loop that calls a function through bctrl runs the function's new word after the host cleared the
// cache: the clear leaves no block, and no slot that remembers one, for the call to jump to.
void TestIndirectCacheClear()
{
  Machine m;
  m.Load({li(8, IndirectClearHost::FUNCTION), mtspr(SPR_CTR, 8), BCTRL, addi(5, 5, 1),
          cmpwi(0, 5, 3), bne(-16), SC, li(5, 2), b(-28)});
  m.mmu.Write<u32>(li(7, 1), IndirectClearHost::FUNCTION);
  m.mmu.Write<u32>(BLR, IndirectClearHost::FUNCTION + 4);
  IndirectClearHost host;
  host.context = &m.context;
  host.mmu = &m.mmu;
  m.state.pc = CODE;
  CHECK_EQ(m.context.Run(host, 1000000) == PowerPC::RunEnd::Stop, true);
  CHECK_EQ(host.syscalls, 3);
  CHECK_EQ(host.exceptions, 0);
  CHECK_EQ(m.state.gpr[7], 3u);
}

// The reader calls a function through bctrl until it returns 2, and the writer, running meanwhile,
// rewrites the function and invalidates it. The reader's hits skip the poll of its dispatcher, so
// it sees the invalidation at the poll of its downcount, and must end.
void TestIndirectCacheCrossThread()
{
  constexpr u32 FUNCTION = CODE + 0x100;
  constexpr u32 READER = 0x2000;
  PowerPC::ProtectCode(CODE, READER + 0x1000 - CODE, PROT_READ | PROT_EXEC);
  Machine writer;
  Machine reader(writer);
  reader.code_start = READER;
  writer.mmu.Write<u32>(li(3, 1), FUNCTION);
  writer.mmu.Write<u32>(BLR, FUNCTION + 4);
  reader.Load({mtspr(SPR_CTR, 7), BCTRL, cmpwi(0, 3, 2), bne(-12)});
  reader.state.gpr[7] = FUNCTION;

  std::atomic<bool> done = false;
  u32 reader_end = 0;
  std::thread reader_thread([&] {
    reader_end = reader.RunLoaded(4, 1 << 30);
    done = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  writer.mmu.Write<u32>(li(3, 2), FUNCTION);
  writer.context.InvalidateCode(FUNCTION, 4);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!done && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  if (!done)
  {
    std::printf("%s:%d: the reader never saw the invalidation\n", __FILE__, __LINE__);
    std::fflush(stdout);
    _exit(1);
  }
  reader_thread.join();
  CHECK_EQ(reader_end, READER + 16);
  PowerPC::ProtectCode(CODE, READER + 0x1000 - CODE, PROT_NONE);
}

// An invalidation that another thread queued while a block runs is applied before a missed indirect
// exit jumps to a block: the target is a block the reader has translated and the writer then
// rewrote (mftb makes the request from inside the block, so no poll comes before the bctrl).
void TestIndirectCacheMissWithPendingInvalidation()
{
  constexpr u32 FIRST = CODE + 0x100;
  constexpr u32 SECOND = CODE + 0x180;
  constexpr u32 READER = 0x2000;
  PowerPC::ProtectCode(CODE, READER + 0x1000 - CODE, PROT_READ | PROT_EXEC);
  Machine writer;
  Machine reader(writer);
  reader.code_start = READER;
  for (const u32 function : {FIRST, SECOND})
  {
    writer.mmu.Write<u32>(li(3, function == FIRST ? 1 : 2), function);
    writer.mmu.Write<u32>(BLR, function + 4);
  }
  reader.Load({mftb(9, SPR_TL), mtspr(SPR_CTR, 7), BCTRL});
  // The exit remembers FIRST, after SECOND has been translated
  for (const u32 function : {SECOND, FIRST, FIRST, FIRST})
  {
    reader.state.gpr[7] = function;
    CHECK_EQ(reader.RunLoaded(3, 1000), READER + 12);
  }
  reader.host.invalidator = &writer.context;
  reader.host.invalidate_address = SECOND;
  reader.host.invalidate_word = li(3, 3);
  reader.state.gpr[7] = SECOND;
  CHECK_EQ(reader.RunLoaded(3, 1000), READER + 12);
  CHECK_EQ(reader.state.gpr[3], 3u);
  PowerPC::ProtectCode(CODE, READER + 0x1000 - CODE, PROT_NONE);
}

// Blocks at the top of the address space are dropped by an invalidation that reaches 4 GiB: the
// last page (the commpage is at 0xffff8000) and a block whose last word is 0xfffffffc.
void TestTopOfAddressSpace()
{
  constexpr u32 PAGE = 0xffff8000;
  constexpr u32 LAST = 0xfffffff8;
  constexpr u32 RETURN_TO = 0xffff1000;
  constexpr u32 OTHER = 0xffff1100;
  Machine m(0, 0xffff2000);
  m.mmu.Write<u32>(SC, RETURN_TO);
  m.mmu.Write<u32>(b(0), RETURN_TO + 4);  // a stale run spins here, until its budget ends
  m.mmu.Write<u32>(SC, OTHER);

  // Runs from `from` with the return address RETURN_TO until the sc at `stop`
  const auto call = [&](u32 from, u32 stop)
  {
    m.state.pc = from;
    m.state.spr[SPR_LR] = RETURN_TO;
    m.host.stop_pc = stop;
    CHECK_EQ(m.context.Run(m.host, 1000) == PowerPC::RunEnd::Stop, true);
    CHECK_EQ(m.state.pc, stop);
  };

  m.mmu.Write<u32>(li(3, 1), PAGE);
  m.mmu.Write<u32>(BLR, PAGE + 4);
  call(PAGE, RETURN_TO);
  CHECK_EQ(m.state.gpr[3], 1u);
  m.mmu.Write<u32>(li(3, 2), PAGE);
  m.context.InvalidateCode(PAGE, 0x8000);
  call(PAGE, RETURN_TO);
  CHECK_EQ(m.state.gpr[3], 2u);

  // The last word changes from blr to bctr, and only that word is invalidated
  m.mmu.Write<u32>(li(4, 1), LAST);
  m.mmu.Write<u32>(BLR, LAST + 4);
  call(LAST, RETURN_TO);
  CHECK_EQ(m.state.gpr[4], 1u);
  m.mmu.Write<u32>(0x4e800420, LAST + 4);
  m.context.InvalidateCode(LAST + 4, 4);
  m.state.spr[SPR_CTR] = OTHER;
  call(LAST, OTHER);
}

void TestCoreSelection()
{
  using PowerPC::CoreType;
  unsetenv("DARLING_PPC_CORE");
  CHECK_EQ(PowerPC::SelectCore() == PowerPC::DEFAULT_CORE, true);
#if defined(_M_ARM_64) || defined(_M_X86_64)
  CHECK_EQ(PowerPC::SelectCore() == CoreType::JIT, true);
#else
  CHECK_EQ(PowerPC::SelectCore() == CoreType::Interpreter, true);
#endif
  setenv("DARLING_PPC_CORE", "interpreter", 1);
  CHECK_EQ(PowerPC::SelectCore() == CoreType::Interpreter, true);
  setenv("DARLING_PPC_CORE", "cached", 1);
  CHECK_EQ(PowerPC::SelectCore() == CoreType::CachedInterpreter, true);
  setenv("DARLING_PPC_CORE", "jit", 1);
  CHECK_EQ(PowerPC::SelectCore() == CoreType::JIT, true);

  // An unknown name, even an empty one or another case, aborts and names the variable and value
  for (const char* name : {"bogus", "", "JIT"})
  {
    setenv("DARLING_PPC_CORE", name, 1);
    const ChildResult result = RunInChild([] { PowerPC::SelectCore(); });
    CHECK_EQ(result.signal, SIGABRT);
    CHECK_EQ(result.output.find("DARLING_PPC_CORE=\"" + std::string(name) + "\"") != std::string::npos,
             true);
  }
  unsetenv("DARLING_PPC_CORE");
}

// A CPUContext makes a panic alert fatal. This runs before any test makes one in this process, so
// the first child still has the alerts off.
void TestPanicAbortsWithContext()
{
  const ChildResult without = RunInChild([] { PanicAlertFmt("a panic without a context"); });
  CHECK_EQ(without.signal, 0);
  const ChildResult with = RunInChild([] {
    PowerPC::CPUContext context(0);
    PanicAlertFmt("a panic with a context");
  });
  CHECK_EQ(with.signal, SIGABRT);
}

// The core a fallback child asks for
PowerPC::CoreType g_fallback_core;

// With no address space for a translating core's code space, a context runs the interpreter and
// says so (the cores abort in the common allocation code when a mapping fails)
void RunWithoutCodeSpace()
{
  // The pages in use now, plus room for a context and its 64 KiB of guest memory, but not for
  // DEFAULT_CODE_SIZE (64 MiB) of code space
  size_t pages = 0;
  if (FILE* statm = std::fopen("/proc/self/statm", "r"))
  {
    if (std::fscanf(statm, "%zu", &pages) != 1)
      pages = 0;
    std::fclose(statm);
  }
  if (pages == 0)
    std::abort();
  const rlim_t limit = rlim_t(pages) * size_t(sysconf(_SC_PAGESIZE)) + 16 * 1024 * 1024;
  const rlimit address_space = {limit, limit};
  if (setrlimit(RLIMIT_AS, &address_space) != 0)
    std::abort();

  // qemu-user ignores RLIMIT_AS, so the limit above would not stop the mapping. A code space that
  // no address space can hold fails the same way.
  rlimit applied;
  const bool honoured =
      getrlimit(RLIMIT_AS, &applied) == 0 && applied.rlim_cur == limit && applied.rlim_max == limit;

  g_core = g_fallback_core;
  Machine m(MEMORY_SIZE, CODE, honoured ? PowerPC::CPUContext::DEFAULT_CODE_SIZE : size_t(1) << 48);
  if (m.context.GetCoreType() != PowerPC::CoreType::Interpreter)
    std::abort();
  m.Run({li(3, 42)});
  if (s_failures != 0 || m.state.gpr[3] != 42)
    std::abort();
}

void TestCoreFallsBackWithoutCodeSpace()
{
  std::vector<PowerPC::CoreType> cores = {PowerPC::CoreType::CachedInterpreter};
#if defined(_M_ARM_64) || defined(_M_X86_64)
  cores.push_back(PowerPC::CoreType::JIT);
#endif
  for (const PowerPC::CoreType core : cores)
  {
    g_fallback_core = core;
    const ChildResult result = RunInChild(RunWithoutCodeSpace);
    CHECK_EQ(result.signal, 0);
    CHECK_EQ(result.output.find("running the interpreter") != std::string::npos, true);
  }
}

}  // namespace

int main()
{
  // A test that crashes the process must leave its name as the last line
  setvbuf(stdout, nullptr, _IOLBF, 0);
  // A context makes a panic alert fatal for the process, so this runs before any context exists.
  // It and the core selection do not depend on the core.
  const std::pair<const char*, void (*)()> once[] = {
      {"PanicAbortsWithContext", TestPanicAbortsWithContext},
      {"CoreSelection", TestCoreSelection},
      {"CoreFallsBackWithoutCodeSpace", TestCoreFallsBackWithoutCodeSpace},
  };
  for (const auto& [name, test] : once)
  {
    const int before = s_failures;
    test();
    std::printf("%s: %s\n", name, s_failures == before ? "ok" : "FAILED");
  }

  const std::pair<const char*, void (*)()> tests[] = {
      {"IntegerArithmetic", TestIntegerArithmetic},
      {"SummaryOverflowInCR", TestSummaryOverflowInCR},
      {"SummaryOverflowSetByInstructions", TestSummaryOverflowSetByInstructions},
      {"RotateWrappingMaskRecord", TestRotateWrappingMaskRecord},
      {"UnsignedDivideOverflow", TestUnsignedDivideOverflow},
      {"DivideByConstant", TestDivideByConstant},
      {"CarryAcrossDivide", TestCarryAcrossDivide},
      {"ConstantDividend", TestConstantDividend},
      {"MinusOneForms", TestMinusOneForms},
      {"NegOverflowMergedBranch", TestNegOverflowMergedBranch},
      {"BigEndianMemory", TestBigEndianMemory},
      {"Branches", TestBranches},
      {"SystemCall", TestSystemCall},
      {"SystemCallLevel", TestSystemCallLevel},
      {"SystemCallState", TestSystemCallState},
      {"Interrupt", TestInterrupt},
      {"InterruptLatency", TestInterruptLatency},
      {"InterruptBeforeRun", TestInterruptBeforeRun},
      {"UnknownInstruction", TestUnknownInstruction},
      {"PrivilegedInstructions", TestPrivilegedInstructions},
      {"Trap", TestTrap},
      {"UserSPRs", TestUserSPRs},
      {"Reservation", TestReservation},
      {"ReservationThreads", TestReservationThreads},
      {"Dcbz", TestDcbz},
      {"IsyncAcquire", TestIsyncAcquire},
      {"FloatingPoint", TestFloatingPoint},
      {"SquareRoot", TestSquareRoot},
      {"FloatCompareReplacesFpcc", TestFloatCompareReplacesFpcc},
      {"FprfAfterArithmetic", TestFprfAfterArithmetic},
      {"SingleMultiplyNaNInFrC", TestSingleMultiplyNaNInFrC},
      {"RoundingModes", TestRoundingModes},
      {"FrspOverflowUnderflow", TestFrspOverflowUnderflow},
      {"NonIeeeDenormalInputs", TestNonIeeeDenormalInputs},
      {"ArithOverflowUnderflow", TestArithOverflowUnderflow},
      {"InexactLeavesFlagsAlone", TestInexactLeavesFlagsAlone},
      {"HostFault", TestHostFault},
      {"SlowPathAccess", TestSlowPathAccess},
      {"DsiInBlock", TestDsiInBlock},
      {"StoreToPcIsDsi", TestStoreToPcIsDsi},
      {"EffectiveAddressWrap", TestEffectiveAddressWrap},
      {"TopOfMemoryStraddle", TestTopOfMemoryStraddle},
      {"DcbzFault", TestDcbzFault},
      {"DcbzBounds", TestDcbzBounds},
      {"InvalidUpdateForms", TestInvalidUpdateForms},
      {"FaultOutsideGuest", TestFaultOutsideGuest},
      {"NestedRun", TestNestedRun},
      {"NestedSharedBlock", TestNestedSharedBlock},
      {"NestedRunStack", TestNestedRunStack},
      {"TinyCodeSpace", TestTinyCodeSpace},
#ifdef _M_ARM_64
      {"FullCodeRegion", TestFullCodeRegion},
      {"FarCodeRegionBudget", TestFarCodeRegionBudget},
#endif
      {"SignalStack", TestSignalStack},
      {"ClearCacheInNestedRun", TestClearCacheInNestedRun},
      {"FaultAfterNestedRun", TestFaultAfterNestedRun},
      {"InstructionBudget", TestInstructionBudget},
      {"BudgetCount", TestBudgetCount},
      {"RetryBudget", TestRetryBudget},
      {"NestedBudget", TestNestedBudget},
      {"CPUContext", TestCPUContext},
      {"DispatchPointersAfterStateCopy", TestDispatchPointersAfterStateCopy},
      {"TimeBaseInBlock", TestTimeBaseInBlock},
      {"CollidingBlocks", TestCollidingBlocks},
      {"TopOfAddressSpace", TestTopOfAddressSpace},
      {"IndirectCacheInvalidate", TestIndirectCacheInvalidate},
      {"IndirectCacheIcbiLoop", TestIndirectCacheIcbiLoop},
      {"IndirectCachePolymorphic", TestIndirectCachePolymorphic},
      {"IndirectCacheMegamorphic", TestIndirectCacheMegamorphic},
      {"IndirectCacheMostlyOneTarget", TestIndirectCacheMostlyOneTarget},
      {"IndirectCacheInvalidatedNotMegamorphic", TestIndirectCacheInvalidatedNotMegamorphic},
      {"IndirectCacheReturnsElsewhere", TestIndirectCacheReturnsElsewhere},
      {"IndirectCacheNested", TestIndirectCacheNested},
      {"IndirectCacheClear", TestIndirectCacheClear},
      {"IndirectCacheCrossThread", TestIndirectCacheCrossThread},
      {"IndirectCacheMissWithPending", TestIndirectCacheMissWithPendingInvalidation},
      {"Icbi", TestIcbi},
      {"IcbiSelf", TestIcbiSelf},
      {"HostInvalidateCode", TestHostInvalidateCode},
      {"RemappedCode", TestRemappedCode},
      {"CrossThreadRewrite", TestCrossThreadRewrite},
      {"ContextsComeAndGo", TestContextsComeAndGo},
      {"ForkInvalidate", TestForkInvalidate},
      {"InvalidationOverflow", TestInvalidationOverflow},
      {"LinkedIsyncDrain", TestLinkedIsyncDrain},
      {"VerifiedCode", TestVerifiedCode},
      {"VerifyEveryWord", TestVerifyEveryWord},
      {"ColdStart", TestColdStart},
      {"ColdLoop", TestColdLoop},
      {"ColdForgets", TestColdForgets},
      {"InterpretedHitsLimit", TestInterpretedHitsLimit},
      {"ColdOverCapacity", TestColdOverCapacity},
      {"UnverifiedCode", TestUnverifiedCode},
      {"UnmappedCode", TestUnmappedCode},
      {"VerifyRaceBudget", TestVerifyRaceBudget},
      {"VerifyMismatchCharge", TestVerifyMismatchCharge},
  };
  // The JIT runs twice: translating at once, which the tests of the translated code need, and
  // interpreting the first entries of every start, as it does by default
  struct CoreRun
  {
    PowerPC::CoreType core;
    const char* name;
    u32 interpreted_hits;
  };
  const CoreRun cores[] = {
      {PowerPC::CoreType::Interpreter, "interpreter", 0},
      {PowerPC::CoreType::CachedInterpreter, "cached", 0},
#if defined(_M_ARM_64) || defined(_M_X86_64)
      {PowerPC::CoreType::JIT, "jit", 0},
      {PowerPC::CoreType::JIT, "jit-cold", JitBase::DEFAULT_INTERPRETED_HITS},
#endif
  };
  for (const auto& [core, core_name, interpreted_hits] : cores)
  {
    g_core = core;
    g_interpreted_hits = interpreted_hits;
    CHECK_EQ(PowerPC::CPUContext::SetDefaultInterpretedHits(interpreted_hits), true);
    for (const auto& [name, test] : tests)
    {
      const int before = s_failures;
      // The name goes out first, so that a crash leaves it as the last line
      std::printf("%s %s: ", core_name, name);
      std::fflush(stdout);
      test();
      std::printf("%s\n", s_failures == before ? "ok" : "FAILED");
    }
  }
  return s_failures == 0 ? 0 : 1;
}
