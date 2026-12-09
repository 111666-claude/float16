// Copyright 2026 Montgomery Edwards⁴⁴⁸ and Faye Amacker

//go:build amd64

// F16C (IEEE half-precision conversion) fast paths for amd64. The four
// functions differ only in the immediate rounding attribute of VCVTPS2PH,
// which must be a compile-time constant, so one macro instantiates all four.

#include "textflag.h"

// f16cConv(imm, fn): convert full blocks of 8 float32 values to binary16.
// Arguments: src *float32, dst *uint16, n uintptr. Returns the number of
// elements converted (a multiple of 8); the Go caller handles the tail.
#define f16cConv(imm, fn) \
TEXT fn(SB), NOSPLIT, $0-32 \
	MOVQ src+0(FP), SI \
	MOVQ dst+8(FP), DI \
	MOVQ n+16(FP), DX \
	XORL AX, AX \
	CMPQ DX, $8 \
	JLT f16cDone \
f16cLoop: \
	VMOVDQU (SI), Y0 \
	VCVTPS2PH $imm, Y0, X1 \
	VMOVDQU X1, (DI) \
	ADDQ $32, SI \
	ADDQ $16, DI \
	ADDQ $8, AX \
	SUBQ $8, DX \
	CMPQ DX, $8 \
	JGE f16cLoop \
f16cDone: \
	VZEROUPPER \
	MOVQ AX, ret+24(FP) \
	RET

f16cConv(0x08, ·f16cConvertNE) // round to nearest, ties to even; suppress exceptions
f16cConv(0x0b, ·f16cConvertTZ) // toward zero
f16cConv(0x09, ·f16cConvertDN) // toward negative infinity
f16cConv(0x0a, ·f16cConvertUP) // toward positive infinity

// f16cSupported reports whether the CPU implements F16C and the OS enables
// the corresponding extended state (OSXSAVE). CPUID leaf 1, ECX bit 29 is
// F16C and bit 27 is OSXSAVE; F16C implies AVX, which needs OSXSAVE set.
TEXT ·f16cSupported(SB), NOSPLIT, $0-1
	MOVL $0, AX
	CPUID
	CMPL AX, $1
	JLT f16cNo
	MOVL $1, AX
	CPUID
	MOVL CX, AX
	SHRL $29, AX   // F16C -> bit 0
	ANDL $1, AX
	MOVL CX, BX
	SHRL $27, BX   // OSXSAVE -> bit 0
	ANDL $1, BX
	ANDL BX, AX
	MOVB AX, ret+0(FP)
	RET
f16cNo:
	MOVB $0, ret+0(FP)
	RET
