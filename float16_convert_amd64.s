// Copyright 2019 Montgomery Edwards⁴⁴⁸ and Faye Amacker

//go:build amd64

#include "textflag.h"

// func convertNaN32sSSE(dst *Float16, src *float32, n int)
//
// convertNaN32sSSE converts n float32 NaNs (n is a multiple of 4) to
// binary16 using the same rules as FromNaN32ps, without validating that
// the elements are NaNs. Only SSE2 instructions are used.
TEXT ·convertNaN32sSSE(SB), NOSPLIT|NOFRAME, $0-24
	MOVQ  dst+0(FP), DI
	MOVQ  src+8(FP), SI
	MOVQ  n+16(FP), CX
	SHRQ  $2, CX // groups of 4
	JZ    ret

	MOVOU maskCoef<>(SB), X8  // 0x000003ff x4
	MOVOU maskSgn<>(SB), X9   // 0x00008000 x4
	MOVOU const7c00<>(SB), X10 // 0x00007c00 x4
	MOVOU const0400<>(SB), X11 // 0x00000400 x4

loop:
	MOVOU (SI), X0
	MOVOA X0, X1
	PSRLL $13, X1
	PAND  X8, X1  // low = coef >> 13
	MOVOA X0, X2
	PSRLL $16, X2
	PAND  X9, X2  // sign bits
	POR   X1, X2
	POR   X10, X2 // v = sign | 0x7c00 | low

	// If a lane's payload became 0 (result would be infinity), set the
	// lowest payload bit to keep it a NaN, same as FromNaN32ps.
	// 0x400 - low is in [1, 0x400] per lane, and its 0x400 bit is set
	// only where low == 0.
	MOVOA X11, X3
	PSUBL X1, X3  // 0x400 - low
	PAND  X11, X3
	PSRLL $10, X3
	POR   X3, X2  // v |= fix

	// Pack 4x uint32 (each <= 0xffff) to 4x uint16: sign-extend the low
	// 16 bits of each lane so PACKSSLW cannot saturate, then pack.
	PSLLL    $16, X2
	PSRAL    $16, X2
	PACKSSLW X2, X2
	MOVQ     X2, (DI)

	ADDQ $16, SI
	ADDQ $8, DI
	DECQ CX
	JNZ  loop

ret:
	RET

DATA maskCoef<>+0(SB)/4, $0x000003ff
DATA maskCoef<>+4(SB)/4, $0x000003ff
DATA maskCoef<>+8(SB)/4, $0x000003ff
DATA maskCoef<>+12(SB)/4, $0x000003ff
GLOBL maskCoef<>(SB), RODATA|NOPTR, $16

DATA maskSgn<>+0(SB)/4, $0x00008000
DATA maskSgn<>+4(SB)/4, $0x00008000
DATA maskSgn<>+8(SB)/4, $0x00008000
DATA maskSgn<>+12(SB)/4, $0x00008000
GLOBL maskSgn<>(SB), RODATA|NOPTR, $16

DATA const7c00<>+0(SB)/4, $0x00007c00
DATA const7c00<>+4(SB)/4, $0x00007c00
DATA const7c00<>+8(SB)/4, $0x00007c00
DATA const7c00<>+12(SB)/4, $0x00007c00
GLOBL const7c00<>(SB), RODATA|NOPTR, $16

DATA const0400<>+0(SB)/4, $0x00000400
DATA const0400<>+4(SB)/4, $0x00000400
DATA const0400<>+8(SB)/4, $0x00000400
DATA const0400<>+12(SB)/4, $0x00000400
GLOBL const0400<>(SB), RODATA|NOPTR, $16

// func allNaN32SSE(src *float32, n int) uint32
//
// allNaN32SSE returns 1 if all n float32 values (n is a multiple of 4)
// are IEEE 754 NaNs, 0 otherwise. Only SSE2 instructions are used.
TEXT ·allNaN32SSE(SB), NOSPLIT|NOFRAME, $0-20
	MOVQ  src+0(FP), SI
	MOVQ  n+8(FP), CX
	SHRQ  $2, CX // groups of 4
	JZ    ok

	MOVOU maskAbs<>(SB), X8   // 0x7fffffff x4
	MOVOU subConst<>(SB), X9  // 0x7f800001 x4
	PXOR  X10, X10            // bad accumulator

	// A float32 is a NaN iff (bits & 0x7fffffff) > 0x7f800000, i.e.
	// (bits & 0x7fffffff) - 0x7f800001 doesn't have the sign bit set.
loop2:
	MOVOU (SI), X0
	PAND  X8, X0
	PSUBL X9, X0
	POR   X0, X10
	ADDQ  $16, SI
	DECQ  CX
	JNZ   loop2

	MOVMSKPS X10, AX // sign bit of each lane
	TESTQ    AX, AX
	JNZ      bad

ok:
	MOVQ $1, AX
	MOVL AX, ret+16(FP)
	RET

bad:
	MOVQ $0, AX
	MOVL AX, ret+16(FP)
	RET

DATA maskAbs<>+0(SB)/4, $0x7fffffff
DATA maskAbs<>+4(SB)/4, $0x7fffffff
DATA maskAbs<>+8(SB)/4, $0x7fffffff
DATA maskAbs<>+12(SB)/4, $0x7fffffff
GLOBL maskAbs<>(SB), RODATA|NOPTR, $16

DATA subConst<>+0(SB)/4, $0x7f800001
DATA subConst<>+4(SB)/4, $0x7f800001
DATA subConst<>+8(SB)/4, $0x7f800001
DATA subConst<>+12(SB)/4, $0x7f800001
GLOBL subConst<>(SB), RODATA|NOPTR, $16
