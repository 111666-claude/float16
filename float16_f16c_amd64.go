// Copyright 2026 Montgomery Edwards⁴⁴⁸ and Faye Amacker

//go:build amd64

package float16

import (
	"math"
	"unsafe"
)

// f16cAvailable records whether this CPU implements the F16C instruction set.
// It is fixed at process startup, so the batch hot path reads it branch-predictably.
var f16cAvailable = f16cSupported()

// The four assembly entry points process blocks of eight float32 values and
// return the number of elements actually converted (a multiple of eight).
func f16cConvertNE(src *float32, dst *uint16, n uintptr) uintptr
func f16cConvertTZ(src *float32, dst *uint16, n uintptr) uintptr
func f16cConvertDN(src *float32, dst *uint16, n uintptr) uintptr
func f16cConvertUP(src *float32, dst *uint16, n uintptr) uintptr

func f16cSupported() bool

// batchConvertFast converts len(src) == len(dst) values using F16C when the
// CPU supports it, falling back to the portable scalar routine otherwise.
// It reports whether the fast path ran. Any tail of fewer than eight values
// is handled scalar-side, so every element is converted exactly once.
func batchConvertFast(dst []Float16, src []float32, mode RoundingMode) bool {
	if !f16cAvailable || len(src) == 0 {
		return false
	}
	n := uintptr(len(src))
	sp := &src[0]
	dp := (*uint16)(unsafe.Pointer(&dst[0]))

	var done uintptr
	switch mode {
	case RoundNearestEven:
		done = f16cConvertNE(sp, dp, n)
	case RoundTowardZero:
		done = f16cConvertTZ(sp, dp, n)
	case RoundTowardNegativeInf:
		done = f16cConvertDN(sp, dp, n)
	case RoundTowardPositiveInf:
		done = f16cConvertUP(sp, dp, n)
	default:
		return false
	}

	for i := int(done); i < len(src); i++ {
		dst[i] = Float16(f32bitsToF16bitsRounded(math.Float32bits(src[i]), mode))
	}
	return true
}
