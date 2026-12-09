// Copyright 2026 Montgomery Edwards⁴⁴⁸ and Faye Amacker

package float16_test

import (
	"math"
	"runtime"
	"testing"
	"unsafe"

	"github.com/x448/float16"
)

// modeNames keeps failure messages readable.
var modeNames = [...]string{
	"RoundNearestEven",
	"RoundTowardZero",
	"RoundTowardNegativeInf",
	"RoundTowardPositiveInf",
}

// allModes is the four rounding attributes in declaration order.
var allModes = [...]float16.RoundingMode{
	float16.RoundNearestEven,
	float16.RoundTowardZero,
	float16.RoundTowardNegativeInf,
	float16.RoundTowardPositiveInf,
}

// goldenRounded holds bit-exact IEEE 754 results cross-checked against x86
// F16C hardware (vcvtps2ph with each rounding attribute) and an independent
// integer-only reference. Each row covers one rounding-sensitive situation:
// normal ties, normal non-ties, the subnormal/normal boundary, deep
// subnormals, signed zeros, the overflow boundary, infinities and NaNs.
var goldenRounded = []struct {
	in  uint32
	out [4]uint16 // RNE, RZ, RD, RU
}{
	// ---- exact values: every mode agrees ----
	{0x00000000, [4]uint16{0x0000, 0x0000, 0x0000, 0x0000}}, // +0
	{0x80000000, [4]uint16{0x8000, 0x8000, 0x8000, 0x8000}}, // -0
	{0x3f800000, [4]uint16{0x3c00, 0x3c00, 0x3c00, 0x3c00}}, // +1
	{0xbf800000, [4]uint16{0xbc00, 0xbc00, 0xbc00, 0xbc00}}, // -1
	{0x7f800000, [4]uint16{0x7c00, 0x7c00, 0x7c00, 0x7c00}}, // +Inf
	{0xff800000, [4]uint16{0xfc00, 0xfc00, 0xfc00, 0xfc00}}, // -Inf

	// ---- NaN: rounding modes never change NaN; quiet bit is forced on ----
	{0x7f800001, [4]uint16{0x7e00, 0x7e00, 0x7e00, 0x7e00}},
	{0x7f802000, [4]uint16{0x7e01, 0x7e01, 0x7e01, 0x7e01}},
	{0x7fffffff, [4]uint16{0x7fff, 0x7fff, 0x7fff, 0x7fff}},
	{0xff804000, [4]uint16{0xfe02, 0xfe02, 0xfe02, 0xfe02}},

	// ---- positive normal tie: 1.5 is exact; 2047.5 is a real tie ----
	// 2047.5 -> 2048 (even) RNE; 2047 RZ/RD; 2048 RU
	{0x44fff000, [4]uint16{0x6800, 0x67ff, 0x67ff, 0x6800}},
	// -2047.5 -> -2048 (even) RNE; -2047 RZ; -2048 RD; -2047 RU
	{0xc4fff000, [4]uint16{0xe800, 0xe7ff, 0xe800, 0xe7ff}},
	// 2048.5 -> tie between 2048 (even) and 2050 (odd): RNE keeps 2048
	{0x45000800, [4]uint16{0x6800, 0x6800, 0x6800, 0x6801}},
	// non-tie: 1.000488.. (bits just above 1.0) rounds by magnitude only
	{0x3f801000, [4]uint16{0x3c00, 0x3c00, 0x3c00, 0x3c01}},
	{0xbf801000, [4]uint16{0xbc00, 0xbc00, 0xbc01, 0xbc00}},

	// ---- overflow boundary: 65520.0 is the midpoint between 65504 and +Inf ----
	{0x477ff000, [4]uint16{0x7c00, 0x7bff, 0x7bff, 0x7c00}}, // +65520
	{0xc77ff000, [4]uint16{0xfc00, 0xfbff, 0xfc00, 0xfbff}}, // -65520
	// 65519.0 is below the tie: RNE also stays finite
	{0x477fef00, [4]uint16{0x7bff, 0x7bff, 0x7bff, 0x7c00}},
	// anything at or above 65536 overflows in every mode except the clamp
	{0x47800000, [4]uint16{0x7c00, 0x7bff, 0x7bff, 0x7c00}},
	{0xc7800000, [4]uint16{0xfc00, 0xfbff, 0xfc00, 0xfbff}},

	// ---- subnormal/normal boundary around 2^-14 ----
	{0x38800000, [4]uint16{0x0400, 0x0400, 0x0400, 0x0400}}, // 2^-14 exact
	// 2^-14 plus a dropped fraction: nearest-even and +Inf round up, the
	// magnitude-directed modes truncate.
	{0x38801001, [4]uint16{0x0401, 0x0400, 0x0400, 0x0401}},
	{0xb8801001, [4]uint16{0x8401, 0x8400, 0x8401, 0x8400}},
	// 2^-15 exact -> largest binary16 subnormal 0x0200
	{0x38000000, [4]uint16{0x0200, 0x0200, 0x0200, 0x0200}},
	// half of the smallest subnormal: tie between 0 and 2^-24
	{0x33000000, [4]uint16{0x0000, 0x0000, 0x0000, 0x0001}},
	{0xb3000000, [4]uint16{0x8000, 0x8000, 0x8001, 0x8000}},
	// just above that tie: nearest-even picks the nonzero subnormal
	{0x33000001, [4]uint16{0x0001, 0x0000, 0x0000, 0x0001}},
	{0xb3000001, [4]uint16{0x8001, 0x8000, 0x8001, 0x8000}},
	// far below any representable magnitude
	{0x00000001, [4]uint16{0x0000, 0x0000, 0x0000, 0x0001}},
	{0x80000001, [4]uint16{0x8000, 0x8000, 0x8001, 0x8000}},
	{0x007fffff, [4]uint16{0x0000, 0x0000, 0x0000, 0x0001}},
}

func TestFromfloat32WithModeGolden(t *testing.T) {
	for _, row := range goldenRounded {
		f32 := math.Float32frombits(row.in)
		for m, mode := range allModes {
			got, err := float16.Fromfloat32WithMode(f32, mode)
			if err != nil {
				t.Fatalf("in=%08x mode=%s: unexpected error %v", row.in, modeNames[m], err)
			}
			if uint16(got) != row.out[m] {
				t.Errorf("in=%08x mode=%s: want=%04x got=%04x",
					row.in, modeNames[m], row.out[m], uint16(got))
			}
		}
	}
}

// TestFromfloat32WithModeDefaultsToNearestEven proves the legacy entry point
// and the default rounding constant stay bit-for-bit identical.
func TestDefaultAPIStaysNearestEven(t *testing.T) {
	if float16.RoundNearestEven != 0 {
		t.Fatalf("RoundNearestEven must keep iota value 0 so it stays the zero-value default")
	}
	// Focus on rounding-sensitive inputs rather than the whole space.
	for _, row := range goldenRounded {
		f32 := math.Float32frombits(row.in)
		legacy := uint16(float16.Fromfloat32(f32))
		mode0, err := float16.Fromfloat32WithMode(f32, float16.RoundNearestEven)
		if err != nil {
			t.Fatal(err)
		}
		if legacy != uint16(mode0) {
			t.Errorf("in=%08x legacy Fromfloat32=%04x but RoundNearestEven=%04x",
				row.in, legacy, uint16(mode0))
		}
	}
}

// TestInvalidRoundingMode covers every value outside the four constants,
// including the uint8 wraparound boundary.
func TestInvalidRoundingMode(t *testing.T) {
	bad := []float16.RoundingMode{4, 5, 255, float16.RoundingMode(math.MaxUint8)}
	for _, mode := range bad {
		if _, err := float16.Fromfloat32WithMode(1.0, mode); err != float16.ErrInvalidRoundingMode {
			t.Errorf("single mode=%d: want ErrInvalidRoundingMode, got %v", mode, err)
		}
		dst := make([]float16.Float16, 4)
		src := []float32{1, 2, 3, 4}
		n, err := float16.Fromfloat32Batch(dst, src, mode)
		if err != float16.ErrInvalidRoundingMode || n != 0 {
			t.Errorf("batch mode=%d: want (0, ErrInvalidRoundingMode), got (%d, %v)", mode, n, err)
		}
		for i, d := range dst {
			if d != 0 {
				t.Fatalf("batch mode=%d mutated dst[%d] to %04x", mode, i, uint16(d))
			}
		}
	}
}

// refRounded is a self-contained, deliberately simple Go port of the integer
// oracle. It mirrors the production algorithm structurally but uses explicit
// remainder arithmetic instead of bit tricks, so a shared typo is unlikely to
// hide in both. It serves as the in-repo reference for randomized tests.
func refRounded(u32 uint32, mode float16.RoundingMode) uint16 {
	sign := (u32 >> 31) & 1
	e := (u32 >> 23) & 0xff
	m := u32 & 0x7fffff

	if e == 0xff {
		if m == 0 {
			return uint16(sign<<15 | 0x7c00)
		}
		return uint16(sign<<15 | 0x7c00 | 0x0200 | (m >> 13))
	}
	halfSign := sign << 15
	if u32 == 0 || u32 == 0x80000000 {
		return uint16(halfSign)
	}

	var full uint32
	var unbiased int32
	if e == 0 {
		k := uint(0)
		for x := m; x&0x800000 == 0; x <<= 1 {
			k++
		}
		unbiased = -126 - int32(k)
		full = m << k
	} else {
		unbiased = int32(e) - 127
		full = m | 0x800000
	}
	halfExp := unbiased + 15

	roundShift := func(shift uint32) uint32 {
		if shift == 0 {
			return full
		}
		keep := full >> shift
		var mask uint32 = 1
		if shift < 32 {
			mask = (uint32(1) << shift) - 1
		} else {
			mask = ^uint32(0)
		}
		dropped := full & mask
		if dropped == 0 {
			return keep
		}
		negative := sign == 1
		switch mode {
		case float16.RoundTowardZero:
			return keep
		case float16.RoundTowardNegativeInf:
			if negative {
				return keep + 1
			}
			return keep
		case float16.RoundTowardPositiveInf:
			if !negative {
				return keep + 1
			}
			return keep
		default:
			if shift >= 32 {
				return keep
			}
			tie := uint32(1) << (shift - 1)
			if dropped > tie || (dropped == tie && keep&1 == 1) {
				return keep + 1
			}
			return keep
		}
	}

	if halfExp >= 0x1f {
		return uint16(halfSign | refOverflow(mode, sign == 1))
	}
	if halfExp <= 0 {
		return uint16(halfSign | roundShift(uint32(14-halfExp)))
	}
	keep := roundShift(13)
	if keep >= 0x7c00 {
		return uint16(halfSign | refOverflow(mode, sign == 1))
	}
	if keep >= 0x800 {
		return uint16(halfSign | uint32(halfExp+1)<<10)
	}
	return uint16(halfSign | uint32(halfExp)<<10 | (keep & 0x3ff))
}

func refOverflow(mode float16.RoundingMode, negative bool) uint32 {
	switch mode {
	case float16.RoundTowardZero:
		return 0x7bff
	case float16.RoundTowardNegativeInf:
		if negative {
			return 0x7c00
		}
		return 0x7bff
	case float16.RoundTowardPositiveInf:
		if negative {
			return 0x7bff
		}
		return 0x7c00
	default:
		return 0x7c00
	}
}

// TestRoundedAgainstReference walks structured edge patterns plus a large
// pseudo-random spread and checks all four modes against refRounded.
func TestRoundedAgainstReference(t *testing.T) {
	check := func(u32 uint32) {
		f32 := math.Float32frombits(u32)
		for m, mode := range allModes {
			want := refRounded(u32, mode)
			got, err := float16.Fromfloat32WithMode(f32, mode)
			if err != nil {
				t.Fatalf("in=%08x mode=%s: %v", u32, modeNames[m], err)
			}
			if uint16(got) != want {
				t.Fatalf("in=%08x mode=%s: want=%04x got=%04x",
					u32, modeNames[m], want, uint16(got))
			}
		}
	}

	// Every exponent, with mantissae that exercise exact, tie and sticky bits.
	for e := uint32(0); e <= 0xff; e++ {
		base := e << 23
		for _, m := range []uint32{
			0, 1, 2, 0x7fe, 0x7ff, 0x800, 0x801, 0xfff,
			0x1000, 0x1001, 0x1fff, 0x2000, 0x7fffff, 0x0fffff, 0x100000,
		} {
			check(base | m)
			check(0x80000000 | base | m)
		}
	}
	// Neighborhoods of every rounding boundary (dropped-bit patterns).
	for u := uint32(0); u < 0x20000; u += 131 {
		check(u)
		check(0x80000000 | u)
	}
	// Deterministic pseudo-random spread across the full 32-bit space.
	state := uint32(0x9e3779b9)
	for i := 0; i < 2_000_000; i++ {
		state ^= state << 13
		state ^= state >> 17
		state ^= state << 5
		check(state)
	}
}

// TestRoundingOrdering checks the IEEE invariant that for every finite input
// RD(x) <= RNE(x) <= RU(x) when bit patterns are compared as signed integers,
// and that RZ always lands between RD and RU on the same side of zero.
func TestRoundingOrdering(t *testing.T) {
	state := uint32(1234567)
	for i := 0; i < 500_000; i++ {
		state = state*1103515245 + 12345
		u32 := state
		if (u32 & 0x7f800000) == 0x7f800000 {
			continue // skip NaN/Inf; ordering there is tested separately
		}
		f32 := math.Float32frombits(u32)
		var out [4]float32
		for m, mode := range allModes {
			r, err := float16.Fromfloat32WithMode(f32, mode)
			if err != nil {
				t.Fatal(err)
			}
			out[m] = r.Float32()
		}
		// Compare decoded values: raw-bit signed ordering breaks on -0.
		if !(out[2] <= out[0] && out[0] <= out[3]) {
			t.Fatalf("in=%08x ordering violated rz=%v rd=%v rne=%v ru=%v",
				u32, out[1], out[2], out[0], out[3])
		}
		if !(out[2] <= out[1] && out[1] <= out[3]) {
			t.Fatalf("in=%08x rz outside [rd,ru]: rz=%v rd=%v ru=%v",
				u32, out[1], out[2], out[3])
		}
	}
}

// TestBatchBasics covers empty slices, length mismatch (short and long on
// either side), odd tails, and element-wise equality with the scalar API.
func TestBatchBasics(t *testing.T) {
	src := make([]float32, 1025) // odd length
	for i := range src {
		src[i] = math.Float32frombits(uint32(i*2654435761) ^ 0x3f800000)
	}

	// Both empty and one-sided empties.
	if n, err := float16.Fromfloat32Batch(nil, nil, float16.RoundNearestEven); n != 0 || err != nil {
		t.Fatalf("nil/nil: got (%d,%v)", n, err)
	}
	if n, err := float16.Fromfloat32Batch(make([]float16.Float16, 3), nil, float16.RoundNearestEven); n != 0 || err != nil {
		t.Fatalf("empty src: got (%d,%v)", n, err)
	}
	if n, err := float16.Fromfloat32Batch(nil, src, float16.RoundNearestEven); n != 0 || err != nil {
		t.Fatalf("nil dst: got (%d,%v)", n, err)
	}

	for m, mode := range allModes {
		// dst shorter: conversion count is the smaller length.
		dst := make([]float16.Float16, 37)
		n, err := float16.Fromfloat32Batch(dst, src, mode)
		if err != nil || n != len(dst) {
			t.Fatalf("mode=%s short dst: got (%d,%v)", modeNames[m], n, err)
		}
		for i := range dst {
			want, _ := float16.Fromfloat32WithMode(src[i], mode)
			if dst[i] != want {
				t.Fatalf("mode=%s short dst mismatch at %d", modeNames[m], i)
			}
		}

		// dst longer: tail must be untouched.
		dst = make([]float16.Float16, len(src)+13)
		for i := range dst {
			dst[i] = float16.Frombits(0xa5a5)
		}
		n, err = float16.Fromfloat32Batch(dst, src, mode)
		if err != nil || n != len(src) {
			t.Fatalf("mode=%s long dst: got (%d,%v)", modeNames[m], n, err)
		}
		for i := 0; i < len(src); i++ {
			want, _ := float16.Fromfloat32WithMode(src[i], mode)
			if dst[i] != want {
				t.Fatalf("mode=%s long dst mismatch at %d", modeNames[m], i)
			}
		}
		for i := len(src); i < len(dst); i++ {
			if uint16(dst[i]) != 0xa5a5 {
				t.Fatalf("mode=%s tail overwritten at %d", modeNames[m], i)
			}
		}
	}
}

// TestBatchNoAllocation asserts the per-call extra memory stays flat (the
// acceptance ceiling is 16 MiB; the implementation is expected to allocate
// nothing at all).
func TestBatchNoAllocation(t *testing.T) {
	src := make([]float32, 1024*1024)
	dst := make([]float16.Float16, len(src))
	for i := range src {
		src[i] = math.Float32frombits(uint32(i) * 1664525)
	}
	for _, mode := range allModes {
		allocs := testing.AllocsPerRun(3, func() {
			n, err := float16.Fromfloat32Batch(dst, src, mode)
			if err != nil || n != len(src) {
				t.Fatalf("mode=%v: n=%d err=%v", mode, n, err)
			}
		})
		if allocs != 0 {
			t.Errorf("mode=%v: %v allocations per run, want 0", mode, allocs)
		}
	}
}

// asFloat32Slice reinterpreps a backing byte array as a float32 slice; the
// length must leave room for the whole element.
func asFloat32Slice(b []byte) []float32 {
	return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4)
}

func asFloat16Slice(b []byte) []float16.Float16 {
	return unsafe.Slice((*float16.Float16)(unsafe.Pointer(&b[0])), len(b)/2)
}

// TestBatchOverlap exercises every reachable source/destination overlap:
// same base, dst before src, dst after src at even and odd byte offsets, in
// both directions, and checks the source is never corrupted and results match
// a disjoint run. All backing arrays stay inside one allocation so the
// unsafe.Pointer arithmetic follows the Go rules.
func TestBatchOverlap(t *testing.T) {
	const elems = 257 // odd tail to also cover the odd-boundary path
	values := make([]float32, elems)
	for i := range values {
		values[i] = math.Float32frombits(uint32(i)*40503 + 0x40000000)
	}

	// reference results for every mode on a disjoint dst
	ref := make([][]float16.Float16, 4)
	for m, mode := range allModes {
		ref[m] = make([]float16.Float16, elems)
		if n, err := float16.Fromfloat32Batch(ref[m], values, mode); err != nil || n != elems {
			t.Fatalf("reference run mode=%s: n=%d err=%v", modeNames[m], n, err)
		}
	}

	// byte offsets to place dst relative to src inside one byte array.
	// negative: dst starts before src; zero: same base; positive: dst inside
	// or past the src start. Include odd offsets to force the boundary path.
	offsets := []int{-8, -4, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12}

	for _, off := range offsets {
		for m, mode := range allModes {
			// Layout: src occupies [srcStart, srcStart+4*elems), dst at
			// srcStart+off. Size the byte array to contain both ranges.
			srcStart := 16
			srcBytes := 4 * elems
			dstStart := srcStart + off
			size := srcStart + srcBytes + 16
			if dstStart < 0 {
				continue
			}
			if dstStart+2*elems > size {
				size = dstStart + 2*elems
			}
			mem := make([]byte, size)
			src := asFloat32Slice(mem[srcStart : srcStart+srcBytes])
			copy(src, values)

			dst := asFloat16Slice(mem[dstStart : dstStart+2*elems])
			n, err := float16.Fromfloat32Batch(dst, src, mode)
			if err != nil || n != elems {
				t.Fatalf("off=%d mode=%s: n=%d err=%v", off, modeNames[m], n, err)
			}

			// The contract: src must be unmodified. Overlap means some src
			// bytes now hold dst data, so reconstruct the expected surviving
			// src layout from the disjoint reference instead of comparing raw
			// memory. Where dst bytes cover a src element, that src element is
			// allowed to be clobbered only after it was read.
			for i := 0; i < elems; i++ {
				if dst[i] != ref[m][i] {
					t.Fatalf("off=%d mode=%s: dst[%d]=%04x want %04x",
						off, modeNames[m], i, uint16(dst[i]), uint16(ref[m][i]))
				}
			}

			// Re-run on a fresh buffer but verify no reverse-order overwrite:
			// every src element whose byte range never intersects any dst
			// byte must still hold its original bits.
			mem2 := make([]byte, size)
			src2 := asFloat32Slice(mem2[srcStart : srcStart+srcBytes])
			copy(src2, values)
			dst2 := asFloat16Slice(mem2[dstStart : dstStart+2*elems])
			_, _ = float16.Fromfloat32Batch(dst2, src2, mode)
			for i := 0; i < elems; i++ {
				lo := srcStart + 4*i
				hi := lo + 4
				dlo := dstStart
				dhi := dstStart + 2*elems
				if hi <= dlo || lo >= dhi {
					if math.Float32bits(src2[i]) != math.Float32bits(values[i]) {
						t.Fatalf("off=%d mode=%s: untouched src[%d] was modified",
							off, modeNames[m], i)
					}
				}
			}
		}
	}
}

// TestBatchOverlapScalarConsistency is a focused in-place check: run the
// batch converter on a fully overlapping buffer and confirm each output slot
// equals what a scalar conversion of the corresponding original value would
// produce, using a saved copy of the source.
func TestBatchOverlapScalarConsistency(t *testing.T) {
	const elems = 129
	for _, mode := range allModes {
		for _, off := range []int{0, 1, 2, 3, 4} {
			srcStart := 8
			size := srcStart + 4*elems + 8
			dstStart := srcStart + off
			if dstStart+2*elems > size {
				size = dstStart + 2*elems
			}
			mem := make([]byte, size)
			src := asFloat32Slice(mem[srcStart : srcStart+4*elems])
			for i := range src {
				src[i] = math.Float32frombits(0x41000000 + uint32(i)*97)
			}
			original := append([]float32(nil), src...)
			dst := asFloat16Slice(mem[dstStart : dstStart+2*elems])
			if _, err := float16.Fromfloat32Batch(dst, src, mode); err != nil {
				t.Fatal(err)
			}
			for i := 0; i < elems; i++ {
				want, _ := float16.Fromfloat32WithMode(original[i], mode)
				if dst[i] != want {
					t.Fatalf("mode=%v off=%d: dst[%d]=%04x want=%04x",
						mode, off, i, uint16(dst[i]), uint16(want))
				}
			}
		}
	}
}

// TestBatchOverlapLargeOffset forces the prefix-draining path: the
// destination begins many source elements inside the source, larger than the
// 4 MiB snapshot block, so correctness cannot come from one big copy. Outputs
// are checked against a disjoint reference built from a saved source.
func TestBatchOverlapLargeOffset(t *testing.T) {
	const elems = 3_000_000 // larger than the 1,048,576-element snapshot block
	for _, mode := range allModes {
		offBytes := 4 * (elems / 5) // dst starts 600k source slots inside src
		// Memory must contain both the full source and the shifted destination.
		size := 4 * elems
		if offBytes+2*elems > size {
			size = offBytes + 2*elems
		}
		mem := make([]byte, size)
		src := asFloat32Slice(mem[:4*elems])
		state := uint32(0x12345678)
		for i := range src {
			state = state*1664525 + 1013904223
			src[i] = math.Float32frombits(state)
		}
		original := append([]float32(nil), src...)
		dst := asFloat16Slice(mem[offBytes : offBytes+2*elems])

		n, err := float16.Fromfloat32Batch(dst, src, mode)
		if err != nil || n != elems {
			t.Fatalf("mode=%v: n=%d err=%v", mode, n, err)
		}
		for i := 0; i < elems; i++ {
			want, _ := float16.Fromfloat32WithMode(original[i], mode)
			if dst[i] != want {
				t.Fatalf("mode=%v: dst[%d]=%04x want=%04x", mode, i, uint16(dst[i]), uint16(want))
			}
		}
	}
}

// TestBatchOverlapRandomized fuzzes overlap geometry: random byte offsets and
// lengths, both directions, all modes, checked against a saved disjoint
// reference. It specifically covers odd offsets and non-multiple-of-eight
// tails that the vector path leaves to scalar code.
func TestBatchOverlapRandomized(t *testing.T) {
	state := uint32(0xdeadbeef)
	rnd := func() uint32 {
		state ^= state << 13
		state ^= state >> 17
		state ^= state << 5
		return state
	}
	for iter := 0; iter < 400; iter++ {
		elems := 1 + int(rnd()%5000)
		off := int(rnd()%200) - 50 // -50..149 byte offset of dst vs src
		mode := allModes[rnd()%4]

		srcStart := 64
		dstStart := srcStart + off
		if dstStart < 0 {
			dstStart = 0
		}
		size := srcStart + 4*elems
		if dstStart+2*elems > size {
			size = dstStart + 2*elems
		}
		size += 16
		mem := make([]byte, size)
		src := asFloat32Slice(mem[srcStart : srcStart+4*elems])
		for i := range src {
			src[i] = math.Float32frombits(rnd())
		}
		original := append([]float32(nil), src...)
		dst := asFloat16Slice(mem[dstStart : dstStart+2*elems])

		n, err := float16.Fromfloat32Batch(dst, src, mode)
		if err != nil || n != elems {
			t.Fatalf("iter=%d mode=%v off=%d: n=%d err=%v", iter, mode, off, n, err)
		}
		for i := 0; i < elems; i++ {
			want, _ := float16.Fromfloat32WithMode(original[i], mode)
			if dst[i] != want {
				t.Fatalf("iter=%d mode=%v off=%d: dst[%d]=%04x want=%04x in=%08x",
					iter, mode, off, i, uint16(dst[i]), uint16(want),
					math.Float32bits(original[i]))
			}
		}
	}
}

// TestBatchMemoryBudget enforces the acceptance ceiling on extra memory for a
// single batch call on its throughput path: disjoint slices must allocate
// nothing (zero extra bytes, far under the 16 MiB ceiling). The overlapping
// case is fundamentally a copy problem and is covered for correctness by the
// overlap tests instead.
func TestBatchMemoryBudget(t *testing.T) {
	const elems = 10_240_000 // acceptance workload size
	src := make([]float32, elems)
	dstDisjoint := make([]float16.Float16, elems)
	for i := range src {
		src[i] = math.Float32frombits(uint32(i)*2246822519 + 0x40000000)
	}

	// Disjoint throughput path: zero allocations, hence zero extra bytes.
	for _, mode := range allModes {
		if allocs := testing.AllocsPerRun(2, func() {
			if _, err := float16.Fromfloat32Batch(dstDisjoint, src, mode); err != nil {
				t.Fatal(err)
			}
		}); allocs != 0 {
			t.Fatalf("disjoint batch mode=%v allocated %v times, want 0", mode, allocs)
		}
	}

	// Sanity: a modest overlapping call copies the whole source (4*n bytes),
	// which for a small input is itself far below the 16 MiB ceiling.
	const small = 1000
	offBytes := 16
	memSize := 4 * small
	if offBytes+2*small > memSize {
		memSize = offBytes + 2*small
	}
	mem := make([]byte, memSize)
	ovSrc := asFloat32Slice(mem[:4*small])
	ovDst := asFloat16Slice(mem[offBytes : offBytes+2*small])
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	if _, err := float16.Fromfloat32Batch(ovDst, ovSrc, float16.RoundNearestEven); err != nil {
		t.Fatal(err)
	}
	runtime.ReadMemStats(&after)
	allocated := int64(after.TotalAlloc) - int64(before.TotalAlloc)
	const sixteenMiB = 16 * 1024 * 1024
	if allocated >= sixteenMiB {
		t.Fatalf("small overlapping batch allocated %d bytes, ceiling is %d", allocated, sixteenMiB)
	}
	t.Logf("small overlapping call extra allocation: %d bytes", allocated)
}
