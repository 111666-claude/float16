// Copyright 2019 Montgomery Edwards⁴⁴⁸ and Faye Amacker

package float16

import (
	"math"
	"unsafe"
)

// isLittleEndian reports whether the platform is little-endian. It is
// detected at init time so the batch conversion can use word-at-a-time
// fast paths on little-endian platforms only.
var isLittleEndian = func() bool {
	var x uint16 = 1
	return *(*byte)(unsafe.Pointer(&x)) == 1
}()

// fromNaN32psToLE is the little-endian implementation of FromNaN32psTo.
// src is validated before anything is written to dst, so dst is never
// modified at or beyond the first invalid src element.
func fromNaN32psToLE(dst []Float16, src []float32) (int, error) {
	if !allNaN32(src) {
		i := indexNonNaN32(src)
		convertNaN32sLE(dst, src[:i])
		return i, ErrInvalidNaNValue
	}
	convertNaN32sLE(dst, src)
	return len(src), nil
}

// indexNonNaN32 returns the index of the first element of src that is not
// an IEEE 754 NaN. It is only called when allNaN32 returned false.
func indexNonNaN32(src []float32) int {
	for i, f := range src {
		if !isNaN32(f) {
			return i
		}
	}
	return -1 // unreachable: allNaN32 returned false
}

func isNaN32(f float32) bool {
	return math.Float32bits(f)&0x7fffffff > 0x7f800000
}

// allNaN32SWAR reports whether every element of src is an IEEE 754 NaN.
// A float32 is a NaN iff (bits & 0x7fffffff) > 0x7f800000, i.e.
// (bits & 0x7fffffff) - 0x7f800001 doesn't have the sign bit set.
// It is only called on little-endian platforms.
func allNaN32SWAR(src []float32) bool {
	if len(src) == 0 {
		return true
	}

	i := 0

	// Scan at most one head element so the remaining elements are aligned
	// to 8 bytes and can be read as uint64 pairs.
	if uintptr(unsafe.Pointer(&src[0]))&7 != 0 {
		if !isNaN32(src[0]) {
			return false
		}
		i = 1
	}

	// Scan two elements per iteration, one per uint32 lane (little-endian).
	// A borrow out of the low lane only happens when the low lane is not a
	// NaN, in which case the result is false regardless of what the borrow
	// does to the high lane.
	bad := uint64(0)
	if n := len(src) - i; n >= 2 {
		pairs := unsafe.Slice((*uint64)(unsafe.Pointer(&src[i])), n/2)
		for k := 0; k < len(pairs); k++ {
			t := pairs[k] & 0x7fffffff7fffffff
			bad |= t - 0x7f8000017f800001
			i += 2
		}
	}

	if i < len(src) && !isNaN32(src[i]) {
		return false
	}

	return bad&0x8000000080000000 == 0
}

// convertNaN32sSWAR converts float32 NaNs to binary16 in dst using the same
// rules as FromNaN32ps, without validating that the elements are NaNs.
// dst must be at least as long as src. It is only called on little-endian
// platforms.
func convertNaN32sSWAR(dst []Float16, src []float32) {
	if len(src) == 0 {
		return
	}

	i := 0

	// Convert at most one head element so the remaining elements are
	// aligned to 8 bytes and can be read as uint64 pairs.
	if uintptr(unsafe.Pointer(&src[0]))&7 != 0 {
		dst[0] = nan32bitsToF16(math.Float32bits(src[0]))
		i = 1
	}

	// Convert two elements per iteration. Element i is in the low uint32
	// lane and element i+1 in the high uint32 lane (little-endian).
	if n := len(src) - i; n >= 2 {
		pairs := unsafe.Slice((*uint64)(unsafe.Pointer(&src[i])), n/2)
		for k := 0; k < len(pairs); k++ {
			u := pairs[k]

			// u16 = sign | 0x7c00 | (coef >> 13) for both lanes.
			low := (u >> 13) & 0x000003ff000003ff
			v := low | ((u >> 16) & 0x0000800000008000) | 0x00007c0000007c00

			// If a lane's payload became 0 (result would be infinity),
			// set the lowest payload bit to keep it a NaN, same as
			// FromNaN32ps. 0x400 - low is in [1, 0x400] per lane (no
			// borrow across lanes), and its 0x400 bit is set only where
			// low == 0.
			v |= ((0x0000040000000400 - low) & 0x0000040000000400) >> 10

			dst[i] = Float16(uint16(v))
			dst[i+1] = Float16(uint16(v >> 32))
			i += 2
		}
	}

	// Convert the odd tail element, if any.
	if i < len(src) {
		dst[i] = nan32bitsToF16(math.Float32bits(src[i]))
	}
}
