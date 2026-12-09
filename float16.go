// Copyright 2019 Montgomery Edwards⁴⁴⁸ and Faye Amacker
//
// Special thanks to Kathryn Long for her Rust implementation
// of float16 at github.com/starkat99/half-rs (MIT license)

// Package float16 defines support for half-precision floating-point numbers.
package float16

import (
	"math"
	"math/bits"
	"strconv"
	"unsafe"
)

// Float16 represents IEEE 754 half-precision floating-point numbers (binary16).
type Float16 uint16

// RoundingMode selects the rule used when a float32 value is not exactly
// representable as a binary16 number. The modes match the four IEEE 754
// directed rounding attributes.
type RoundingMode uint8

const (
	// RoundNearestEven rounds to the nearest representable value; ties
	// (values exactly halfway between two binary16 numbers) round to the
	// value whose least significant bit is zero. This is the IEEE 754
	// default rounding direction and the mode used by Fromfloat32.
	RoundNearestEven RoundingMode = iota

	// RoundTowardZero rounds toward zero, truncating any dropped
	// significand bits (sometimes called "chop").
	RoundTowardZero

	// RoundTowardNegativeInf rounds toward negative infinity: every
	// inexact result moves to the next more negative binary16 value.
	RoundTowardNegativeInf

	// RoundTowardPositiveInf rounds toward positive infinity: every
	// inexact result moves to the next more positive binary16 value.
	RoundTowardPositiveInf
)

// ErrInvalidRoundingMode indicates a RoundingMode outside the four defined
// constants was passed to a conversion function.
const ErrInvalidRoundingMode = float16Error("float16: invalid rounding mode, expected one of RoundNearestEven, RoundTowardZero, RoundTowardNegativeInf, RoundTowardPositiveInf")

// String returns the IEEE 754 name of the rounding direction. Values outside
// the four constants report as an invalid rounding mode.
func (m RoundingMode) String() string {
	switch m {
	case RoundNearestEven:
		return "RoundNearestEven"
	case RoundTowardZero:
		return "RoundTowardZero"
	case RoundTowardNegativeInf:
		return "RoundTowardNegativeInf"
	case RoundTowardPositiveInf:
		return "RoundTowardPositiveInf"
	default:
		return "InvalidRoundingMode(" + strconv.Itoa(int(m)) + ")"
	}
}

// Precision indicates whether the conversion to Float16 is
// exact, subnormal without dropped bits, inexact, underflow, or overflow.
type Precision int

const (

	// PrecisionExact is for non-subnormals that don't drop bits during conversion.
	// All of these can round-trip.  Should always convert to float16.
	PrecisionExact Precision = iota

	// PrecisionUnknown is for subnormals that don't drop bits during conversion but
	// not all of these can round-trip so precision is unknown without more effort.
	// Only 2046 of these can round-trip and the rest cannot round-trip.
	PrecisionUnknown

	// PrecisionInexact is for dropped significand bits and cannot round-trip.
	// Some of these are subnormals. Cannot round-trip float32->float16->float32.
	PrecisionInexact

	// PrecisionUnderflow is for Underflows. Cannot round-trip float32->float16->float32.
	PrecisionUnderflow

	// PrecisionOverflow is for Overflows. Cannot round-trip float32->float16->float32.
	PrecisionOverflow
)

// SmallestNonzero is the smallest nonzero denormal value for float16 (0.000000059604645).
// It's the float16 equivalent for [math.SmallestNonzeroFloat32] and [math.SmallestNonzeroFloat64].
// For context, [math.SmallestNonzeroFloat32] used the formula 1 / 2**(127 - 1 + 23) to produce
// the smallest denormal value for float32 (1.401298464324817070923729583289916131280e-45).
// The equivalent formula for float16 is 1 / 2**(15 - 1 + 10). We use Float16(0x0001) to compile as const.
const SmallestNonzero = Float16(0x0001) // 5.9604645e-08 (effectively 0x1p-14 * 0x1p-10)

// PrecisionFromfloat32 returns Precision without performing
// the conversion.  Conversions from both Infinity and NaN
// values will always report PrecisionExact even if NaN payload
// or NaN-Quiet-Bit is lost. This function is kept simple to
// allow inlining and run < 0.5 ns/op, to serve as a fast filter.
func PrecisionFromfloat32(f32 float32) Precision {
	u32 := math.Float32bits(f32)

	if u32 == 0 || u32 == 0x80000000 {
		// +- zero will always be exact conversion
		return PrecisionExact
	}

	const COEFMASK uint32 = 0x7fffff // 23 least significant bits
	const EXPSHIFT uint32 = 23
	const EXPBIAS uint32 = 127
	const EXPMASK uint32 = uint32(0xff) << EXPSHIFT
	const DROPMASK uint32 = COEFMASK >> 10

	exp := int32(((u32 & EXPMASK) >> EXPSHIFT) - EXPBIAS)
	coef := u32 & COEFMASK

	if exp == 128 {
		// +- infinity or NaN
		// apps may want to do extra checks for NaN separately
		return PrecisionExact
	}

	// https://en.wikipedia.org/wiki/Half-precision_floating-point_format says,
	// "Decimals between 2^−24 (minimum positive subnormal) and 2^−14 (maximum subnormal): fixed interval 2^−24"
	if exp < -24 {
		return PrecisionUnderflow
	}
	if exp > 15 {
		return PrecisionOverflow
	}
	if (coef & DROPMASK) != uint32(0) {
		// these include subnormals and non-subnormals that dropped bits
		return PrecisionInexact
	}

	if exp < -14 {
		// Subnormals. Caller may want to test this further.
		// There are 2046 subnormals that can successfully round-trip f32->f16->f32
		// and 20 of those 2046 have 32-bit input coef == 0.
		// RFC 7049 and 7049bis Draft 12 don't precisely define "preserves value"
		// so some protocols and libraries will choose to handle subnormals differently
		// when deciding to encode them to CBOR float32 vs float16.
		return PrecisionUnknown
	}

	return PrecisionExact
}

// Frombits returns the float16 number corresponding to the IEEE 754 binary16
// representation u16, with the sign bit of u16 and the result in the same bit
// position. Frombits(Bits(x)) == x.
func Frombits(u16 uint16) Float16 {
	return Float16(u16)
}

// Fromfloat32 returns a Float16 value converted from f32. Conversion uses
// IEEE default rounding (nearest int, with ties to even).
func Fromfloat32(f32 float32) Float16 {
	return Float16(f32bitsToF16bits(math.Float32bits(f32)))
}

// Fromfloat32WithMode returns a Float16 value converted from f32 using the
// specified IEEE 754 rounding mode. It returns ErrInvalidRoundingMode if mode
// is not one of the four RoundingMode constants. NaN and infinity inputs are
// unaffected by rounding mode, and NaN results always have the quiet bit set
// (matching Fromfloat32; use FromNaN32ps to preserve signaling NaNs).
func Fromfloat32WithMode(f32 float32, mode RoundingMode) (Float16, error) {
	if mode > RoundTowardPositiveInf {
		return NaN(), ErrInvalidRoundingMode
	}
	return Float16(f32bitsToF16bitsRounded(math.Float32bits(f32), mode)), nil
}

// Fromfloat32Batch converts float32 values from src into Float16 values in
// dst, using the specified IEEE 754 rounding mode. It converts min(len(dst),
// len(src)) values and returns the number converted; any remaining elements
// of the longer slice are left untouched. It returns 0 and ErrInvalidRoundingMode
// without touching either slice when mode is not one of the four RoundingMode
// constants.
//
// The source slice is never modified. The slices may share a backing array
// (for example through unsafe.Slice on a common allocation): conversions are
// ordered so a destination write can never overwrite a source value that has
// not yet been read. Disjoint slices, including normal batch usage, allocate
// no temporary memory. When the destination begins no later than the source
// in a shared array the pass runs in place; when it begins inside the source
// the source is copied once, because an in-place narrowing transform has no
// constant-memory form in general.
func Fromfloat32Batch(dst []Float16, src []float32, mode RoundingMode) (int, error) {
	if mode > RoundTowardPositiveInf {
		return 0, ErrInvalidRoundingMode
	}
	n := len(dst)
	if len(src) < n {
		n = len(src)
	}
	if n == 0 {
		return 0, nil
	}
	dst = dst[:n]
	src = src[:n]

	if !overlaps(dst, src) {
		// Disjoint slices: the F16C fast path allocates nothing and does the
		// bulk of the work; the scalar fallback handles other architectures.
		if !batchConvertFast(dst, src, mode) {
			for i := 0; i < n; i++ {
				dst[i] = Float16(f32bitsToF16bitsRounded(math.Float32bits(src[i]), mode))
			}
		}
		return n, nil
	}

	// The slices share a backing array. When the destination starts no later
	// than the source, a forward walk is safe: destination byte i lies within
	// source byte i*2, so each write only touches source slots whose indices
	// are no greater than the one being written.
	srcBase := uintptr(unsafe.Pointer(&src[0]))
	dstBase := uintptr(unsafe.Pointer(&dst[0]))
	if dstBase <= srcBase {
		for i := 0; i < n; i++ {
			dst[i] = Float16(f32bitsToF16bitsRounded(math.Float32bits(src[i]), mode))
		}
		return n, nil
	}

	// The destination overlaps the source inside the shared array. Because
	// each destination element is half the width of a source element, a
	// destination write can overwrite a source slot at a higher index before
	// that slot is converted; neither a forward nor a backward walk avoids
	// this for every byte offset, and no constant-memory in-place narrowing
	// transform exists in general. Snapshot the source once, then convert
	// from the copy, which is correct for every overlap geometry. The
	// throughput-oriented disjoint path above allocates nothing; this branch
	// only runs for genuinely overlapping slices.
	saved := make([]float32, n)
	copy(saved, src)
	for i := 0; i < n; i++ {
		dst[i] = Float16(f32bitsToF16bitsRounded(math.Float32bits(saved[i]), mode))
	}
	return n, nil
}

// overlaps reports whether the byte ranges of the two slices intersect.
func overlaps(dst []Float16, src []float32) bool {
	d0 := uintptr(unsafe.Pointer(&dst[0]))
	s0 := uintptr(unsafe.Pointer(&src[0]))
	dEnd := d0 + uintptr(len(dst))*2
	sEnd := s0 + uintptr(len(src))*4
	return d0 < sEnd && s0 < dEnd
}

// ErrInvalidNaNValue indicates a NaN was not received.
const ErrInvalidNaNValue = float16Error("float16: invalid NaN value, expected IEEE 754 NaN")

type float16Error string

func (e float16Error) Error() string { return string(e) }

// FromNaN32ps converts nan to IEEE binary16 NaN while preserving both
// signaling and payload. Unlike Fromfloat32(), which can only return
// qNaN because it sets quiet bit = 1, this can return both sNaN and qNaN.
// If the result is infinity (sNaN with empty payload), then the
// lowest bit of payload is set to make the result a NaN.
// Returns ErrInvalidNaNValue and 0x7c01 (sNaN) if nan isn't IEEE 754 NaN.
// This function was kept simple to be able to inline.
func FromNaN32ps(nan float32) (Float16, error) {
	const SNAN = Float16(uint16(0x7c01)) // signaling NaN

	u32 := math.Float32bits(nan)
	sign := u32 & 0x80000000
	exp := u32 & 0x7f800000
	coef := u32 & 0x007fffff

	if (exp != 0x7f800000) || (coef == 0) {
		return SNAN, ErrInvalidNaNValue
	}

	u16 := uint16((sign >> 16) | uint32(0x7c00) | (coef >> 13))

	if (u16 & 0x03ff) == 0 {
		// result became infinity, make it NaN by setting lowest bit in payload
		u16 |= 0x0001
	}

	return Float16(u16), nil
}

// NaN returns a Float16 of IEEE 754 binary16 not-a-number (NaN).
// Returned NaN value 0x7e01 has all exponent bits = 1 with the
// first and last bits = 1 in the significand. This is consistent
// with Go's 64-bit math.NaN(). Canonical CBOR in RFC 7049 uses 0x7e00.
func NaN() Float16 {
	return Float16(0x7e01)
}

// Inf returns a Float16 with an infinity value with the specified sign.
// A sign >= returns positive infinity.
// A sign < 0 returns negative infinity.
func Inf(sign int) Float16 {
	if sign >= 0 {
		return Float16(0x7c00)
	}
	return Float16(0x8000 | 0x7c00)
}

// Float32 returns a float32 converted from f (Float16).
// This is a lossless conversion.
func (f Float16) Float32() float32 {
	u32 := f16bitsToF32bits(uint16(f))
	return math.Float32frombits(u32)
}

// Bits returns the IEEE 754 binary16 representation of f, with the sign bit
// of f and the result in the same bit position. Bits(Frombits(x)) == x.
func (f Float16) Bits() uint16 {
	return uint16(f)
}

// IsNaN reports whether f is an IEEE 754 binary16 “not-a-number” value.
func (f Float16) IsNaN() bool {
	return (f&0x7c00 == 0x7c00) && (f&0x03ff != 0)
}

// IsQuietNaN reports whether f is a quiet (non-signaling) IEEE 754 binary16
// “not-a-number” value.
func (f Float16) IsQuietNaN() bool {
	return (f&0x7c00 == 0x7c00) && (f&0x03ff != 0) && (f&0x0200 != 0)
}

// IsInf reports whether f is an infinity (inf).
// A sign > 0 reports whether f is positive inf.
// A sign < 0 reports whether f is negative inf.
// A sign == 0 reports whether f is either inf.
func (f Float16) IsInf(sign int) bool {
	return ((f == 0x7c00) && sign >= 0) ||
		(f == 0xfc00 && sign <= 0)
}

// IsFinite returns true if f is neither infinite nor NaN.
func (f Float16) IsFinite() bool {
	return (uint16(f) & uint16(0x7c00)) != uint16(0x7c00)
}

// IsNormal returns true if f is neither zero, infinite, subnormal, or NaN.
func (f Float16) IsNormal() bool {
	exp := uint16(f) & uint16(0x7c00)
	return (exp != uint16(0x7c00)) && (exp != 0)
}

// Signbit reports whether f is negative or negative zero.
func (f Float16) Signbit() bool {
	return (uint16(f) & uint16(0x8000)) != 0
}

// String satisfies the fmt.Stringer interface.
func (f Float16) String() string {
	return strconv.FormatFloat(float64(f.Float32()), 'f', -1, 32)
}

// f16bitsToF32bits returns uint32 (float32 bits) converted from specified uint16.
func f16bitsToF32bits(in uint16) uint32 {
	// All 65536 conversions with this were confirmed to be correct
	// by Montgomery Edwards⁴⁴⁸ (github.com/x448).

	sign := uint32(in&0x8000) << 16 // sign for 32-bit
	exp := uint32(in&0x7c00) >> 10  // exponenent for 16-bit
	coef := uint32(in&0x03ff) << 13 // significand for 32-bit

	if exp == 0x1f {
		if coef == 0 {
			// infinity
			return sign | 0x7f800000 | coef
		}
		// NaN
		return sign | 0x7fc00000 | coef
	}

	if exp == 0 {
		if coef == 0 {
			// zero
			return sign
		}

		// normalize subnormal numbers
		exp++
		for coef&0x7f800000 == 0 {
			coef <<= 1
			exp--
		}
		coef &= 0x007fffff
	}

	return sign | ((exp + (0x7f - 0xf)) << 23) | coef
}

// f32bitsToF16bits returns uint16 (Float16 bits) converted from the specified float32.
// Conversion rounds to nearest integer with ties to even.
func f32bitsToF16bits(u32 uint32) uint16 {
	// Translated from Rust to Go by Montgomery Edwards⁴⁴⁸ (github.com/x448).
	// All 4294967296 conversions with this were confirmed to be correct by x448.
	// Original Rust implementation is by Kathryn Long (github.com/starkat99) with MIT license.

	sign := u32 & 0x80000000
	exp := u32 & 0x7f800000
	coef := u32 & 0x007fffff

	if exp == 0x7f800000 {
		// NaN or Infinity
		nanBit := uint32(0)
		if coef != 0 {
			nanBit = uint32(0x0200)
		}
		return uint16((sign >> 16) | uint32(0x7c00) | nanBit | (coef >> 13))
	}

	halfSign := sign >> 16

	unbiasedExp := int32(exp>>23) - 127
	halfExp := unbiasedExp + 15

	if halfExp >= 0x1f {
		return uint16(halfSign | uint32(0x7c00))
	}

	if halfExp <= 0 {
		if 14-halfExp > 24 {
			return uint16(halfSign)
		}
		c := coef | uint32(0x00800000)
		halfCoef := c >> uint32(14-halfExp)
		roundBit := uint32(1) << uint32(13-halfExp)
		if (c&roundBit) != 0 && (c&(3*roundBit-1)) != 0 {
			halfCoef++
		}
		return uint16(halfSign | halfCoef)
	}

	uHalfExp := uint32(halfExp) << 10
	halfCoef := coef >> 13
	roundBit := uint32(0x00001000)
	if (coef&roundBit) != 0 && (coef&(3*roundBit-1)) != 0 {
		return uint16((halfSign | uHalfExp | halfCoef) + 1)
	}
	return uint16(halfSign | uHalfExp | halfCoef)
}

// f32bitsToF16bitsRounded returns uint16 (Float16 bits) converted from the
// specified float32 bits under the given IEEE 754 rounding mode. NaN results
// have the quiet bit set, matching f32bitsToF16bits.
func f32bitsToF16bitsRounded(u32 uint32, mode RoundingMode) uint16 {
	sign := u32 & 0x80000000
	exp := u32 & 0x7f800000
	coef := u32 & 0x007fffff

	if exp == 0x7f800000 {
		// NaN or Infinity: rounding does not apply.
		nanBit := uint32(0)
		if coef != 0 {
			nanBit = uint32(0x0200)
		}
		return uint16((sign >> 16) | uint32(0x7c00) | nanBit | (coef >> 13))
	}

	halfSign := sign >> 16

	// Build the 24-bit significand with the implicit leading 1 at bit 23,
	// and the unbiased exponent of that leading bit.
	var full uint32
	var unbiased int32
	if exp == 0 {
		if coef == 0 {
			// signed zero
			return uint16(halfSign)
		}
		// Normalize the subnormal float32: locate its leading 1 (position
		// 0..22) to recover the unbiased exponent and 24-bit significand.
		k := int32(31 - bits.LeadingZeros32(coef))
		unbiased = -149 + k
		full = coef << uint32(23-k)
	} else {
		unbiased = int32(exp>>23) - 127
		full = coef | 0x00800000
	}

	halfExp := unbiased + 15

	if halfExp >= 0x1f {
		// Magnitude at or above the overflow boundary.
		return uint16(halfSign | overflowEncoding(mode, sign != 0))
	}

	if halfExp <= 0 {
		// Subnormal binary16 result (or zero). The shift is 14 - halfExp;
		// it can reach 38 for the smallest float32 subnormals.
		shift := uint32(14 - halfExp)
		keep := shiftRightRounded(full, shift, mode, sign != 0)
		return uint16(halfSign | keep)
	}

	// Normal binary16 result: 13 dropped bits.
	keep := shiftRightRounded(full, 13, mode, sign != 0)
	if keep >= 0x7c00 {
		// Rounding carried through the largest finite encoding.
		return uint16(halfSign | overflowEncoding(mode, sign != 0))
	}
	if keep >= 0x0800 {
		// The significand carried from 1.111.. to 10.000..: the exponent
		// increments and the fraction is zero.
		return uint16(halfSign | (uint32(halfExp+1) << 10))
	}
	return uint16(halfSign | (uint32(halfExp) << 10) | (keep & 0x03ff))
}

// overflowEncoding returns the binary16 magnitude bits (without sign) for an
// input that overflows the finite binary16 range under the given mode.
func overflowEncoding(mode RoundingMode, negative bool) uint32 {
	const inf = uint32(0x7c00)
	const maxFinite = uint32(0x7bff)
	switch mode {
	case RoundTowardZero:
		return maxFinite
	case RoundTowardNegativeInf:
		if negative {
			return inf
		}
		return maxFinite
	case RoundTowardPositiveInf:
		if negative {
			return maxFinite
		}
		return inf
	default:
		return inf
	}
}

// shiftRightRounded rounds the 24-bit significand full right by shift bits
// under the given mode. The returned value is the rounded integer magnitude;
// callers handle any carry into the exponent. For shift >= 32 the whole
// significand lies below the half-ULP, so nearest-even and toward-zero
// produce zero and only directed rounding can produce one.
func shiftRightRounded(full uint32, shift uint32, mode RoundingMode, negative bool) uint32 {
	if shift == 0 {
		return full
	}
	keep := full >> shift
	if shift >= 32 {
		// No tie bit exists within the 24-bit significand: every nonzero
		// remainder is strictly less than half an ULP.
		if (mode == RoundTowardNegativeInf && negative) ||
			(mode == RoundTowardPositiveInf && !negative) {
			return keep + 1
		}
		return keep
	}
	dropped := full & (uint32(1)<<shift - 1)
	if dropped == 0 {
		return keep
	}
	switch mode {
	case RoundTowardZero:
		return keep
	case RoundTowardNegativeInf:
		if negative {
			return keep + 1
		}
		return keep
	case RoundTowardPositiveInf:
		if !negative {
			return keep + 1
		}
		return keep
	default:
		// Round to nearest, ties to even.
		tie := uint32(1) << (shift - 1)
		if dropped > tie || (dropped == tie && keep&1 != 0) {
			return keep + 1
		}
		return keep
	}
}
