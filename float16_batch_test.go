// Copyright 2019 Montgomery Edwards⁴⁴⁸ and Faye Amacker

package float16_test

import (
	"math"
	"testing"
	"unsafe"

	"github.com/x448/float16"
)

// wantNaN32ps is a sample of float32 NaN bit patterns covering positive and
// negative qNaN/sNaN with various payloads, including payloads that are
// truncated to zero (result would become infinity without the fix-up).
var wantNaN32ps = []uint32{
	0x7fc00000, // +qNaN (canonical)
	0xffc00000, // -qNaN
	0x7f800001, // +sNaN, payload truncated to 0 (would become +inf)
	0xff800001, // -sNaN, payload truncated to 0 (would become -inf)
	0x7f801fff, // +sNaN, payload truncated to 0
	0x7f802000, // +sNaN, smallest surviving payload
	0x7f804000, // +sNaN
	0x7fa00000, // +sNaN, high payload bits only
	0x7fe00001, // +qNaN
	0x7fffffff, // +qNaN, all payload bits set
	0xffffffff, // -qNaN, all payload bits set
	0xffa00000, // -sNaN
	0x7fc00001, // +qNaN
	0xffe001ff, // -qNaN
}

// TestFromNaN32psToSamples checks batch conversion of representative NaN
// patterns against the scalar FromNaN32ps rules, bit for bit.
func TestFromNaN32psToSamples(t *testing.T) {
	src := make([]float32, len(wantNaN32ps))
	for i, u := range wantNaN32ps {
		src[i] = math.Float32frombits(u)
	}

	dst := make([]float16.Float16, len(src))
	n, err := float16.FromNaN32psTo(dst, src)
	if err != nil {
		t.Fatalf("FromNaN32psTo: wanted err = nil, got err = %q", err)
	}
	if n != len(src) {
		t.Fatalf("FromNaN32psTo: wanted n = %d, got n = %d", len(src), n)
	}

	for i, f := range src {
		want, _ := float16.FromNaN32ps(f)
		if dst[i] != want {
			t.Errorf("FromNaN32psTo: src[%d] = 0x%08x, wanted 0x%04x, got 0x%04x",
				i, math.Float32bits(f), uint16(want), uint16(dst[i]))
		}
	}
}

// TestFromNaN32psToAllNaN32 checks every possible float32 NaN (both signs,
// qNaN and sNaN, all payloads) against scalar FromNaN32ps, bit for bit.
func TestFromNaN32psToAllNaN32(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping TestFromNaN32psToAllNaN32 in short mode.")
	}

	// all NaNs: sign x (exp=0xff, coef=1..0x7fffff)
	const coefCount = 0x7fffff
	src := make([]float32, 2*coefCount)
	for coef := uint32(1); coef <= coefCount; coef++ {
		src[coef-1] = math.Float32frombits(0x7f800000 | coef)
		src[coefCount+coef-1] = math.Float32frombits(0xff800000 | coef)
	}

	dst := make([]float16.Float16, len(src))
	n, err := float16.FromNaN32psTo(dst, src)
	if err != nil {
		t.Fatalf("FromNaN32psTo: wanted err = nil, got err = %q", err)
	}
	if n != len(src) {
		t.Fatalf("FromNaN32psTo: wanted n = %d, got n = %d", len(src), n)
	}

	for i, f := range src {
		want, _ := float16.FromNaN32ps(f)
		if dst[i] != want {
			t.Fatalf("FromNaN32psTo: src[%d] = 0x%08x, wanted 0x%04x, got 0x%04x",
				i, math.Float32bits(f), uint16(want), uint16(dst[i]))
		}
	}
}

// TestFromNaN32psToInvalid checks that the first non-NaN element produces a
// deterministic error and count, that elements before it are converted, and
// that elements of dst at and beyond the count are left unmodified.
func TestFromNaN32psToInvalid(t *testing.T) {
	invalidValues := []float32{
		0,                                // +zero
		math.Float32frombits(0x80000000), // -zero
		1.5,                              // normal value
		-1.5,                             // negative normal value
		math.Float32frombits(0x7f800000), // +inf
		math.Float32frombits(0xff800000), // -inf
		math.Float32frombits(0x007fffff), // subnormal
	}

	for _, invalid := range invalidValues {
		for _, size := range []int{1, 2, 3, 4, 5, 8, 9, 128, 129} {
			for _, pos := range []int{0, size / 2, size - 1} {
				src := make([]float32, size)
				for i := range src {
					src[i] = math.Float32frombits(0x7fc00000 | uint32(i))
				}
				src[pos] = invalid

				const sentinel = float16.Float16(0xbeef)
				dst := make([]float16.Float16, size)
				for i := range dst {
					dst[i] = sentinel
				}

				n, err := float16.FromNaN32psTo(dst, src)
				if err != float16.ErrInvalidNaNValue {
					t.Errorf("size=%d pos=%d invalid=0x%08x: wanted err = ErrInvalidNaNValue, got %q",
						size, pos, math.Float32bits(invalid), err)
				}
				if n != pos {
					t.Errorf("size=%d pos=%d invalid=0x%08x: wanted n = %d, got n = %d",
						size, pos, math.Float32bits(invalid), pos, n)
				}

				// elements before pos are converted
				for i := 0; i < pos && i < n; i++ {
					want, _ := float16.FromNaN32ps(src[i])
					if dst[i] != want {
						t.Errorf("size=%d pos=%d: dst[%d] = 0x%04x, wanted 0x%04x",
							size, pos, i, uint16(dst[i]), uint16(want))
					}
				}

				// elements at and beyond pos are unmodified
				for i := pos; i < size; i++ {
					if dst[i] != sentinel {
						t.Errorf("size=%d pos=%d: dst[%d] was modified (0x%04x)",
							size, pos, i, uint16(dst[i]))
					}
				}
			}
		}
	}
}

// TestFromNaN32psToShortDst checks that a short dst returns ErrDstTooShort
// and leaves dst unmodified.
func TestFromNaN32psToShortDst(t *testing.T) {
	src := make([]float32, 8)
	for i := range src {
		src[i] = math.Float32frombits(0x7fc00000 | uint32(i))
	}

	const sentinel = float16.Float16(0xbeef)
	dst := make([]float16.Float16, len(src)-1)
	for i := range dst {
		dst[i] = sentinel
	}

	n, err := float16.FromNaN32psTo(dst, src)
	if err != float16.ErrDstTooShort {
		t.Errorf("FromNaN32psTo: wanted err = ErrDstTooShort, got %q", err)
	}
	if n != 0 {
		t.Errorf("FromNaN32psTo: wanted n = 0, got n = %d", n)
	}
	for i := range dst {
		if dst[i] != sentinel {
			t.Errorf("FromNaN32psTo: dst[%d] was modified (0x%04x)", i, uint16(dst[i]))
		}
	}
}

// TestFromNaN32psToEmpty checks empty and nil slices.
func TestFromNaN32psToEmpty(t *testing.T) {
	for _, tc := range []struct {
		name string
		dst  []float16.Float16
		src  []float32
	}{
		{"nil dst, nil src", nil, nil},
		{"nil dst, empty src", nil, []float32{}},
		{"empty dst, nil src", []float16.Float16{}, nil},
		{"empty dst, empty src", []float16.Float16{}, []float32{}},
		{"long dst, empty src", make([]float16.Float16, 8), []float32{}},
	} {
		n, err := float16.FromNaN32psTo(tc.dst, tc.src)
		if err != nil {
			t.Errorf("%s: wanted err = nil, got %q", tc.name, err)
		}
		if n != 0 {
			t.Errorf("%s: wanted n = 0, got n = %d", tc.name, n)
		}
	}
}

// TestFromNaN32psToLongDst checks that dst may be longer than src and that
// the extra elements are left unmodified.
func TestFromNaN32psToLongDst(t *testing.T) {
	src := make([]float32, 7)
	for i := range src {
		src[i] = math.Float32frombits(0x7fc00000 | uint32(i))
	}

	const sentinel = float16.Float16(0xbeef)
	dst := make([]float16.Float16, len(src)+5)
	for i := range dst {
		dst[i] = sentinel
	}

	n, err := float16.FromNaN32psTo(dst, src)
	if err != nil {
		t.Fatalf("FromNaN32psTo: wanted err = nil, got %q", err)
	}
	if n != len(src) {
		t.Fatalf("FromNaN32psTo: wanted n = %d, got n = %d", len(src), n)
	}
	for i := len(src); i < len(dst); i++ {
		if dst[i] != sentinel {
			t.Errorf("FromNaN32psTo: dst[%d] beyond src was modified (0x%04x)", i, uint16(dst[i]))
		}
	}
}

// TestFromNaN32psToOverlap checks in-place conversion (dst and src share the
// same start address) and partial overlap with dst before src, for even and
// odd lengths.
func TestFromNaN32psToOverlap(t *testing.T) {
	for _, size := range []int{1, 2, 3, 4, 5, 7, 8, 127, 128, 129, 1023} {
		// in-place: dst and src start at the same address
		buf := make([]float32, size)
		for i := range buf {
			buf[i] = math.Float32frombits(0x7f800000 | uint32(i)*0x12345 | 1)
		}
		want := make([]float16.Float16, size)
		for i, f := range buf {
			want[i], _ = float16.FromNaN32ps(f)
		}

		dst := unsafe.Slice((*float16.Float16)(unsafe.Pointer(&buf[0])), size)
		n, err := float16.FromNaN32psTo(dst, buf)
		if err != nil {
			t.Errorf("in-place size=%d: wanted err = nil, got %q", size, err)
		}
		if n != size {
			t.Errorf("in-place size=%d: wanted n = %d, got n = %d", size, size, n)
		}
		for i := 0; i < size; i++ {
			if dst[i] != want[i] {
				t.Errorf("in-place size=%d: dst[%d] = 0x%04x, wanted 0x%04x",
					size, i, uint16(dst[i]), uint16(want[i]))
			}
		}

		// partial overlap: dst starts before src in the same buffer
		const gap = 8 // float32 elements between dst start and src start
		buf2 := make([]float32, size+gap)
		for i := range buf2 {
			buf2[i] = math.Float32frombits(0xff800000 | uint32(i)*0xabcde | 1)
		}
		src2 := buf2[gap:]
		want2 := make([]float16.Float16, size)
		for i, f := range src2 {
			want2[i], _ = float16.FromNaN32ps(f)
		}

		dst2 := unsafe.Slice((*float16.Float16)(unsafe.Pointer(&buf2[0])), size)
		n, err = float16.FromNaN32psTo(dst2, src2)
		if err != nil {
			t.Errorf("overlap size=%d: wanted err = nil, got %q", size, err)
		}
		if n != size {
			t.Errorf("overlap size=%d: wanted n = %d, got n = %d", size, size, n)
		}
		for i := 0; i < size; i++ {
			if dst2[i] != want2[i] {
				t.Errorf("overlap size=%d: dst[%d] = 0x%04x, wanted 0x%04x",
					size, i, uint16(dst2[i]), uint16(want2[i]))
			}
		}
	}
}

// TestFromNaN32psToUnalignedSrc checks conversion when src doesn't start at
// an 8-byte boundary.
func TestFromNaN32psToUnalignedSrc(t *testing.T) {
	for _, size := range []int{2, 3, 4, 5, 8, 9, 128, 129} {
		buf := make([]float32, size+1)
		for i := range buf {
			buf[i] = math.Float32frombits(0x7f800000 | uint32(i)*0x777 | 1)
		}
		src := buf[1:] // 4-byte aligned but not 8-byte aligned

		dst := make([]float16.Float16, size)
		n, err := float16.FromNaN32psTo(dst, src)
		if err != nil {
			t.Errorf("size=%d: wanted err = nil, got %q", size, err)
		}
		if n != size {
			t.Errorf("size=%d: wanted n = %d, got n = %d", size, size, n)
		}
		for i, f := range src {
			want, _ := float16.FromNaN32ps(f)
			if dst[i] != want {
				t.Errorf("size=%d: dst[%d] = 0x%04x, wanted 0x%04x",
					size, i, uint16(dst[i]), uint16(want))
			}
		}
	}
}
