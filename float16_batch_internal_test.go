// Copyright 2019 Montgomery Edwards⁴⁴⁸ and Faye Amacker

package float16

import (
	"math"
	"testing"
)

// The SWAR helpers are used by the !amd64 little-endian builds, but they
// are compiled on every platform so they can be tested everywhere.

func TestAllNaN32SWAR(t *testing.T) {
	// all-NaN slices of various sizes and alignments
	for _, off := range []int{0, 1} {
		for _, size := range []int{0, 1, 2, 3, 4, 5, 7, 8, 9, 63, 64, 65} {
			buf := make([]float32, size+off)
			for i := range buf {
				buf[i] = math.Float32frombits(0x7f800000 | uint32(i)*0x2f6f | 1)
			}
			if !allNaN32SWAR(buf[off:]) {
				t.Errorf("off=%d size=%d: allNaN32SWAR returned false for all-NaN slice", off, size)
			}
		}
	}

	// one non-NaN at every position
	nonNaNs := []uint32{0x00000000, 0x80000000, 0x3f800000, 0x7f800000, 0xff800000, 0x007fffff}
	for _, bad := range nonNaNs {
		for _, off := range []int{0, 1} {
			for _, size := range []int{1, 2, 3, 4, 5, 8, 9, 64, 65} {
				for pos := 0; pos < size; pos++ {
					buf := make([]float32, size+off)
					for i := range buf {
						buf[i] = math.Float32frombits(0x7fc00000 | uint32(i))
					}
					buf[off+pos] = math.Float32frombits(bad)
					if allNaN32SWAR(buf[off:]) {
						t.Errorf("off=%d size=%d pos=%d bad=0x%08x: allNaN32SWAR returned true",
							off, size, pos, bad)
					}
				}
			}
		}
	}
}

func TestConvertNaN32sSWAR(t *testing.T) {
	// samples, random patterns, and all float32 NaN bit patterns
	var src []float32
	for _, u := range []uint32{
		0x7fc00000, 0xffc00000, 0x7f800001, 0xff800001, 0x7f801fff,
		0x7f802000, 0x7f804000, 0x7fa00000, 0x7fe00001, 0x7fffffff,
		0xffffffff, 0xffa00000, 0x7fc00001, 0xffe001ff,
	} {
		src = append(src, math.Float32frombits(u))
	}
	x := uint32(0x12345678)
	for i := 0; i < 1000; i++ {
		x ^= x << 13
		x ^= x >> 17
		x ^= x << 5
		src = append(src, math.Float32frombits(0x7f800000|(x&0x807fffff)|1))
	}
	for coef := uint32(1); coef <= 0x7fffff; coef++ {
		src = append(src, math.Float32frombits(0x7f800000|coef))
		src = append(src, math.Float32frombits(0xff800000|coef))
	}

	// convert with different src alignments and slice lengths
	for _, off := range []int{0, 1} {
		for _, size := range []int{1, 2, 3, 4, 5, 8, 9, 64, 65, 1024, len(src)} {
			if size > len(src) {
				continue
			}
			s := src[off:size]
			dst := make([]Float16, len(s))
			convertNaN32sSWAR(dst, s)
			for i, f := range s {
				want, _ := FromNaN32ps(f)
				if dst[i] != want {
					t.Fatalf("off=%d size=%d: src[%d] = 0x%08x, wanted 0x%04x, got 0x%04x",
						off, size, i, math.Float32bits(f), uint16(want), uint16(dst[i]))
				}
			}
		}
	}
}
