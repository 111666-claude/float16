// Copyright 2019 Montgomery Edwards⁴⁴⁸ and Faye Amacker

//go:build amd64

package float16

import "math"

// convertNaN32sSSE converts n float32 NaNs (n must be a multiple of 4) to
// binary16 using the same rules as FromNaN32ps, without validating that
// the elements are NaNs.
//
//go:noescape
func convertNaN32sSSE(dst *Float16, src *float32, n int)

// convertNaN32sLE converts float32 NaNs to binary16 in dst using the same
// rules as FromNaN32ps, without validating that the elements are NaNs.
// dst must be at least as long as src.
func convertNaN32sLE(dst []Float16, src []float32) {
	n4 := len(src) &^ 3
	if n4 > 0 {
		convertNaN32sSSE(&dst[0], &src[0], n4)
	}
	for i := n4; i < len(src); i++ {
		dst[i] = nan32bitsToF16(math.Float32bits(src[i]))
	}
}
