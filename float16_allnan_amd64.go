// Copyright 2019 Montgomery Edwards⁴⁴⁸ and Faye Amacker

//go:build amd64

package float16

// allNaN32SSE returns 1 if all n float32 values (n must be a multiple of
// 4) are IEEE 754 NaNs, 0 otherwise.
//
//go:noescape
func allNaN32SSE(src *float32, n int) uint32

// allNaN32 reports whether every element of src is an IEEE 754 NaN.
func allNaN32(src []float32) bool {
	n4 := len(src) &^ 3
	if n4 > 0 && allNaN32SSE(&src[0], n4) == 0 {
		return false
	}
	for i := n4; i < len(src); i++ {
		if !isNaN32(src[i]) {
			return false
		}
	}
	return true
}
