// Copyright 2019 Montgomery Edwards⁴⁴⁸ and Faye Amacker

//go:build !amd64

package float16

// allNaN32 reports whether every element of src is an IEEE 754 NaN.
func allNaN32(src []float32) bool {
	return allNaN32SWAR(src)
}
