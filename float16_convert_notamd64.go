// Copyright 2019 Montgomery Edwards⁴⁴⁸ and Faye Amacker

//go:build !amd64

package float16

// convertNaN32sLE converts float32 NaNs to binary16 in dst using the same
// rules as FromNaN32ps, without validating that the elements are NaNs.
// dst must be at least as long as src. It is only called on little-endian
// platforms.
func convertNaN32sLE(dst []Float16, src []float32) {
	convertNaN32sSWAR(dst, src)
}
