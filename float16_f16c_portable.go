// Copyright 2026 Montgomery Edwards⁴⁴⁸ and Faye Amacker

//go:build !amd64

package float16

// batchConvertFast is the portable fallback for architectures without an
// F16C implementation. It always reports false so the caller uses the scalar
// routine, which is correct on every platform.
func batchConvertFast(dst []Float16, src []float32, mode RoundingMode) bool {
	return false
}
