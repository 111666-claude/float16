// Copyright 2019 Montgomery Edwards⁴⁴⁸ and Faye Amacker

package float16_test

import (
	"math"
	"testing"

	"github.com/x448/float16"
)

// prevent compiler optimizing out code by assigning to these
var resultF16 float16.Float16
var resultF32 float32
var resultStr string
var pcn float16.Precision

func BenchmarkFloat32pi(b *testing.B) {
	result := float32(0)
	pi32 := float32(math.Pi)
	pi16 := float16.Fromfloat32(pi32)
	for i := 0; i < b.N; i++ {
		f16 := float16.Frombits(uint16(pi16))
		result = f16.Float32()
	}
	resultF32 = result
}

func BenchmarkFrombits(b *testing.B) {
	result := float16.Float16(0)
	pi32 := float32(math.Pi)
	pi16 := float16.Fromfloat32(pi32)
	for i := 0; i < b.N; i++ {
		result = float16.Frombits(uint16(pi16))
	}
	resultF16 = result
}

func BenchmarkFromFloat32pi(b *testing.B) {
	result := float16.Float16(0)

	pi := float32(math.Pi)
	for i := 0; i < b.N; i++ {
		result = float16.Fromfloat32(pi)
	}
	resultF16 = result
}

func BenchmarkFromFloat32nan(b *testing.B) {
	result := float16.Float16(0)

	nan := float32(math.NaN())
	for i := 0; i < b.N; i++ {
		result = float16.Fromfloat32(nan)
	}
	resultF16 = result
}

func BenchmarkFromFloat32subnorm(b *testing.B) {
	result := float16.Float16(0)

	subnorm := math.Float32frombits(0x007fffff)
	for i := 0; i < b.N; i++ {
		result = float16.Fromfloat32(subnorm)
	}
	resultF16 = result
}

func BenchmarkPrecisionFromFloat32(b *testing.B) {
	var result float16.Precision

	for i := 0; i < b.N; i++ {
		f32 := float32(0.00001) + float32(0.00001)
		result = float16.PrecisionFromfloat32(f32)
	}
	pcn = result
}

func BenchmarkString(b *testing.B) {
	var result string

	pi32 := float32(math.Pi)
	pi16 := float16.Fromfloat32(pi32)
	for i := 0; i < b.N; i++ {
		result = pi16.String()
	}
	resultStr = result
}

// benchBatchSize is the acceptance workload: 10,240,000 values.
const benchBatchSize = 10_240_000

// BenchmarkFromfloat32Batch measures batch conversion throughput for each of
// the four rounding modes on disjoint, non-allocating slices. b.SetBytes
// makes "MB/s" in -benchmem output count source bytes (4 per value); the
// acceptance target is 4 GB/s, i.e. at most 1.0 ns/element.
func BenchmarkFromfloat32Batch(b *testing.B) {
	modes := []float16.RoundingMode{
		float16.RoundNearestEven,
		float16.RoundTowardZero,
		float16.RoundTowardNegativeInf,
		float16.RoundTowardPositiveInf,
	}
	src := make([]float32, benchBatchSize)
	dst := make([]float16.Float16, benchBatchSize)
	for i := range src {
		// Spread of normals, subnormals and specials.
		src[i] = math.Float32frombits(uint32(i)*2654435761 + 0x3f000000)
	}
	for _, mode := range modes {
		b.Run(mode.String(), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(4 * benchBatchSize)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				n, err := float16.Fromfloat32Batch(dst, src, mode)
				if err != nil || n != benchBatchSize {
					b.Fatalf("n=%d err=%v", n, err)
				}
			}
			resultF16 = dst[len(dst)-1]
		})
	}
}

// BenchmarkFromfloat32WithModeScalar gives a per-element scalar baseline.
func BenchmarkFromfloat32WithModeScalar(b *testing.B) {
	modes := []float16.RoundingMode{
		float16.RoundNearestEven,
		float16.RoundTowardZero,
		float16.RoundTowardNegativeInf,
		float16.RoundTowardPositiveInf,
	}
	for _, mode := range modes {
		b.Run(mode.String(), func(b *testing.B) {
			var r float16.Float16
			f := math.Float32frombits(0x3f801000)
			for i := 0; i < b.N; i++ {
				r, _ = float16.Fromfloat32WithMode(f, mode)
			}
			resultF16 = r
		})
	}
}
