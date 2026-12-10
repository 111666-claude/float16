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
var resultInt int

// nan32psBenchSrc returns n float32 NaNs with mixed signs, quiet/signaling
// bits, and payloads, generated deterministically.
func nan32psBenchSrc(n int) []float32 {
	src := make([]float32, n)
	x := uint32(0x12345678)
	for i := range src {
		// xorshift32
		x ^= x << 13
		x ^= x >> 17
		x ^= x << 5
		// random sign and payload, all exponent bits set, nonzero payload
		src[i] = math.Float32frombits((x & 0x807fffff) | 0x7f800000 | (uint32(i) & 0x7fffff))
	}
	// make sure every payload is nonzero
	for i := range src {
		if math.Float32bits(src[i])&0x007fffff == 0 {
			src[i] = math.Float32frombits(math.Float32bits(src[i]) | 1)
		}
	}
	return src
}

func BenchmarkFromNaN32psTo(b *testing.B) {
	const n = 10 * 1024 * 1024 // 10485760 values
	src := nan32psBenchSrc(n)
	dst := make([]float16.Float16, n)

	b.ReportAllocs()
	b.ResetTimer()
	converted := 0
	for i := 0; i < b.N; i++ {
		var err error
		converted, err = float16.FromNaN32psTo(dst, src)
		if err != nil {
			b.Fatal(err)
		}
	}
	b.StopTimer()
	resultInt = converted
	b.ReportMetric(float64(b.N)*float64(n)/b.Elapsed().Seconds()/1e9, "Gvalue/s")
}

func BenchmarkFromNaN32psScalarLoop(b *testing.B) {
	const n = 10 * 1024 * 1024
	src := nan32psBenchSrc(n)
	dst := make([]float16.Float16, n)

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for j, f := range src {
			f16, err := float16.FromNaN32ps(f)
			if err != nil {
				b.Fatal(err)
			}
			dst[j] = f16
		}
	}
	b.StopTimer()
	b.ReportMetric(float64(b.N)*float64(n)/b.Elapsed().Seconds()/1e9, "Gvalue/s")
}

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
