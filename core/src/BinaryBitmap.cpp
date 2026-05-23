/*
* Copyright 2020 Axel Waggershauser
*/
// SPDX-License-Identifier: Apache-2.0

#include "BinaryBitmap.h"

#include "BitMatrix.h"

#include <mutex>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace ZXing {

struct BinaryBitmap::Cache
{
	std::once_flag once;
	std::shared_ptr<const BitMatrix> matrix;
};

BitMatrix BinaryBitmap::binarize(const uint8_t threshold) const
{
	BitMatrix res(width(), height());

	if (_buffer.pixStride() == 1 && _buffer.rowStride() == _buffer.width()) {
#ifdef __AVX2__
		auto src = _buffer.data(0, 0);
		auto end = _buffer.data(0, height());
		auto dst = res.row(0).begin();
		// XOR 0x80 trick: _mm256_cmpgt_epi8 is signed comparison, but pixels/threshold
		// are unsigned [0,255]. XORing both operands with 0x80 maps [0,255] → [-128,127]
		// preserving order, so signed > becomes unsigned >.
		auto thresh_vec = _mm256_set1_epi8(static_cast<char>(threshold ^ 0x80));
		auto set_v = _mm256_set1_epi8(BitMatrix::SET_V);
		auto sign_flip = _mm256_set1_epi8(static_cast<char>(0x80));
		auto n = static_cast<int>(end - src);
		int i = 0;
		for (; i + 32 <= n; i += 32) {
			auto pixels = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
			auto px_s = _mm256_xor_si256(pixels, sign_flip);
			// pixel <= threshold (unsigned) <=> !(px_signed > thresh_signed)
			auto gt = _mm256_cmpgt_epi8(px_s, thresh_vec);
			auto result = _mm256_andnot_si256(gt, set_v);
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), result);
		}
		for (; i < n; ++i)
			dst[i] = (src[i] <= threshold) * BitMatrix::SET_V;
#else
		auto dst = res.row(0).begin();
		for (auto src = _buffer.data(0, 0), end = _buffer.data(0, height()); src != end; ++src, ++dst)
			*dst = (*src <= threshold) * BitMatrix::SET_V;
#endif
	} else {
		auto processLine = [&res, threshold](int y, const auto* src, const int stride) {
			for (auto& dst : res.row(y)) {
				dst = (*src <= threshold) * BitMatrix::SET_V;
				src += stride;
			}
		};
		for (int y = 0; y < res.height(); ++y) {
			auto src = _buffer.data(0, y) + GreenIndex(_buffer.format());
			// Specialize the inner loop for strides 1 and 4 to support auto vectorization
			switch (_buffer.pixStride()) {
			case 1: processLine(y, src, 1); break;
			case 4: processLine(y, src, 4); break;
			default: processLine(y, src, _buffer.pixStride()); break;
			}
		}
	}

	return res;
}

BinaryBitmap::BinaryBitmap(const ImageView& buffer) : _cache(new Cache), _buffer(buffer) {}

BinaryBitmap::~BinaryBitmap() = default;

const BitMatrix* BinaryBitmap::getBitMatrix() const
{
	std::call_once(_cache->once, [&](){_cache->matrix = getBlackMatrix();});
	return _cache->matrix.get();
}

void BinaryBitmap::invert()
{
	if (_cache->matrix) {
		auto matrix = const_cast<BitMatrix*>(_cache->matrix.get());
		matrix->flipAll();
	}
	_inverted = !_inverted;
}

template <typename F>
void SumFilter(const BitMatrix& in, BitMatrix& out, F func)
{
	assert(in.height() >= 3);

	const auto* in0 = in.row(0).begin();
	const auto* in1 = in.row(1).begin();
	const auto* in2 = in.row(2).begin();

	for (auto *out1 = out.row(1).begin() + 1, *end = out.row(out.height() - 1).begin() - 1; out1 != end; ++in0, ++in1, ++in2, ++out1) {
		int sum = 0;
		for (int j = 0; j < 3; ++j)
			sum += in0[j] + in1[j] + in2[j];

		*out1 = func(sum);
	}
}

void BinaryBitmap::close()
{
	if (_cache->matrix) {
		auto& matrix = *const_cast<BitMatrix*>(_cache->matrix.get());
		BitMatrix tmp(matrix.width(), matrix.height());

		// dilate
		SumFilter(matrix, tmp, [](int sum) { return (sum > 0 * BitMatrix::SET_V) * BitMatrix::SET_V; });
		// erode
		SumFilter(tmp, matrix, [](int sum) { return (sum == 9 * BitMatrix::SET_V) * BitMatrix::SET_V; });
	}
	_closed = true;
}

} // ZXing
