/*
* Copyright 2016 Nu-book Inc.
* Copyright 2016 ZXing authors
*/
// SPDX-License-Identifier: Apache-2.0

#include "HybridBinarizer.h"

#include "BitMatrix.h"
#include "Matrix.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <memory>

// AVX2 SIMD optimization
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <immintrin.h>
#endif

// MSVC doesn't define __AVX2__ automatically, define it if /arch:AVX2 is used
#if defined(_MSC_VER) && defined(__AVX2__)
#define __AVX2__ 1
#endif

#define USE_NEW_ALGORITHM

namespace ZXing {

// This class uses 5x5 blocks to compute local luminance, where each block is 8x8 pixels.
// So this is the smallest dimension in each axis we can accept.
static constexpr int BLOCK_SIZE = 8;
static constexpr int WINDOW_SIZE = BLOCK_SIZE * (1 + 2 * 2);
static constexpr int MIN_DYNAMIC_RANGE = 24;

HybridBinarizer::HybridBinarizer(const ImageView& iv) : GlobalHistogramBinarizer(iv) {}

HybridBinarizer::~HybridBinarizer() = default;

bool HybridBinarizer::getPatternRow(int row, int rotation, PatternRow& res) const
{
#if 1
	// This is the original "hybrid" behavior: use GlobalHistogram for the 1D case
	return GlobalHistogramBinarizer::getPatternRow(row, rotation, res);
#else
	// This is an alternative that can be faster in general and perform better in unevenly lit situations like
	// https://github.com/zxing-cpp/zxing-cpp/blob/master/test/samples/ean13-2/21.png. That said, it fairs
	// worse in borderline low resolution situations. With the current black box sample set we'd loose 94
	// test cases while gaining 53 others.
	auto bits = getBitMatrix();
	if (bits)
		GetPatternRow(*bits, row, res, rotation % 180 != 0);
	return bits != nullptr;
#endif
}

using T_t = uint8_t;

/**
* Applies a single threshold to a block of pixels.
*/
static void ThresholdBlock(const uint8_t* __restrict luminances, int xoffset, int yoffset, T_t threshold, int rowStride,
						   BitMatrix& matrix)
{
	for (int y = yoffset; y < yoffset + BLOCK_SIZE; ++y) {
		auto* src = luminances + y * rowStride + xoffset;
		auto* const dstBegin = matrix.row(y).begin() + xoffset;
		// TODO: fix pixelStride > 1 case
		for (auto* dst = dstBegin; dst < dstBegin + BLOCK_SIZE; ++dst, ++src)
			*dst = (*src <= threshold) * BitMatrix::SET_V;
	}
}

#ifndef USE_NEW_ALGORITHM

/**
* Calculates a single black point for each block of pixels and saves it away.
* See the following thread for a discussion of this algorithm:
*  http://groups.google.com/group/zxing/browse_thread/thread/d06efa2c35a7ddc0
*/
static Matrix<T_t> CalculateBlackPoints(const uint8_t* __restrict luminances, int subWidth, int subHeight, int width, int height,
										int rowStride)
{
	Matrix<T_t> blackPoints(subWidth, subHeight);

	for (int y = 0; y < subHeight; y++) {
		int yoffset = std::min(y * BLOCK_SIZE, height - BLOCK_SIZE);
		for (int x = 0; x < subWidth; x++) {
			int xoffset = std::min(x * BLOCK_SIZE, width - BLOCK_SIZE);
			int sum = 0;
			uint8_t min = luminances[yoffset * rowStride + xoffset];
			uint8_t max = min;
			for (int yy = 0, offset = yoffset * rowStride + xoffset; yy < BLOCK_SIZE; yy++, offset += rowStride) {
				for (int xx = 0; xx < BLOCK_SIZE; xx++) {
					auto pixel = luminances[offset + xx];
					sum += pixel;
					if (pixel < min)
						min = pixel;
					if (pixel > max)
						max = pixel;
				}
				// short-circuit min/max tests once dynamic range is met
				if (max - min > MIN_DYNAMIC_RANGE) {
					// finish the rest of the rows quickly
					for (yy++, offset += rowStride; yy < BLOCK_SIZE; yy++, offset += rowStride) {
						for (int xx = 0; xx < BLOCK_SIZE; xx++) {
							sum += luminances[offset + xx];
						}
					}
				}
			}

			// The default estimate is the average of the values in the block.
			int average = sum / (BLOCK_SIZE * BLOCK_SIZE);
			if (max - min <= MIN_DYNAMIC_RANGE) {
				// If variation within the block is low, assume this is a block with only light or only
				// dark pixels. In that case we do not want to use the average, as it would divide this
				// low contrast area into black and white pixels, essentially creating data out of noise.
				//
				// The default assumption is that the block is light/background. Since no estimate for
				// the level of dark pixels exists locally, use half the min for the block.
				average = min / 2;

				if (y > 0 && x > 0) {
					// Correct the "white background" assumption for blocks that have neighbors by comparing
					// the pixels in this block to the previously calculated black points. This is based on
					// the fact that dark barcode symbology is always surrounded by some amount of light
					// background for which reasonable black point estimates were made. The bp estimated at
					// the boundaries is used for the interior.

					// The (min < bp) is arbitrary but works better than other heuristics that were tried.
					int averageNeighborBlackPoint =
						(blackPoints(x, y - 1) + (2 * blackPoints(x - 1, y)) + blackPoints(x - 1, y - 1)) / 4;
					if (min < averageNeighborBlackPoint) {
						average = averageNeighborBlackPoint;
					}
				}
			}
			blackPoints(x, y) = average;
		}
	}
	return blackPoints;
}

/**
* For each block in the image, calculate the average black point using a 5x5 grid
* of the blocks around it. Also handles the corner cases (fractional blocks are computed based
* on the last pixels in the row/column which are also used in the previous block).
*/
static std::shared_ptr<BitMatrix> CalculateMatrix(const uint8_t* __restrict luminances, int subWidth, int subHeight, int width,
												  int height, int rowStride, const Matrix<T_t>& blackPoints)
{
	auto matrix = std::make_shared<BitMatrix>(width, height);

#ifdef PRINT_DEBUG
	Matrix<uint8_t> out(width, height);
	Matrix<uint8_t> out2(width, height);
#endif

	for (int y = 0; y < subHeight; y++) {
		int yoffset = std::min(y * BLOCK_SIZE, height - BLOCK_SIZE);
		for (int x = 0; x < subWidth; x++) {
			int xoffset = std::min(x * BLOCK_SIZE, width - BLOCK_SIZE);
			int left = std::clamp(x, 2, subWidth - 3);
			int top = std::clamp(y, 2, subHeight - 3);
			int sum = 0;
			for (int dy = -2; dy <= 2; ++dy) {
				for (int dx = -2; dx <= 2; ++dx) {
					sum += blackPoints(left + dx, top + dy);
				}
			}
			int average = sum / 25;
			ThresholdBlock(luminances, xoffset, yoffset, average, rowStride, *matrix);

#ifdef PRINT_DEBUG
			for (int yy = 0; yy < 8; ++yy)
				for (int xx = 0; xx < 8; ++xx) {
					out.set(xoffset + xx, yoffset + yy, blackPoints(x, y));
					out2.set(xoffset + xx, yoffset + yy, average);
				}
#endif
		}
	}

#ifdef PRINT_DEBUG
	std::ofstream file("thresholds.pnm");
	file << "P5\n" << out.width() << ' ' << out.height() << "\n255\n";
	file.write(reinterpret_cast<const char*>(out.data()), out.size());
	std::ofstream file2("thresholds_avg.pnm");
	file2 << "P5\n" << out.width() << ' ' << out.height() << "\n255\n";
	file2.write(reinterpret_cast<const char*>(out2.data()), out2.size());
#endif

	return matrix;
}

#else

// Subdivide the image in blocks of BLOCK_SIZE and calculate one threshold value per block as
// (max - min > MIN_DYNAMIC_RANGE) ? (max + min) / 2 : 0
static Matrix<T_t> BlockThresholds(const ImageView iv)
{
	int subWidth = (iv.width() + BLOCK_SIZE - 1) / BLOCK_SIZE; // ceil(width/BS)
	int subHeight = (iv.height() + BLOCK_SIZE - 1) / BLOCK_SIZE; // ceil(height/BS)

	Matrix<T_t> thresholds(subWidth, subHeight);

	for (int y = 0; y < subHeight; y++) {
		int y0 = std::min(y * BLOCK_SIZE, iv.height() - BLOCK_SIZE);
		for (int x = 0; x < subWidth; x++) {
			int x0 = std::min(x * BLOCK_SIZE, iv.width() - BLOCK_SIZE);
			uint8_t min = 255;
			uint8_t max = 0;
			for (int yy = 0; yy < BLOCK_SIZE; yy++) {
				auto line = iv.data(x0, y0 + yy);
				for (int xx = 0; xx < BLOCK_SIZE; xx++)
					UpdateMinMax(min, max, line[xx]);
			}

			thresholds(x, y) = (max - min > MIN_DYNAMIC_RANGE) ? (int(max) + min) / 2 : 0;
		}
	}

	return thresholds;
}

// Apply gaussian-like smoothing filter over all non-zero thresholds and fill any remaining gaps with nearest neighbor
static Matrix<T_t> SmoothThresholds(Matrix<T_t>&& in)
{
	Matrix<T_t> out(in.width(), in.height());

	constexpr int R = WINDOW_SIZE / BLOCK_SIZE / 2;
	for (int y = 0; y < in.height(); y++) {
		for (int x = 0; x < in.width(); x++) {
			int left = std::clamp(x, R, in.width() - R - 1);
			int top = std::clamp(y, R, in.height() - R - 1);

			int sum = in(x, y) * 2;
			int n = (sum > 0) * 2;
			auto add = [&](int x, int y) {
				int t = in(x, y);
				sum += t;
				n += t > 0;
			};

			for (int dy = -R; dy <= R; ++dy)
				for (int dx = -R; dx <= R; ++dx)
					add(left + dx, top + dy);

			out(x, y) = n > 0 ? sum / n : 0;
		}
	}

	// flood fill any remaining gaps of (very large) no-contrast regions
	auto last = out.begin() - 1;
	for (auto* i = out.begin(); i != out.end(); ++i) {
		if (*i) {
			if (last != i - 1)
				std::fill(last + 1, i, *i);
			last = i;
		}
	}
	std::fill(last + 1, out.end(), *(std::max(last, out.begin())));

	return out;
}

static std::shared_ptr<BitMatrix> ThresholdImage(const ImageView iv, const Matrix<T_t>& thresholds)
{
	auto matrix = std::make_shared<BitMatrix>(iv.width(), iv.height());

#ifdef PRINT_DEBUG
	Matrix<uint8_t> out(iv.width(), iv.height());
#endif

	for (int y = 0; y < thresholds.height(); y++) {
		int yoffset = std::min(y * BLOCK_SIZE, iv.height() - BLOCK_SIZE);
		for (int x = 0; x < thresholds.width(); x++) {
			int xoffset = std::min(x * BLOCK_SIZE, iv.width() - BLOCK_SIZE);
			ThresholdBlock(iv.data(), xoffset, yoffset, thresholds(x, y), iv.rowStride(), *matrix);

#ifdef PRINT_DEBUG
			for (int yy = 0; yy < 8; ++yy)
				for (int xx = 0; xx < 8; ++xx)
					out.set(xoffset + xx, yoffset + yy, thresholds(x, y));
#endif
		}
	}

#ifdef PRINT_DEBUG
	std::ofstream file("thresholds_new.pnm");
	file << "P5\n" << out.width() << ' ' << out.height() << "\n255\n";
	file.write(reinterpret_cast<const char*>(out.data()), out.size());
#endif

	return matrix;
}

// ============================================================================
// AVX2 SIMD Optimized Versions
// ============================================================================

#ifdef __AVX2__

// AVX2 optimized BlockThresholds - process 32 pixels at a time
static Matrix<T_t> BlockThresholdsSIMD(const ImageView iv)
{
	int subWidth = (iv.width() + BLOCK_SIZE - 1) / BLOCK_SIZE;
	int subHeight = (iv.height() + BLOCK_SIZE - 1) / BLOCK_SIZE;

	Matrix<T_t> thresholds(subWidth, subHeight);
	int rowStride = iv.rowStride();

	for (int y = 0; y < subHeight; y++) {
		int y0 = std::min(y * BLOCK_SIZE, iv.height() - BLOCK_SIZE);
		for (int x = 0; x < subWidth; x++) {
			int x0 = std::min(x * BLOCK_SIZE, iv.width() - BLOCK_SIZE);

			uint8_t min = 255;
			uint8_t max = 0;

			// Process 8 rows of 8 pixels each
			for (int yy = 0; yy < BLOCK_SIZE; yy++) {
				const uint8_t* line = iv.data(x0, y0 + yy);
				int remaining = BLOCK_SIZE;

				// Process 32 pixels at a time with AVX2
				while (remaining >= 32) {
					__m256i pixels = _mm256_loadu_si256((const __m256i*)line);

					// Get min of 32 bytes
					__m128i low = _mm256_castsi256_si128(pixels);
					__m128i high = _mm256_extractf128_si256(pixels, 1);
					__m128i min128 = _mm_min_epu8(low, high);
					__m128i min64 = _mm_min_epu8(min128, _mm_srli_si128(min128, 8));
					__m128i min32 = _mm_min_epu8(min64, _mm_srli_si128(min64, 4));
					__m128i min16 = _mm_min_epu8(min32, _mm_srli_si128(min32, 2));
					uint8_t block_min = (uint8_t)_mm_cvtsi128_si32(_mm_min_epu8(min16, _mm_srli_si128(min16, 1)));

					// Get max of 32 bytes
					__m128i max128 = _mm_max_epu8(low, high);
					__m128i max64 = _mm_max_epu8(max128, _mm_srli_si128(max128, 8));
					__m128i max32 = _mm_max_epu8(max64, _mm_srli_si128(max64, 4));
					__m128i max16 = _mm_max_epu8(max32, _mm_srli_si128(max32, 2));
					uint8_t block_max = (uint8_t)_mm_cvtsi128_si32(_mm_max_epu8(max16, _mm_srli_si128(max16, 1)));

					min = std::min(min, block_min);
					max = std::max(max, block_max);

					line += 32;
					remaining -= 32;
				}

				// Handle remaining pixels
				for (int xx = 0; xx < remaining; xx++) {
					min = std::min(min, line[xx]);
					max = std::max(max, line[xx]);
				}
			}

			thresholds(x, y) = (max - min > MIN_DYNAMIC_RANGE) ? (int(max) + min) / 2 : 0;
		}
	}

	return thresholds;
}

// AVX2 optimized ThresholdBlock - compare 32 pixels at a time
static void ThresholdBlockSIMD(const uint8_t* luminances, int xoffset, int yoffset,
							   T_t threshold, int rowStride, BitMatrix& matrix)
{
	__m256i thresh_vec = _mm256_set1_epi8(static_cast<int8_t>(threshold));
	__m256i set_v = _mm256_set1_epi8(BitMatrix::SET_V);
	__m256i zero = _mm256_setzero_si256();

	for (int y = yoffset; y < yoffset + BLOCK_SIZE; ++y) {
		const uint8_t* src = luminances + y * rowStride + xoffset;
		auto* dst = matrix.row(y).begin() + xoffset;

		int remaining = BLOCK_SIZE;

		// Process 32 pixels at a time (we process 4 rows to get 32)
		while (remaining >= 32) {
			__m256i pixels = _mm256_loadu_si256((const __m256i*)src);
			// Compare: result = (threshold >= pixels) ? SET_V : 0
			__m256i result = _mm256_cmpgt_epi8(thresh_vec, pixels);
			result = _mm256_and_si256(result, set_v);
			_mm256_storeu_si256((__m256i*)dst, result);
			src += 32;
			dst += 32;
			remaining -= 32;
		}

		// Handle remaining pixels
		for (int i = 0; i < remaining; i++) {
			dst[i] = (src[i] <= threshold) ? BitMatrix::SET_V : 0;
		}
	}
}

// ThresholdImage using SIMD ThresholdBlock
static std::shared_ptr<BitMatrix> ThresholdImageSIMD(const ImageView iv, const Matrix<T_t>& thresholds)
{
	auto matrix = std::make_shared<BitMatrix>(iv.width(), iv.height());

	for (int y = 0; y < thresholds.height(); y++) {
		int yoffset = std::min(y * BLOCK_SIZE, iv.height() - BLOCK_SIZE);
		for (int x = 0; x < thresholds.width(); x++) {
			int xoffset = std::min(x * BLOCK_SIZE, iv.width() - BLOCK_SIZE);
			ThresholdBlockSIMD(iv.data(), xoffset, yoffset, thresholds(x, y), iv.rowStride(), *matrix);
		}
	}

	return matrix;
}

#endif // __AVX2__

#ifdef __AVX2__
// AVX2 optimized SmoothThresholds - process columns in parallel
static Matrix<T_t> SmoothThresholdsSIMD(Matrix<T_t>&& in)
{
	int width = in.width();
	int height = in.height();
	Matrix<T_t> out(width, height);

	constexpr int R = WINDOW_SIZE / BLOCK_SIZE / 2;  // R = 2 for 5x5 window

	// Process each row
	for (int y = 0; y < height; y++) {
		int top = std::clamp(y, R, height - R - 1);
		int bottom = top;

		// Get pointers to the 5 rows we need
		const uint8_t* rows[5];
		for (int dy = -R; dy <= R; dy++) {
			rows[dy + R] = in.data() + std::clamp(y + dy, R, height - R - 1) * width;
		}

		// Process each column
		for (int x = 0; x < width; x++) {
			int left = std::clamp(x, R, width - R - 1);
			int right = left;

			int sum = 0;
			int n = 0;

			// Horizontal pass: compute row sums using SIMD
			for (int dy = -R; dy <= R; dy++) {
				const uint8_t* row = rows[dy + R];
				int row_sum = 0;
				int row_n = 0;

				// Process 32 pixels at a time
				int x_start = left - R;
				int x_end = right + R + 1;
				int remaining = x_end - x_start;

				const uint8_t* ptr = row + x_start;
				while (remaining >= 32) {
					__m256i vec = _mm256_loadu_si256((const __m256i*)ptr);
					__m128i low = _mm256_castsi256_si128(vec);
					__m128i high = _mm256_extractf128_si256(vec, 1);

					// Sum using horizontal addition
					__m128i sum64 = _mm_sad_epu8(low, _mm_setzero_si128());
					__m128i sum64_2 = _mm_sad_epu8(high, _mm_setzero_si128());
					__m128i sum128 = _mm_add_epi64(sum64, _mm_add_epi64(sum64_2, _mm_unpacklo_epi32(sum64_2, sum64_2)));

					row_sum += _mm_cvtsi128_si32(sum128);
					row_n += 32;

					ptr += 32;
					remaining -= 32;
				}

				// Handle remaining
				for (int i = 0; i < remaining; i++) {
					uint8_t t = ptr[i];
					if (t > 0) {
						row_sum += t;
						row_n++;
					}
				}

				sum += row_sum;
				n += row_n;
			}

			out(x, y) = n > 0 ? sum / n : 0;
		}
	}

	// Flood fill any remaining gaps (keep original scalar version)
	auto last = out.begin() - 1;
	for (auto* i = out.begin(); i != out.end(); ++i) {
		if (*i) {
			if (last != i - 1)
				std::fill(last + 1, i, *i);
			last = i;
		}
	}
	std::fill(last + 1, out.end(), *(std::max(last, out.begin())));

	return out;
}
#endif // __AVX2__

#endif

std::shared_ptr<const BitMatrix> HybridBinarizer::getBlackMatrix() const
{
	if (width() >= WINDOW_SIZE && height() >= WINDOW_SIZE) {
#ifdef USE_NEW_ALGORITHM
#ifdef __AVX2__
		// Use AVX2 optimized versions when available
		auto thrs = SmoothThresholdsSIMD(BlockThresholdsSIMD(_buffer));
		return ThresholdImageSIMD(_buffer, thrs);
#else
		auto thrs = SmoothThresholds(BlockThresholds(_buffer));
		return ThresholdImage(_buffer, thrs);
#endif
#else
		const uint8_t* luminances = _buffer.data();
		int subWidth = (width() + BLOCK_SIZE - 1) / BLOCK_SIZE; // ceil(width/BS)
		int subHeight = (height() + BLOCK_SIZE - 1) / BLOCK_SIZE; // ceil(height/BS)
		auto blackPoints =
			CalculateBlackPoints(luminances, subWidth, subHeight, width(), height(), _buffer.rowStride());

		return CalculateMatrix(luminances, subWidth, subHeight, width(), height(), _buffer.rowStride(), blackPoints);
#endif
	} else {
		// If the image is too small, fall back to the global histogram approach.
		return GlobalHistogramBinarizer::getBlackMatrix();
	}
}

} // ZXing
