/*
* Copyright 2016 Nu-book Inc.
* Copyright 2016 ZXing authors
* Copyright 2020 Axel Waggershauser
*/
// SPDX-License-Identifier: Apache-2.0

#include "GridSampler.h"

#ifdef PRINT_DEBUG
#include "LogMatrix.h"
#include "BitMatrixIO.h"
#endif

namespace ZXing {

#ifdef PRINT_DEBUG
LogMatrix log;
#endif

DetectorResult SampleGrid(const BitMatrix& image, int width, int height, const PerspectiveTransform& mod2Pix)
{
	return SampleGrid(image, width, height, {ROI{0, width, 0, height, mod2Pix}});
}

DetectorResult SampleGrid(const BitMatrix& image, int width, int height, const ROIs& rois)
{
#ifdef PRINT_DEBUG
	LogMatrix log;
	static int i = 0;
	LogMatrixWriter lmw(log, image, 5, "grid" + std::to_string(i++) + ".pnm");
#endif
	if (width <= 0 || height <= 0)
		return {};

	for (auto&& [x0, x1, y0, y1, mod2Pix] : rois) {
		// Precheck the corners of every roi to bail out early if the grid is "obviously" not completely inside the image
		auto isInside = [&mod2Pix = mod2Pix, &image](int x, int y) { return image.isIn(mod2Pix(centered(PointI(x, y)))); };
		if (!mod2Pix.isValid() || !isInside(x0, y0) || !isInside(x1 - 1, y0) || !isInside(x1 - 1, y1 - 1) || !isInside(x0, y1 - 1))
			return {};
	}

	BitMatrix res(width, height);
	for (auto&& [x0, x1, y0, y1, mod2Pix] : rois) {
		const auto _a11 = mod2Pix.a11, _a12 = mod2Pix.a12, _a13 = mod2Pix.a13;
		const auto _a21 = mod2Pix.a21, _a22 = mod2Pix.a22, _a23 = mod2Pix.a23;
		const auto _a31 = mod2Pix.a31, _a32 = mod2Pix.a32, _a33 = mod2Pix.a33;

		for (int y = y0; y < y1; ++y) {
			auto cy = float(y) + 0.5f;
			auto den0  = float(_a23) * cy + float(_a33);
			auto numX0 = float(_a21) * cy + float(_a31);
			auto numY0 = float(_a22) * cy + float(_a32);
			auto cx = float(x0) + 0.5f;
			auto den  = den0  + float(_a13) * cx;
			auto numX = numX0 + float(_a11) * cx;
			auto numY = numY0 + float(_a12) * cx;
			float imgW = float(image.width());
			float imgH = float(image.height());

			for (int x = x0; x < x1; ++x) {
				// Reciprocal trick: 1 div + 2 mul (~30cy) instead of 2 divs (~70cy).
				auto inv_den = 1.0f / den;
				auto px = numX * inv_den;
				auto py = numY * inv_den;

				// Direct float comparison avoids PointF construction + template overhead.
				if (px < 0.0f || px >= imgW || py < 0.0f || py >= imgH)
					return {};

#ifdef PRINT_DEBUG
				log(PointF(px, py), 3);
#endif
				if (image.get(PointI(static_cast<int>(px), static_cast<int>(py))))
					res.set(x, y);

				numX += _a11;
				numY += _a12;
				den  += _a13;
			}
		}
	}

#ifdef PRINT_DEBUG
	printf("width: %d, height: %d\n", width, height);
//	printf("%s", ToString(res).c_str());
#endif

	auto projectCorner = [&](PointI p) {
		for (auto&& [x0, x1, y0, y1, mod2Pix] : rois)
			if (x0 <= p.x && p.x <= x1 && y0 <= p.y && p.y <= y1)
				return PointI(mod2Pix(PointF(p)) + PointF(0.5, 0.5));

		return PointI();
	};

	return {std::move(res),
			{projectCorner({0, 0}), projectCorner({width, 0}), projectCorner({width, height}), projectCorner({0, height})}};
	}

} // ZXing
