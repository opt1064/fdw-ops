"""RGB-only bead continuity check for the calibrated, colour-contrasted PoC station."""
import math

import numpy as np


N = 180
STEP_DEG = 360 / N
RADIUS_MM = 52.5
# PoC scoring scale, not an acceptance standard for manufactured welds.
GAP_SCALE_MM = 40.


def _geometry(image, camera):
    if (not isinstance(image, np.ndarray) or image.shape != (540, 960, 3)
            or image.dtype != np.uint8 or tuple(camera["size_px"]) != (960, 540)):
        raise ValueError("expected a 960x540 RGB frame")
    x, y, z = np.asarray(camera["center_camera_m"], float)
    f = float(camera["focal_px"])
    if not (abs(x) < .003 and abs(y) < .003 and .928 < -z < .938 and 2900 < f < 3050):
        raise ValueError("inspection geometry outside calibrated envelope")
    scale = f/(-z-.05285)
    return 479.5+x*scale, round(269.5-y*scale), scale/1000.


def decode_index(image, camera):
    """Read the independent optical encoder from the same RGB exposure."""
    x, y, ppm = _geometry(image, camera)
    centers = np.rint(x+ppm*(47.+7.*(np.arange(10)+.5))).astype(int)
    codes = np.array([np.median(image[y-1:y+2, i-5:i+6]) for i in centers])
    bright, dark = codes[:2]
    threshold = (bright+dark)*.5
    if bright-dark < 95 or np.min(abs(codes[2:]-threshold)) < .2*(bright-dark):
        raise ValueError("index band missing or ambiguous")
    index = sum(1 << j for j, bit in enumerate(codes[2:]) if bit > threshold)
    if index >= N:
        raise ValueError("invalid optical sector")
    return index


def measure(image, camera):
    """Check both flanks of the pipe before searching for a copper-coloured ridge."""
    idx = decode_index(image, camera)
    cx, cy, ppm = _geometry(image, camera)
    x = round(cx)
    # Five rows are approximately 1.6 degrees at the near surface.
    strip = image[cy-2:cy+3, x-60:x+61].astype(float)
    red, green, blue = strip.transpose(2, 0, 1)
    pipe = (blue > red+30) & (green > red+20) & (blue > 48)
    if min(pipe[:, :30].mean(), pipe[:, -30:].mean()) < .93:
        raise ValueError("pipe absent or occluded near seam")
    ridge = (red > 90) & (red > 1.18*green) & (green > 1.2*blue)
    if np.mean(pipe | ridge) < .94:
        raise ValueError("unreliable exposure at seam")
    profile = np.count_nonzero(ridge, axis=0) >= 3
    pixels = np.flatnonzero(profile)
    if len(pixels) and (pixels[-1]-pixels[0]+1-len(pixels) > 2
                        or abs(pixels.mean()-60) > 12 or len(pixels) > 34):
        raise ValueError("misaligned or fragmented seam response")
    return dict(sector=idx, rotation_deg=idx*STEP_DEG, width_px=len(pixels),
                apparent_width_mm=float(len(pixels)/ppm), gap=len(pixels) < 10,
                sample_x_px=x, sample_y_px=cy)


def summarize(observations):
    """Each exposure contributes one distinct two-degree strip on the circumference."""
    if (len(observations) != N or any(type(r["sector"]) is not int or r["sector"] != i
            or type(r["width_px"]) is not int or not 0 <= r["width_px"] <= 34
            or r["gap"] is not (r["width_px"] < 10)
            or not 0. <= r["apparent_width_mm"] <= 12. for i, r in enumerate(observations))):
        raise ValueError("invalid, missing or repeated optical evidence")
    missing = np.array([r["gap"] for r in observations], bool)
    widths = [r["apparent_width_mm"] for r in observations if not r["gap"]]
    # Circular run length, including defects straddling zero.
    longest = run = 0
    for flag in np.tile(missing, 2):
        run = run+1 if flag else 0
        longest = max(longest, run)
    count = int(missing.sum())
    sector_mm = math.tau*RADIUS_MM/N
    gap_mm = count*sector_mm
    return dict(valid=True, score=max(0., 1.-gap_mm/GAP_SCALE_MM),
                reason="bead_discontinuity" if count else "continuous_visible_bead",
                coverage_deg=360., sectors=N, missing_sectors=count, gap_deg=count*STEP_DEG,
                gap_mm=gap_mm, longest_gap_mm=min(N, longest)*sector_mm,
                resolution_mm=sector_mm, median_apparent_width_mm=float(np.median(widths)) if widths else None)
