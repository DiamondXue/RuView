#!/usr/bin/env python3
"""Rebuild the tabletop of the dinner group photo as a clean tablecloth.

Instead of detecting individual dishes (white porcelain is hard to separate
from a white tablecloth), the whole tabletop ellipse is re-synthesised:
a smooth quadratic shading surface is fitted to the *clean* cloth pixels
inside the ellipse, then used to repaint the entire tabletop. Everything
outside the ellipse (people, chairs, walls) is left untouched.

Usage:
    python3 clean_table.py <input> [output] [--preview]
"""
import os
import sys

import cv2
import numpy as np

# --- tabletop ellipse, fractions of image size ------------------------------
TABLE_CX, TABLE_CY = 0.615, 0.742   # centre
TABLE_AX, TABLE_AY = 0.216, 0.088   # half axes
# extra patches for items sitting just outside the main ellipse (cx, cy, ax, ay)
EXTRA_REGIONS = [
    (0.436, 0.686, 0.030, 0.017),   # cups/chopsticks at the back-left rim
    (0.470, 0.670, 0.022, 0.013),   # small cup above the back rim
]
# --- clean-cloth pixel selection (HSV) --------------------------------------
CLOTH_SAT_MAX = 35
CLOTH_VAL_MIN = 178
FEATHER_FRAC = 0.0022               # gaussian sigma, fraction of width
NOISE_SCALE = 0.6                   # amount of restored cloth texture


def terms(x, y):
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)


def main():
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") \
        else "/workspace/output/clean_table_result.jpg"

    img = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Cannot read image: {src}")
    h, w = img.shape[:2]
    cx, cy = TABLE_CX * w, TABLE_CY * h
    ax, ay = TABLE_AX * w, TABLE_AY * h

    # normalised coordinates inside the ellipse bounding box
    xs = (np.arange(w, dtype=np.float32) - cx) / ax
    ys = (np.arange(h, dtype=np.float32) - cy) / ay
    gx, gy = np.meshgrid(xs, ys)
    inside = (gx ** 2 + gy ** 2) <= 1.0
    for ex, ey, eax, eay in EXTRA_REGIONS:
        px = (np.arange(w, dtype=np.float32) - ex * w) / (eax * w)
        py = (np.arange(h, dtype=np.float32) - ey * h) / (eay * h)
        exg, eyg = np.meshgrid(px, py)
        inside |= (exg ** 2 + eyg ** 2) <= 1.0

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    cloth = inside & (hsv[:, :, 1] < CLOTH_SAT_MAX) & (hsv[:, :, 2] > CLOTH_VAL_MIN)
    if cloth.sum() < 500:
        sys.exit("Not enough clean cloth pixels to fit the shading surface")

    A = terms(gx[cloth], gy[cloth])
    surface = np.empty_like(img, dtype=np.float32)
    residual_std = []
    full_terms = terms(gx, gy)
    for c in range(3):
        values = img[:, :, c][cloth].astype(np.float32)
        coef, *_ = np.linalg.lstsq(A, values, rcond=None)
        surface[:, :, c] = full_terms @ coef
        residual_std.append(float(np.std(values - A @ coef)))

    # restore a little texture so the area is not suspiciously flat
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 1, (h, w)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), max(1.0, w * 0.0006))
    for c in range(3):
        surface[:, :, c] += noise * min(residual_std[c], 6.0) * NOISE_SCALE
    surface = np.clip(surface, 0, 255)

    ellipse = (inside.astype(np.uint8) * 255)
    alpha = cv2.GaussianBlur(ellipse, (0, 0), w * FEATHER_FRAC).astype(np.float32) / 255.0
    alpha = alpha[:, :, None]
    out = (surface * alpha + img.astype(np.float32) * (1 - alpha)).astype(np.uint8)

    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(dst)
    preview = cv2.resize(out, (1280, int(1280 * h / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite("/workspace/output/clean_table_preview.jpg", preview)
    dbg = img.copy()
    cv2.ellipse(dbg, (int(cx), int(cy)), (int(ax), int(ay)), 0, 0, 360, (0, 0, 255),
                max(2, w // 1500))
    cv2.imwrite("/workspace/output/clean_table_region.jpg",
                cv2.resize(dbg, (1280, int(1280 * h / w)), interpolation=cv2.INTER_AREA))
    print(f"output : {dst}\npreview: /workspace/output/clean_table_preview.jpg")


if __name__ == "__main__":
    main()
