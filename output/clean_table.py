#!/usr/bin/env python3
"""Remove dishes/food from the table in the dinner group photo.

Usage:
    python3 clean_table.py <input_image> [output_image]

If <input_image> is omitted, the first image found in /workspace/.uploads is used.
Outputs:
    <output>            cleaned image
    <output>.mask.png   debug view of the detected food mask
"""
import glob
import os
import sys

import cv2
import numpy as np

# --- tuning constants (fractions of image size, so they scale) -------------
TABLE_CX, TABLE_CY = 0.62, 0.80   # centre of the round tabletop
TABLE_AX, TABLE_AY = 0.42, 0.20   # half axes of the tabletop ellipse
SAT_THRESH = 55                  # HSV saturation above this = coloured food
VAL_THRESH = 95                  # HSV value below this = dark objects/food
DILATE_PX = 5                    # grow mask to cover plate rims/shadows
INPAINT_RADIUS = 5


def build_masks(img):
    h, w = img.shape[:2]
    ellipse = np.zeros((h, w), np.uint8)
    cv2.ellipse(
        ellipse, (int(TABLE_CX * w), int(TABLE_CY * h)),
        (int(TABLE_AX * w), int(TABLE_AY * h)), 0, 0, 360, 255, -1,
    )

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    food = (((sat > SAT_THRESH) | (val < VAL_THRESH)) & (ellipse > 0)).astype(np.uint8) * 255
    food = cv2.morphologyEx(food, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    food = cv2.dilate(food, np.ones((DILATE_PX, DILATE_PX), np.uint8))
    food = cv2.bitwise_and(food, ellipse)
    return food, ellipse


def clean(img):
    mask, _ = build_masks(img)
    cleaned = cv2.inpaint(img, mask, INPAINT_RADIUS, cv2.INPAINT_TELEA)
    # feather the seam so the retouched area blends into the tablecloth
    alpha = cv2.GaussianBlur(mask, (0, 0), 3).astype(np.float32) / 255.0
    alpha = cv2.merge([alpha] * 3)
    out = (cleaned.astype(np.float32) * alpha + img.astype(np.float32) * (1 - alpha)).astype(np.uint8)
    return out, mask


def main():
    if len(sys.argv) > 1:
        src = sys.argv[1]
    else:
        cands = sorted(glob.glob("/workspace/.uploads/*"))
        cands = [p for p in cands if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
        if not cands:
            sys.exit("No image given and nothing found in /workspace/.uploads")
        src = cands[0]

    dst = sys.argv[2] if len(sys.argv) > 2 else "/workspace/output/clean_table_result.jpg"

    raw = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw is None:
        sys.exit(f"Cannot read image: {src}")

    out, mask = clean(raw)
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(dst)
    cv2.imwrite(dst + ".mask.png", mask)
    print(f"input : {src}\noutput: {dst}\nmask  : {dst}.mask.png")


if __name__ == "__main__":
    main()
