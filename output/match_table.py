#!/usr/bin/env python3
"""Make the tabletop of the original photo look like the reference photo.

The reference (合照2.png) has a clean, naturally folded white tablecloth.
Its tabletop is warped onto the original (合照.jpg) with an ellipse-to-ellipse
affine map, colour-matched to the original cloth and blended with a feathered
mask. People, chairs and background always come from the original.
"""
import cv2
import numpy as np

SRC = "/workspace/.uploads/705e0813-e49e-41bf-9f53-7332f3e01494_合照.jpg"
REF = "/workspace/.uploads/72b347ce-9790-4cbf-96fc-60299006d8b3_合照2.png"
DST = "/workspace/output/table_like_ref.jpg"

# target tabletop ellipse (fractions of the original image)
T = dict(cx=0.615, cy=0.742, ax=0.216, ay=0.088)
# reference tabletop ellipse (fractions of the reference image)
R = dict(cx=0.630, cy=0.726, ax=0.215, ay=0.075)
EXTRA = [                       # leftover items just outside the target ellipse
    (0.436, 0.686, 0.030, 0.017),
    (0.470, 0.670, 0.022, 0.013),
]
FEATHER = 0.0022


def ellipse_mask(shape, e):
    h, w = shape
    xs = (np.arange(w, dtype=np.float32) - e["cx"] * w) / (e["ax"] * w)
    ys = (np.arange(h, dtype=np.float32) - e["cy"] * h) / (e["ay"] * h)
    gx, gy = np.meshgrid(xs, ys)
    return (gx ** 2 + gy ** 2) <= 1.0


def main():
    tgt = cv2.imdecode(np.fromfile(SRC, dtype=np.uint8), cv2.IMREAD_COLOR)
    ref = cv2.imdecode(np.fromfile(REF, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if ref.shape[2] == 4:
        ref = cv2.cvtColor(ref, cv2.COLOR_BGRA2BGR)
    th, tw = tgt.shape[:2]
    rh, rw = ref.shape[:2]

    # affine map: target pixel -> reference pixel
    sx = (R["ax"] * rw) / (T["ax"] * tw)
    sy = 0.85 * (R["ay"] * rh) / (T["ay"] * th)
    M = np.array([
        [sx, 0, R["cx"] * rw - sx * T["cx"] * tw],
        [0, sy, R["cy"] * rh + 0.15 * R["ay"] * rh - sy * T["cy"] * th],
    ], dtype=np.float32)
    warped = cv2.warpAffine(ref, M, (tw, th), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REFLECT)

    mask = ellipse_mask((th, tw), T)
    for ex, ey, eax, eay in EXTRA:
        mask |= ellipse_mask((th, tw), dict(cx=ex, cy=ey, ax=eax, ay=eay))

    # colour match the warped cloth to the original clean cloth
    hsv = cv2.cvtColor(tgt, cv2.COLOR_BGR2HSV)
    clean = ellipse_mask((th, tw), T) & (hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 178)
    core = ellipse_mask((th, tw), dict(cx=T["cx"], cy=T["cy"], ax=T["ax"] * 0.55,
                                       ay=T["ay"] * 0.55))
    matched = warped.astype(np.float32)
    for c in range(3):
        t_mean = float(tgt[:, :, c][clean].mean())
        w_mean = float(warped[:, :, c][core].mean())
        w_std = float(warped[:, :, c][core].std())
        t_std = float(tgt[:, :, c][clean].std())
        gain = t_mean / max(w_mean, 1.0)
        matched[:, :, c] = matched[:, :, c] * gain
        print(f"ch{c}: target mean {t_mean:.1f} std {t_std:.1f} | ref mean {w_mean:.1f} "
              f"std {w_std:.1f} | gain {gain:.3f}")
    matched = np.clip(matched, 0, 255)

    # --- remove hands/shadows that leaked in from the reference --------------
    whsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    defect = mask & ((whsv[:, :, 2] < 130) | (whsv[:, :, 1] > 60))
    defect = cv2.morphologyEx(defect.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((9, 9), np.uint8))
    defect = cv2.dilate(defect, np.ones((7, 7), np.uint8))

    # smooth cloth surface fitted on the original, used to patch the defects
    xs = (np.arange(tw, dtype=np.float32) - T["cx"] * tw) / (T["ax"] * tw)
    ys = (np.arange(th, dtype=np.float32) - T["cy"] * th) / (T["ay"] * th)
    gx, gy = np.meshgrid(xs, ys)
    terms = np.stack([np.ones_like(gx), gx, gy, gx * gx, gx * gy, gy * gy], axis=-1)
    A = terms[clean]
    surface = np.empty_like(matched)
    for c in range(3):
        values = tgt[:, :, c][clean].astype(np.float32)
        coef, *_ = np.linalg.lstsq(A, values, rcond=None)
        surface[:, :, c] = terms @ coef
    d_alpha = cv2.GaussianBlur(defect * 255, (0, 0), 9).astype(np.float32) / 255.0
    d_alpha = d_alpha[:, :, None]
    matched = matched * (1 - d_alpha) + np.clip(surface, 0, 255) * d_alpha

    alpha = cv2.GaussianBlur((mask.astype(np.uint8) * 255), (0, 0), tw * FEATHER)
    alpha = (alpha.astype(np.float32) / 255.0)[:, :, None]
    out = (matched * alpha + tgt.astype(np.float32) * (1 - alpha)).astype(np.uint8)

    cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(DST)
    cv2.imwrite("/workspace/output/table_like_ref_preview.jpg",
                cv2.resize(out, (1280, int(1280 * th / tw)), interpolation=cv2.INTER_AREA))
    crop = out[int(0.62 * th):int(0.88 * th), int(0.36 * tw):int(0.88 * tw)]
    cv2.imwrite("/workspace/output/table_like_ref_crop.jpg",
                cv2.resize(crop, (1400, int(1400 * crop.shape[0] / crop.shape[1]))))
    print("saved", DST)


if __name__ == "__main__":
    main()
