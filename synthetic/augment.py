"""Realistic visual degradations for synthetic Tunisian invoices.

Implements native Pillow/NumPy/OpenCV degradations (wet stamps, signatures,
smartphone perspective, shadows, carbon-copy paper, sensor noise, JPEG artifacts)
with an optional Augraphy adapter enabled automatically when installed.
"""

from __future__ import annotations

import io
import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _load_stamp_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _multiply_stamp_with_texture(
    base_img: Image.Image,
    stamp_rgba: Image.Image,
    rng: random.Random,
) -> Image.Image:
    """Apply uneven rubber-stamp ink pressure texture and multiply-blend over the document."""
    base_arr = np.asarray(base_img.convert("RGB"), dtype=np.float32) / 255.0
    stamp_arr = np.asarray(stamp_rgba, dtype=np.float32) / 255.0
    alpha = stamp_arr[:, :, 3]
    if float(alpha.max()) == 0.0:
        return base_img

    h, w = alpha.shape
    np_rng = np.random.default_rng(rng.randint(0, 10**6))
    # Coarse pressure drop + fine ink grain (simulates uneven rubber-stamp contact)
    coarse = np_rng.uniform(0.45, 1.0, size=(max(4, h // 48), max(4, w // 48))).astype(np.float32)
    coarse_img = Image.fromarray((coarse * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR)
    coarse_mask = np.asarray(coarse_img, dtype=np.float32) / 255.0
    fine_mask = np_rng.uniform(0.65, 1.0, size=(h, w)).astype(np.float32)

    textured_alpha = np.clip(alpha * coarse_mask * fine_mask, 0.0, 0.85)[:, :, None]
    ink_rgb = stamp_arr[:, :, :3]
    # Multiply blend preserves dark printed numbers underneath translucent blue/red stamp ink
    blended = base_arr * (1.0 - textured_alpha) + (base_arr * ink_rgb) * textured_alpha
    return Image.fromarray(np.clip(blended * 255.0, 0, 255).astype(np.uint8))


def _add_wet_stamp(
    img: Image.Image,
    rng: random.Random,
    *,
    supplier_mf: str | None = None,
) -> Image.Image:
    """Overlay a realistic translucent blue/red Tunisian wet stamp with uneven ink texture."""
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    # Blue, indigo, red, or dark-ink stamp colors
    color = rng.choice(
        [
            (20, 55, 185, 220),
            (30, 45, 155, 215),
            (185, 28, 38, 210),
            (40, 40, 50, 195),
        ]
    )
    # Occasionally overlap closer to totals/MF to harden OCR robustness
    cx = rng.randint(int(w * 0.35), int(w * 0.82))
    cy = rng.randint(int(h * 0.58), int(h * 0.88))
    font_lg = _load_stamp_font(max(13, int(w * 0.015)))
    font_sm = _load_stamp_font(max(11, int(w * 0.012)))
    mf_label = (supplier_mf or "MF: 1234567/A/M/000")[:26]
    rc_label = f"RC: B{rng.randint(10000000, 99999999)}"
    tel_label = f"Tél: 71 {rng.randint(100,999)} {rng.randint(100,999)}"

    shape_roll = rng.random()
    if shape_roll < 0.50:
        # Rectangular Tunisian company stamp (multi-line)
        rw = rng.randint(int(w * 0.22), int(w * 0.30))
        rh = rng.randint(int(h * 0.065), int(h * 0.095))
        box = [cx - rw // 2, cy - rh // 2, cx + rw // 2, cy + rh // 2]
        draw.rectangle(box, outline=color, width=3)
        draw.rectangle([box[0] + 5, box[1] + 5, box[2] - 5, box[3] - 5], outline=color, width=1)
        x_txt = box[0] + 12
        y_txt = box[1] + 10
        draw.text((x_txt, y_txt), "STE DISTRIBUTION TUNISIE", fill=color, font=font_lg)
        draw.text((x_txt, y_txt + int(rh * 0.28)), mf_label, fill=color, font=font_sm)
        draw.text((x_txt, y_txt + int(rh * 0.52)), f"{rc_label}  {tel_label}", fill=color, font=font_sm)
    elif shape_roll < 0.82:
        # Circular stamp
        r = rng.randint(int(w * 0.065), int(w * 0.095))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=3)
        draw.ellipse([cx - r + 7, cy - r + 7, cx + r - 7, cy + r - 7], outline=color, width=1)
        draw.text((cx - int(r * 0.55), cy - int(r * 0.32)), "TUNISIE", fill=color, font=font_lg)
        draw.text((cx - int(r * 0.72), cy + 2), mf_label[:16], fill=color, font=font_sm)
    else:
        # Triangular stamp
        r = rng.randint(int(w * 0.065), int(w * 0.095))
        tri = [(cx, cy - r), (cx - r, cy + int(r * 0.6)), (cx + r, cy + int(r * 0.6))]
        draw.polygon(tri, outline=color, width=3)
        draw.text((cx - int(r * 0.35), cy - 4), "SARL", fill=color, font=font_lg)
        draw.text((cx - int(r * 0.55), cy + int(r * 0.22)), mf_label[:14], fill=color, font=font_sm)

    angle = rng.uniform(-22.0, 22.0)
    overlay = overlay.rotate(angle, resample=Image.Resampling.BICUBIC, center=(cx, cy))
    return _multiply_stamp_with_texture(img, overlay, rng)


def _add_signature(img: Image.Image, rng: random.Random) -> Image.Image:
    """Draw a synthetic ink signature scribble near the footer."""
    draw = ImageDraw.Draw(img)
    w, h = img.size
    x0 = rng.randint(int(w * 0.55), int(w * 0.80))
    y0 = rng.randint(int(h * 0.78), int(h * 0.92))
    ink = rng.choice([(18, 35, 120), (25, 25, 35)])

    pts: list[tuple[int, int]] = []
    x, y = x0, y0
    for step in range(18):
        x += rng.randint(-8, 16)
        y += int(math.sin(step * 0.9) * rng.randint(4, 14)) + rng.randint(-4, 4)
        pts.append((max(0, min(w - 1, x)), max(0, min(h - 1, y))))
    draw.line(pts, fill=ink, width=rng.choice([2, 3]))
    return img


def _add_shadow_gradient(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Simulate uneven smartphone lighting / directional shadow."""
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx /= max(1, w)
    yy /= max(1, h)
    angle = rng.uniform(0, 2 * math.pi)
    grad = math.cos(angle) * (xx - 0.5) + math.sin(angle) * (yy - 0.5)
    strength = rng.uniform(0.10, 0.28)
    factor = np.clip(1.0 - strength * (grad + 0.5), 0.65, 1.05)[:, :, None]
    return np.clip(arr.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def _add_carbon_paper_tint(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Simulate pale yellow/pink/blue carbon-copy invoice book paper with grain."""
    tint = np.array(
        rng.choice(
            [
                [1.00, 0.98, 0.88],  # pale yellow carbon copy
                [0.99, 0.92, 0.93],  # pale pink carbon copy
                [0.92, 0.96, 1.00],  # pale blue carbon copy
            ]
        ),
        dtype=np.float32,
    )
    out = arr.astype(np.float32) * tint[None, None, :]
    noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, 5.0, size=arr.shape)
    return np.clip(out + noise, 0, 255).astype(np.uint8)


def _add_perspective_and_noise(arr: np.ndarray, rng: random.Random, *, strong: bool) -> np.ndarray:
    h, w = arr.shape[:2]
    try:
        import cv2

        jitter = int(min(h, w) * (0.035 if strong else 0.012))
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32(
            [
                [rng.randint(0, jitter), rng.randint(0, jitter)],
                [w - rng.randint(0, jitter), rng.randint(0, jitter)],
                [w - rng.randint(0, jitter), h - rng.randint(0, jitter)],
                [rng.randint(0, jitter), h - rng.randint(0, jitter)],
            ]
        )
        mat = cv2.getPerspectiveTransform(src, dst)
        arr = cv2.warpPerspective(
            arr,
            mat,
            (w, h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(225, 225, 222),
        )
    except ImportError:
        pass

    sigma = rng.uniform(5.0, 12.0) if strong else rng.uniform(1.5, 4.0)
    noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, sigma, size=arr.shape)
    return np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _apply_jpeg_compression(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


_AUGRAPHY_DISABLED = False


def _try_augraphy(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Optional Augraphy pass when installed and compatible with current Python/Numba."""
    global _AUGRAPHY_DISABLED
    if _AUGRAPHY_DISABLED:
        return arr
    try:
        from augraphy import AugraphyPipeline, BadPhotoCopy, DirtyRollers, Folding  # type: ignore

        pipeline = AugraphyPipeline(
            ink_phase=[],
            paper_phase=[Folding(p=0.35), DirtyRollers(p=0.25)],
            post_phase=[BadPhotoCopy(p=0.35)],
        )
        out = pipeline(arr)
        return out if isinstance(out, np.ndarray) else arr
    except Exception:
        # Gracefully fall back to native OpenCV/Pillow degradations (e.g. Numba incompatibility on Python 3.13+)
        _AUGRAPHY_DISABLED = True
        return arr


def _add_watermark(img: Image.Image, rng: random.Random) -> Image.Image:
    """Overlay a translucent diagonal DUPLICATA / COPIE watermark (e.g. TTN invoices)."""
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size
    label = rng.choice(["DUPLICATA", "COPIE CONFORME", "PAYE"])
    # Draw repeated diagonal band in light gray
    for offset in (-80, 0, 80):
        draw.text((w // 3, h // 2 + offset), label, fill=(130, 130, 130, 65))
    overlay = overlay.rotate(rng.uniform(28.0, 42.0), resample=Image.Resampling.BICUBIC)
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def _add_highlighter_streak(img: Image.Image, rng: random.Random) -> Image.Image:
    """Add a translucent orange/yellow highlighter mark over a random line area."""
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size
    x1 = rng.randint(int(w * 0.45), int(w * 0.70))
    y1 = rng.randint(int(h * 0.35), int(h * 0.65))
    color = rng.choice([(255, 165, 60, 75), (255, 240, 70, 80)])
    draw.rectangle([x1, y1, min(w - 10, x1 + int(w * 0.18)), y1 + rng.randint(16, 26)], fill=color)
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def _add_smartphone_color_cast(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Simulate cool blue or dim indoor smartphone white-balance cast."""
    cast = np.array(
        rng.choice(
            [
                [0.78, 0.94, 1.05],  # cool fluorescent blue cast (like OXTEK photo)
                [0.72, 0.72, 0.70],  # dim low-light smartphone photo
                [1.02, 0.97, 0.90],  # warm tungsten indoor cast
            ]
        ),
        dtype=np.float32,
    )
    return np.clip(arr.astype(np.float32) * cast[None, None, :], 0, 255).astype(np.uint8)


def apply_degradation(
    image: Image.Image,
    *,
    profile: str = "light_scan",
    seed: int = 42,
    supplier_mf: str | None = None,
    use_augraphy: bool = True,
) -> Image.Image:
    """Apply realistic Tunisian invoice visual degradations according to profile."""
    rng = random.Random(seed)
    img = image.convert("RGB")

    if profile == "clean":
        if rng.random() < 0.35:
            img = _add_wet_stamp(img, rng, supplier_mf=supplier_mf)
        if rng.random() < 0.15:
            img = _add_watermark(img, rng)
        return img

    # Wet stamp + optional handwritten signature + optional DUPLICATA watermark
    if rng.random() < 0.75:
        img = _add_wet_stamp(img, rng, supplier_mf=supplier_mf)
    if rng.random() < 0.55:
        img = _add_signature(img, rng)
    if rng.random() < 0.20:
        img = _add_watermark(img, rng)
    if profile == "degraded_photo" and rng.random() < 0.25:
        img = _add_highlighter_streak(img, rng)

    arr = np.array(img)

    if profile == "carbon_handwritten":
        arr = _add_carbon_paper_tint(arr, rng)
        arr = _add_shadow_gradient(arr, rng)
        arr = _add_perspective_and_noise(arr, rng, strong=False)
    elif profile == "degraded_photo":
        if rng.random() < 0.50:
            arr = _add_smartphone_color_cast(arr, rng)
        arr = _add_shadow_gradient(arr, rng)
        arr = _add_perspective_and_noise(arr, rng, strong=True)
        if use_augraphy:
            arr = _try_augraphy(arr, rng)
    else:  # light_scan
        arr = _add_perspective_and_noise(arr, rng, strong=False)
        if rng.random() < 0.25:
            # Grayscale office scanner simulation
            gray = np.mean(arr, axis=2).astype(np.uint8)
            arr = np.stack([gray, gray, gray], axis=2)

    out_img = Image.fromarray(arr)
    if profile == "degraded_photo":
        if rng.random() < 0.4:
            out_img = out_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.0)))
        out_img = _apply_jpeg_compression(out_img, quality=rng.randint(48, 75))
    elif profile == "carbon_handwritten":
        out_img = _apply_jpeg_compression(out_img, quality=rng.randint(60, 82))
    else:
        out_img = _apply_jpeg_compression(out_img, quality=rng.randint(78, 92))

    return out_img


def degrade_png_bytes(
    png_bytes: bytes,
    *,
    profile: str = "light_scan",
    seed: int = 42,
    supplier_mf: str | None = None,
    use_augraphy: bool = True,
) -> bytes:
    """Convenience wrapper taking PNG bytes and returning degraded PNG bytes."""
    with Image.open(io.BytesIO(png_bytes)) as img:
        degraded = apply_degradation(
            img,
            profile=profile,
            seed=seed,
            supplier_mf=supplier_mf,
            use_augraphy=use_augraphy,
        )
    buf = io.BytesIO()
    degraded.save(buf, format="PNG")
    return buf.getvalue()
