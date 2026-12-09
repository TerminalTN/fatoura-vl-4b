"""Unified visual preprocessing pipeline for Tunisian invoices (PDF and images).

Invariants (from AGENTS.md):
- Every PDF (native or scanned) is rasterized to high-res PNG (200-300 DPI)
  so there is a single unified visual pipeline without a diverging PDF text parser.
- Strict 1 file = 1 invoice, max 3 pages (>3 pages -> OUT_OF_SCOPE PAGE_LIMIT_EXCEEDED).
- EXIF orientation normalization and lightweight deskewing before VLM inference.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from invoice_tn.schema import MAX_SUPPORTED_PAGES, OutOfScopeReason

SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_PDF_SUFFIXES = {".pdf"}
SUPPORTED_SUFFIXES = SUPPORTED_IMAGE_SUFFIXES | SUPPORTED_PDF_SUFFIXES


@dataclass(frozen=True)
class PreprocessedDocument:
    source_path: Path
    file_hash: str
    page_count: int
    pages_png: tuple[bytes, ...]
    out_of_scope_reason: OutOfScopeReason | None = None

    @property
    def is_out_of_scope(self) -> bool:
        return self.out_of_scope_reason is not None


def compute_file_hash(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _deskew_pil_image(image: Image.Image, max_angle_deg: float = 12.0) -> Image.Image:
    """Apply lightweight deskewing when OpenCV is installed and skew is significant."""
    try:
        import cv2
    except ImportError:
        return image

    rgb = np.array(image)
    if rgb.ndim == 2:
        gray = rgb
    else:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Binarize dark text on light background
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) < 200:
        return image

    angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Ignore negligible jitter or extreme outliers (e.g. heavy stamp/noise)
    if abs(angle) < 0.5 or abs(angle) > max_angle_deg:
        return image

    h, w = rgb.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        rgb,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray(rotated)


DEFAULT_MAX_SIDE = 1280


def _resize_max_side(image: Image.Image, max_side: int | None) -> Image.Image:
    """Proportionally downscale image so max(width, height) <= max_side (never upscales)."""
    if max_side is None or max_side <= 0:
        return image
    w, h = image.size
    longest = max(w, h)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def _pil_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _load_pdf_pages(
    path: Path,
    *,
    dpi: int,
    max_pages: int,
    deskew: bool,
    max_side: int | None,
) -> tuple[int, tuple[bytes, ...], OutOfScopeReason | None]:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF (pymupdf) is required to rasterize PDF invoices. "
            "Install it with: pip install pymupdf"
        ) from exc

    with fitz.open(path) as doc:
        page_count = len(doc)
        if page_count > max_pages:
            return page_count, (), OutOfScopeReason.PAGE_LIMIT_EXCEEDED

        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        pages_png: list[bytes] = []
        for page in doc:
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            if deskew:
                img = _deskew_pil_image(img)
            img = _resize_max_side(img, max_side)
            pages_png.append(_pil_to_png_bytes(img))
        return page_count, tuple(pages_png), None


def _load_image_page(
    path: Path,
    *,
    deskew: bool,
    max_side: int | None,
) -> tuple[int, tuple[bytes, ...], None]:
    with Image.open(path) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")
    if deskew:
        img = _deskew_pil_image(img)
    img = _resize_max_side(img, max_side)
    return 1, (_pil_to_png_bytes(img),), None


def load_document_pages(
    path: Path | str,
    *,
    dpi: int = 250,
    max_pages: int = MAX_SUPPORTED_PAGES,
    deskew: bool = True,
    max_side: int | None = DEFAULT_MAX_SIDE,
) -> PreprocessedDocument:
    """Load an invoice PDF or image into normalized high-res PNG pages."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Invoice file not found: {file_path}")
    if not (200 <= dpi <= 300):
        raise ValueError(f"PDF rasterization DPI must be between 200 and 300, got {dpi}")

    suffix = file_path.suffix.lower()
    file_hash = compute_file_hash(file_path)

    if suffix in SUPPORTED_PDF_SUFFIXES:
        page_count, pages_png, reason = _load_pdf_pages(
            file_path, dpi=dpi, max_pages=max_pages, deskew=deskew, max_side=max_side
        )
    elif suffix in SUPPORTED_IMAGE_SUFFIXES:
        page_count, pages_png, reason = _load_image_page(
            file_path, deskew=deskew, max_side=max_side
        )
    else:
        raise ValueError(f"Unsupported file extension: {suffix!r}")

    return PreprocessedDocument(
        source_path=file_path,
        file_hash=file_hash,
        page_count=page_count,
        pages_png=pages_png,
        out_of_scope_reason=reason,
    )


def iter_document_files(input_dir: Path | str) -> list[Path]:
    """Return sorted list of supported invoice files in a directory."""
    root = Path(input_dir)
    if root.is_file():
        return [root]
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
