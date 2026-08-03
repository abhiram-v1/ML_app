r"""Build production Windows icon assets from the canonical SVG source.

Run from the project root with:

    .\.venv\Scripts\python.exe scripts\build_icon_assets.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from PySide6.QtCore import QRectF
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SVG_PATH = PROJECT_ROOT / "icon.svg"
PNG_PATH = PROJECT_ROOT / "icon.png"
ICO_PATH = PROJECT_ROOT / "icon.ico"
MASTER_SIZE = 1024
WINDOWS_ICON_SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)


def render_svg() -> None:
    app = QGuiApplication.instance() or QGuiApplication([])
    renderer = QSvgRenderer(str(SVG_PATH))
    if not renderer.isValid():
        raise SystemExit(f"Invalid SVG source: {SVG_PATH}")

    image = QImage(MASTER_SIZE, MASTER_SIZE, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    renderer.render(painter, QRectF(0, 0, MASTER_SIZE, MASTER_SIZE))
    painter.end()
    if not image.save(str(PNG_PATH), "PNG", 100):
        raise SystemExit(f"Could not write {PNG_PATH}")
    del app


def build_ico() -> None:
    with Image.open(PNG_PATH) as source:
        rgba = source.convert("RGBA")
        rgba.save(ICO_PATH, format="ICO", sizes=[(size, size) for size in WINDOWS_ICON_SIZES])

    with Image.open(ICO_PATH) as icon:
        actual_sizes = set(icon.ico.sizes())
    expected_sizes = {(size, size) for size in WINDOWS_ICON_SIZES}
    if actual_sizes != expected_sizes:
        raise SystemExit(f"ICO frame mismatch: expected {sorted(expected_sizes)}, got {sorted(actual_sizes)}")


def main() -> int:
    render_svg()
    build_ico()
    print(f"Wrote {PNG_PATH.name}: {MASTER_SIZE}x{MASTER_SIZE}")
    print(f"Wrote {ICO_PATH.name}: {', '.join(str(size) for size in WINDOWS_ICON_SIZES)} px frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
