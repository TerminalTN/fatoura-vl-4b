"""HTML/CSS Jinja2 -> Playwright Chromium headless -> PNG renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

TEMPLATES_DIR = Path(__file__).parent / "templates"


def build_jinja_env(templates_dir: Path = TEMPLATES_DIR) -> Environment:
    return Environment(
        loader=FileSystemLoader(str(templates_dir)),
        autoescape=select_autoescape(["html", "xml"]),
    )


def render_page_html(
    template_filename: str,
    render_context: dict[str, Any],
    *,
    page_index: int = 0,
    env: Environment | None = None,
) -> str:
    """Render one page of a SyntheticSample into standalone HTML."""
    jinja_env = env or build_jinja_env()
    tpl = jinja_env.get_template(template_filename)
    page_data = render_context["pages"][page_index]
    ctx = {
        **render_context,
        "page": page_data,
        "page_index": page_index,
        "is_last_page": page_index == len(render_context["pages"]) - 1,
    }
    return tpl.render(**ctx)


class PlaywrightRenderer:
    """Renders HTML invoice pages to high-resolution A4/A5 PNG bytes via Chromium."""

    def __init__(
        self,
        *,
        viewport_width: int = 1240,
        viewport_height: int = 1754,
        device_scale_factor: float = 1.5,
    ) -> None:
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.device_scale_factor = device_scale_factor
        self._playwright = None
        self._browser = None
        self._page = None

    def __enter__(self) -> PlaywrightRenderer:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Playwright is required for PNG rendering. "
                "Install with: pip install playwright && playwright install chromium"
            ) from exc

        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=True)
        context = self._browser.new_context(
            viewport={"width": self.viewport_width, "height": self.viewport_height},
            device_scale_factor=self.device_scale_factor,
        )
        self._page = context.new_page()
        return self

    def __exit__(self, *args: object) -> None:
        if self._browser is not None:
            self._browser.close()
        if self._playwright is not None:
            self._playwright.stop()

    def html_to_png(self, html: str) -> bytes:
        if self._page is None:
            raise RuntimeError("PlaywrightRenderer must be used inside a `with` block.")
        self._page.set_content(html, wait_until="load")
        if "fonts.googleapis.com" in html:
            try:
                self._page.evaluate("() => document.fonts.ready")
            except Exception:
                pass
        return self._page.screenshot(type="png", full_page=False)
