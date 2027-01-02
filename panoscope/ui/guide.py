"""The step-by-step guide. One text, shown at ``?page=guide`` and written as one file for the download:

    python -m panoscope.ui.guide <where to write it>
"""
from __future__ import annotations

import base64
import re
import sys
from pathlib import Path

from panoscope.ui import nav, theme

_STATIC = Path(__file__).resolve().parents[1] / "static"
LINK = '<a class="pano-guide-link" href="?page=guide" target="_blank">{}</a>'


def body() -> str:
    """Its pictures are served by the app, from ``panoscope/static/guide``."""
    text = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    text = text.replace('src="logo"', f'src="{nav.logo_data_uri("panoscope_logo.png")}"')
    return re.sub(r'src="(\w+\.webp)"', r'src="app/static/guide/\1"', text)


def standalone() -> str:
    """One file that needs no app and no internet: the pictures and the letters are inside."""
    def inside(m: re.Match[str]) -> str:
        kind = "font/woff2" if m[1].endswith("woff2") else "image/webp"
        return f"data:{kind};base64,{base64.b64encode((_STATIC / m[1]).read_bytes()).decode()}"

    page = ('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>Panoscope guide</title>\n<style>{theme.FONTS}\nhtml {{ scroll-behavior:smooth }} body {{ margin:0 }}</style>\n</head>\n<body>\n"
            f"{body()}</body>\n</html>\n")
    return re.sub(r"app/static/([\w/-]+\.(?:webp|woff2))", inside, page)


def render() -> None:
    import streamlit as st

    st.html("<style>[data-testid=\"stAppViewContainer\"] .stMainBlockContainer.block-container { padding:0 !important } .stApp { background:#fff } [data-testid=\"stMainBlockContainer\"] > [data-testid=\"stVerticalBlock\"] { gap:0 }</style>" + body())


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(standalone(), encoding="utf-8")
