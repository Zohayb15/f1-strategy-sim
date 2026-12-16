"""The track view's models and pictures, packed into the page.

``f1sim/assets`` holds what the scripts in ``tools/blender`` made: ``.tkm`` model
files (``tools/blender/FORMAT.md``) and WebP pictures. The page is one file that
works offline, so each goes into it as text: gzip for the models (pictures are
small already), then base64. ``f1sim.web_gl`` unpacks them in the browser.

A missing folder or file is fine: the page then shows the map.
"""

from __future__ import annotations

import base64
import gzip
import re
from functools import lru_cache
from pathlib import Path

FOLDER = Path(__file__).with_name("assets")
MODELS = ("car.tkm", "world.tkm")     # the view needs both
MAGIC = b"TKM1"
MAX_PAGE = 8_000_000                  # bytes: what a page with everything in it may weigh

_NAME = re.compile(r"[a-z0-9_]+\.(tkm|webp)")


@lru_cache(maxsize=4)
def pack(folder: Path = FOLDER) -> dict[str, str]:
    """{file name: base64 text} of every model and picture in ``folder``, or nothing
    if one of the models is missing or is not a model file."""
    if not folder.is_dir():
        return {}
    out = {}
    for path in sorted(folder.iterdir()):
        if not _NAME.fullmatch(path.name):
            continue
        raw = path.read_bytes()
        if path.suffix == ".tkm":
            if not raw.startswith(MAGIC):
                return {}
            raw = gzip.compress(raw, 9, mtime=0)
        out[path.name] = base64.b64encode(raw).decode("ascii")
    return out if all(name in out for name in MODELS) else {}


def assets_html(folder: Path = FOLDER) -> str:
    """The files as blocks of data. The browser does not run them (their type is no
    script's), and base64 has no character that could end the block."""
    return "".join(f"<script type=\"text/plain\" data-file=\"{name}\">{text}</script>\n"
                   for name, text in pack(folder).items())
