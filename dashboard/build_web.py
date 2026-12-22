"""Pack the dashboard and the AnimaKinetica package into one web page.

Run from the repository root:

    python dashboard/build_web.py            # writes docs/index.html

The page runs Streamlit in the visitor's browser (stlite, on Pyodide), so it
needs no server. The browser downloads those from jsDelivr and PyPI. The page
holds a copy of the code: build it again after every code change.
"""

from __future__ import annotations

import argparse
import base64
import io
import zipfile
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = DASHBOARD_DIR.parent / "src" / "animakinetica"
STLITE = "https://cdn.jsdelivr.net/npm/@stlite/browser@1.14.0/build"

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AnimaKinetica</title>
<link rel="stylesheet" href="{stlite}/stlite.css">
</head>
<body>
<div id="root"></div>
<script type="module">
import {{ mount }} from "{stlite}/stlite.js";
const code = Uint8Array.from(atob("{archive}"), c => c.charCodeAt(0));
mount({{
  entrypoint: "app.py",
  requirements: ["matplotlib", "numpy", "openpyxl", "pandas", "plotly", "pyyaml", "scipy", "xlsxwriter"],
  archives: [{{ buffer: code, format: "zip" }}],
}}, document.getElementById("root"));
</script>
</body>
</html>
"""


def pack_code() -> bytes:
    """Zip the app at the top level with the package folder beside it."""
    files = {path.relative_to(DASHBOARD_DIR): path
             for path in DASHBOARD_DIR.rglob("*.py") if path != Path(__file__).resolve()}
    files |= {path.relative_to(PACKAGE_DIR.parent): path
              for path in PACKAGE_DIR.rglob("*") if path.suffix in {".py", ".yaml"}}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.write(files[name], name.as_posix())
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path,
                        default=DASHBOARD_DIR.parent / "docs" / "index.html")
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    archive = base64.b64encode(pack_code()).decode()
    output.write_text(PAGE.format(stlite=STLITE, archive=archive), encoding="utf-8")
    print(f"Web page written to {output} ({output.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
