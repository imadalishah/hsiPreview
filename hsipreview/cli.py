"""Command line entry points.

    hsipreview [PATH] [--port 8050] [--host 127.0.0.1] [--no-browser]   # launch the dashboard
    hsipreview info PATH [--variable V] [--layout L] [--json]            # print what the reader sees
    hsipreview formats                                                    # list supported formats
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import webbrowser


def _info(argv):
    from . import load

    p = argparse.ArgumentParser(prog="hsipreview info", description="Describe a hyperspectral file")
    p.add_argument("path")
    p.add_argument("--variable")
    p.add_argument("--layout")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    cube = load(a.path, variable=a.variable, layout=a.layout)
    s = cube.summary()
    s["layout_reason"] = cube.metadata.get("layout_reason")
    s["wavelength_source"] = cube.metadata.get("wavelength_source")
    if a.json:
        print(json.dumps(s, default=str, indent=2))
        return 0
    for k, v in s.items():
        print(f"{k:>18}: {v}")
    return 0


def _formats(_argv):
    from .io import FORMATS

    for k, v in FORMATS.items():
        print(f"{k:>11}  {v}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "info":
        return _info(argv[1:])
    if argv and argv[0] == "formats":
        return _formats(argv[1:])
    p = argparse.ArgumentParser(prog="hsipreview", description="Interactive hyperspectral cube viewer")
    p.add_argument("path", nargs="?", default="", help="file or image folder to open on start")
    p.add_argument("--host", default=os.environ.get("HSIPREVIEW_HOST", "127.0.0.1"),
                   help="use 0.0.0.0 to reach the viewer from other machines (e.g. a remote server)")
    p.add_argument("--port", type=int, default=int(os.environ.get("HSIPREVIEW_PORT", "8050")))
    p.add_argument("--dir", default="", help="folder shown in the file browser")
    p.add_argument("--no-browser", action="store_true", help="do not open a web browser")
    p.add_argument("--debug", action="store_true")
    a = p.parse_args(argv)

    from .app import create_app

    path = os.path.abspath(os.path.expanduser(a.path)) if a.path else ""
    app = create_app(initial_path=path, start_dir=os.path.abspath(a.dir) if a.dir else "")
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '::') else a.host}:{a.port}/"
    print(f"hsiPreview running at {url}  (Ctrl+C to stop)")
    if not a.no_browser and not os.environ.get("WERKZEUG_RUN_MAIN"):
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=a.host, port=a.port, debug=a.debug)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
