"""Backwards-compatible entry point: ``python dashboard.py [PATH] [--port 8050]``.

The application now lives in the ``hsipreview`` package; after ``pip install .``
you can also run ``hsipreview [PATH]`` or ``python -m hsipreview``.
"""
import sys

from hsipreview.cli import main

if __name__ == "__main__":
    sys.exit(main())
