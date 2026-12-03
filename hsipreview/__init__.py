"""hsiPreview - open, preview and inspect hyperspectral cubes in any common format."""
from .cube import HSICube
from .io import FORMATS, HSIReadError, inspect, load, load_labels, suggest_label_files

__version__ = "2.0.0"
__all__ = ["HSICube", "load", "inspect", "load_labels", "suggest_label_files", "FORMATS", "HSIReadError", "__version__"]
