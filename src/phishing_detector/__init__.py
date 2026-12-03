"""Core library for length-controlled, false-positive-focused phishing detection."""

__version__ = "0.1.0"

from phishing_detector.utils import load_yaml, set_seed, get_logger

__all__ = ["__version__", "load_yaml", "set_seed", "get_logger"]
