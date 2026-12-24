"""Unmask: detect manipulated faces and AI-generated images."""

from .model import CLIPDetector, DetectorSpec
from .pipeline import Analyzer

__all__ = ["Analyzer", "CLIPDetector", "DetectorSpec"]
__version__ = "0.1.0"
