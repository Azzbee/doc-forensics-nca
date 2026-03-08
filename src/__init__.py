"""
DocForensicsNCA: Neural Cellular Automata for Document Fraud Detection

A system that uses Neural Cellular Automata to detect forged/manipulated documents
with explainable, visualizable detection evolution.
"""

from .document_processor import DocumentProcessor
from .feature_extractor import DocumentFeatureExtractor
from .nca_core import DocForensicsNCA
from .inference import DocumentForensicsAnalyzer
from .visualize import ForensicsVisualizer

__version__ = "0.1.0"
__all__ = [
    "DocumentProcessor",
    "DocumentFeatureExtractor",
    "DocForensicsNCA",
    "DocumentForensicsAnalyzer",
    "ForensicsVisualizer",
]
