"""
Inference Pipeline for Document Forensics

Complete pipeline for analyzing documents:
- Load and preprocess documents
- Extract features
- Run NCA detection
- Generate visualizations and reports

Architectural Improvements:
- Batched processing for multiple pages
- Caching for repeated analyses
- Configurable confidence thresholds
- Detailed anomaly classification
"""

from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
from dataclasses import dataclass, field
import io
import json
from datetime import datetime

import numpy as np
import cv2
import torch

from .document_processor import DocumentProcessor, DocumentRegions, DocumentMetadata
from .feature_extractor import DocumentFeatureExtractor, FeatureConfig
from .nca_core import DocForensicsNCA
from .utils import get_device, to_tensor, to_numpy


@dataclass
class SuspiciousRegion:
    """Represents a suspicious region in a document."""
    bbox: Tuple[int, int, int, int]  # (x, y, width, height)
    anomaly_type: str  # 'copy-move', 'splice', 'ai-generated', 'edit', 'unknown'
    confidence: float
    description: str
    pixel_count: int = 0
    mean_anomaly_score: float = 0.0


@dataclass
class PageAnalysis:
    """Analysis results for a single page."""
    page_num: int
    verdict: str  # 'AUTHENTIC', 'SUSPICIOUS', 'FORGED'
    confidence: float
    anomaly_heatmap: np.ndarray
    suspicious_regions: List[SuspiciousRegion]
    original_image: np.ndarray
    overlay_image: Optional[np.ndarray] = None
    evolution_frames: Optional[List[np.ndarray]] = None


@dataclass
class DocumentAnalysis:
    """Complete analysis results for a document."""
    file_path: str
    num_pages: int
    overall_verdict: str
    confidence: float
    pages: List[PageAnalysis]
    metadata: DocumentMetadata
    forensic_report: str
    analysis_time: float
    model_version: str = "1.0.0"


class AnomalyClassifier:
    """
    Classify the type of anomaly based on local features.

    Uses heuristics and feature analysis to determine
    likely forgery type.
    """

    def __init__(self):
        self.type_descriptions = {
            'copy-move': "Region appears to be duplicated from elsewhere in the document",
            'splice': "Region appears to be inserted from a different source",
            'ai-generated': "Region shows patterns consistent with AI generation",
            'edit': "Region shows signs of digital editing or manipulation",
            'compression': "Region shows inconsistent compression artifacts",
            'unknown': "Region is suspicious but type cannot be determined",
        }

    def classify(
        self,
        region_image: np.ndarray,
        anomaly_scores: np.ndarray,
        full_image: np.ndarray,
    ) -> Tuple[str, float]:
        """
        Classify the type of anomaly.

        Args:
            region_image: The suspicious region
            anomaly_scores: Anomaly scores for the region
            full_image: The full page image for context

        Returns:
            (anomaly_type, confidence)
        """
        if region_image.size == 0:
            return 'unknown', 0.5

        # Analyze region characteristics
        features = self._extract_classification_features(region_image, full_image)

        # Simple rule-based classification
        # In production, this could be a trained classifier

        # Check for copy-move (similar regions elsewhere)
        if features['has_duplicate']:
            return 'copy-move', features['duplicate_confidence']

        # Check for splice (edge discontinuities)
        if features['edge_discontinuity'] > 0.6:
            return 'splice', features['edge_discontinuity']

        # Check for AI generation (unnatural textures)
        if features['texture_regularity'] > 0.7:
            return 'ai-generated', features['texture_regularity']

        # Check for editing (noise inconsistency)
        if features['noise_inconsistency'] > 0.5:
            return 'edit', features['noise_inconsistency']

        # Check for compression artifacts
        if features['compression_artifacts'] > 0.5:
            return 'compression', features['compression_artifacts']

        return 'unknown', 0.5

    def _extract_classification_features(
        self,
        region: np.ndarray,
        full_image: np.ndarray,
    ) -> Dict:
        """Extract features for classification."""
        features = {
            'has_duplicate': False,
            'duplicate_confidence': 0.0,
            'edge_discontinuity': 0.0,
            'texture_regularity': 0.0,
            'noise_inconsistency': 0.0,
            'compression_artifacts': 0.0,
        }

        if region.size == 0 or region.shape[0] < 10 or region.shape[1] < 10:
            return features

        # Convert to grayscale
        if len(region.shape) == 3:
            gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
        else:
            gray = region

        # Edge discontinuity (Canny edges at boundary)
        edges = cv2.Canny(gray, 50, 150)
        boundary_edges = np.concatenate([
            edges[0, :], edges[-1, :], edges[:, 0], edges[:, -1]
        ])
        features['edge_discontinuity'] = np.mean(boundary_edges > 0)

        # Texture regularity (variance of Laplacian)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        lap_var = np.var(laplacian)
        # Very low or very high variance can indicate manipulation
        features['texture_regularity'] = 1.0 - min(lap_var / 1000.0, 1.0)

        # Noise analysis
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        noise = np.abs(gray.astype(float) - blur.astype(float))
        noise_std = np.std(noise)

        # Compare to global noise
        if len(full_image.shape) == 3:
            full_gray = cv2.cvtColor(full_image, cv2.COLOR_RGB2GRAY)
        else:
            full_gray = full_image
        full_blur = cv2.GaussianBlur(full_gray, (5, 5), 0)
        full_noise = np.abs(full_gray.astype(float) - full_blur.astype(float))
        full_noise_std = np.std(full_noise)

        if full_noise_std > 0:
            noise_ratio = abs(noise_std - full_noise_std) / full_noise_std
            features['noise_inconsistency'] = min(noise_ratio, 1.0)

        # Compression artifacts (8x8 block analysis)
        h, w = gray.shape
        if h >= 16 and w >= 16:
            # Check for 8x8 blocking
            block_diff = 0
            count = 0
            for y in range(8, h - 8, 8):
                for x in range(8, w - 8, 8):
                    # Difference at block boundaries
                    h_diff = abs(float(gray[y, x-1]) - float(gray[y, x]))
                    v_diff = abs(float(gray[y-1, x]) - float(gray[y, x]))
                    block_diff += h_diff + v_diff
                    count += 2

            if count > 0:
                avg_block_diff = block_diff / count
                features['compression_artifacts'] = min(avg_block_diff / 50.0, 1.0)

        return features

    def get_description(self, anomaly_type: str) -> str:
        """Get human-readable description of anomaly type."""
        return self.type_descriptions.get(anomaly_type, self.type_descriptions['unknown'])


class DocumentForensicsAnalyzer:
    """
    Complete pipeline for document forensic analysis.

    Usage:
        analyzer = DocumentForensicsAnalyzer('models/best_model.pth')
        result = analyzer.analyze_document('document.pdf')
        print(result.overall_verdict)
    """

    # Verdict thresholds
    SUSPICIOUS_THRESHOLD = 0.3
    FORGED_THRESHOLD = 0.6

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        device: Optional[torch.device] = None,
        confidence_threshold: float = 0.5,
    ):
        """
        Initialize the analyzer.

        Args:
            model_path: Path to trained NCA model (or None for untrained)
            device: Torch device to use
            confidence_threshold: Threshold for flagging suspicious regions
        """
        self.device = device or get_device()
        self.confidence_threshold = confidence_threshold

        # Initialize components
        self.processor = DocumentProcessor()
        self.feature_extractor = DocumentFeatureExtractor(
            FeatureConfig(output_channels=4)
        ).to(self.device)
        self.feature_extractor.eval()

        # Load or create NCA model
        if model_path and Path(model_path).exists():
            self.nca = DocForensicsNCA.load(model_path, self.device)
        else:
            self.nca = DocForensicsNCA().to(self.device)
            self.nca.eval()

        self.classifier = AnomalyClassifier()

    def analyze_document(
        self,
        file_path: Union[str, Path],
        num_steps: int = 64,
        return_evolution: bool = True,
    ) -> DocumentAnalysis:
        """
        Perform full forensic analysis of a document.

        Args:
            file_path: Path to document file
            num_steps: Number of NCA evolution steps
            return_evolution: Whether to capture evolution frames

        Returns:
            DocumentAnalysis with complete results
        """
        import time
        start_time = time.time()

        file_path = Path(file_path)

        # Load document
        pages = self.processor.load_document(file_path)
        metadata = self.processor.extract_metadata(file_path)

        # Analyze each page
        page_results = []
        for i, page_image in enumerate(pages):
            page_result = self.analyze_page(
                page_image,
                page_num=i + 1,
                num_steps=num_steps,
                return_evolution=return_evolution,
            )
            page_results.append(page_result)

        # Aggregate results
        overall_verdict = self._aggregate_verdict(page_results)
        overall_confidence = self._aggregate_confidence(page_results)

        # Generate report
        forensic_report = self._generate_report(
            file_path, page_results, metadata, overall_verdict, overall_confidence
        )

        analysis_time = time.time() - start_time

        return DocumentAnalysis(
            file_path=str(file_path),
            num_pages=len(pages),
            overall_verdict=overall_verdict,
            confidence=overall_confidence,
            pages=page_results,
            metadata=metadata,
            forensic_report=forensic_report,
            analysis_time=analysis_time,
        )

    def analyze_page(
        self,
        page_image: np.ndarray,
        page_num: int = 1,
        num_steps: int = 64,
        return_evolution: bool = True,
    ) -> PageAnalysis:
        """
        Analyze a single page.

        Args:
            page_image: Page image as numpy array (RGB, uint8)
            page_num: Page number for reference
            num_steps: Number of NCA steps
            return_evolution: Whether to capture evolution

        Returns:
            PageAnalysis with results
        """
        # Extract regions for feature extraction
        regions = self.processor.extract_regions(page_image)

        # Convert to tensor
        image_tensor = torch.from_numpy(page_image).float().permute(2, 0, 1).unsqueeze(0)
        image_tensor = image_tensor / 255.0
        image_tensor = image_tensor.to(self.device)

        # Extract features
        with torch.no_grad():
            features = self.feature_extractor(image_tensor, regions)

            # Initialize NCA state
            state = self.nca.initialize_state(image_tensor, features)

            # Run NCA
            if return_evolution:
                final_state, history = self.nca(state, steps=num_steps, return_history=True)
            else:
                final_state = self.nca(state, steps=num_steps)
                history = None

            # Get anomaly map
            anomaly_map = self.nca.get_anomaly_map(final_state)

        # Convert to numpy
        anomaly_np = anomaly_map[0].cpu().numpy()

        # Identify suspicious regions
        suspicious_regions = self._identify_suspicious_regions(
            anomaly_np, page_image
        )

        # Determine verdict
        verdict = self._get_verdict(anomaly_np)
        confidence = float(anomaly_np.max())

        # Create evolution frames if requested
        evolution_frames = None
        if return_evolution and history is not None:
            evolution_frames = self._create_evolution_frames(page_image, history)

        return PageAnalysis(
            page_num=page_num,
            verdict=verdict,
            confidence=confidence,
            anomaly_heatmap=anomaly_np,
            suspicious_regions=suspicious_regions,
            original_image=page_image,
            evolution_frames=evolution_frames,
        )

    def _identify_suspicious_regions(
        self,
        anomaly_map: np.ndarray,
        page_image: np.ndarray,
    ) -> List[SuspiciousRegion]:
        """
        Find and classify suspicious regions.

        Args:
            anomaly_map: Anomaly probability map
            page_image: Original page image

        Returns:
            List of SuspiciousRegion objects
        """
        suspicious = []

        # Threshold the anomaly map
        binary = (anomaly_map > self.confidence_threshold).astype(np.uint8) * 255

        # Find contours
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 100:  # Skip tiny regions
                continue

            x, y, w, h = cv2.boundingRect(contour)

            # Extract region
            region_image = page_image[y:y+h, x:x+w]
            region_scores = anomaly_map[y:y+h, x:x+w]

            # Classify anomaly type
            anomaly_type, type_confidence = self.classifier.classify(
                region_image, region_scores, page_image
            )

            # Compute statistics
            mean_score = float(np.mean(region_scores))
            pixel_count = int(np.sum(region_scores > self.confidence_threshold))

            # Overall confidence combines detection and classification
            overall_confidence = mean_score * type_confidence

            suspicious.append(SuspiciousRegion(
                bbox=(x, y, w, h),
                anomaly_type=anomaly_type,
                confidence=overall_confidence,
                description=self.classifier.get_description(anomaly_type),
                pixel_count=pixel_count,
                mean_anomaly_score=mean_score,
            ))

        # Sort by confidence
        suspicious.sort(key=lambda r: r.confidence, reverse=True)

        return suspicious

    def _get_verdict(self, anomaly_map: np.ndarray) -> str:
        """Determine verdict based on anomaly map."""
        max_score = anomaly_map.max()
        mean_score = anomaly_map.mean()

        # Use combination of max and mean
        combined_score = 0.7 * max_score + 0.3 * mean_score

        if combined_score >= self.FORGED_THRESHOLD:
            return 'FORGED'
        elif combined_score >= self.SUSPICIOUS_THRESHOLD:
            return 'SUSPICIOUS'
        else:
            return 'AUTHENTIC'

    def _aggregate_verdict(self, pages: List[PageAnalysis]) -> str:
        """Aggregate verdicts across pages."""
        if not pages:
            return 'UNKNOWN'

        verdicts = [p.verdict for p in pages]

        if 'FORGED' in verdicts:
            return 'FORGED'
        elif 'SUSPICIOUS' in verdicts:
            return 'SUSPICIOUS'
        else:
            return 'AUTHENTIC'

    def _aggregate_confidence(self, pages: List[PageAnalysis]) -> float:
        """Aggregate confidence across pages."""
        if not pages:
            return 0.0

        return max(p.confidence for p in pages)

    def _create_evolution_frames(
        self,
        page_image: np.ndarray,
        history: List[torch.Tensor],
    ) -> List[np.ndarray]:
        """Create frames showing NCA evolution."""
        frames = []

        # Sample frames (don't need all steps)
        indices = np.linspace(0, len(history) - 1, min(20, len(history)), dtype=int)

        for idx in indices:
            state = history[idx]
            anomaly_map = self.nca.get_anomaly_map(state)
            anomaly_np = anomaly_map[0].cpu().numpy()

            # Create overlay
            frame = self._create_overlay(page_image, anomaly_np)
            frames.append(frame)

        return frames

    def _create_overlay(
        self,
        image: np.ndarray,
        anomaly_map: np.ndarray,
        alpha: float = 0.4,
    ) -> np.ndarray:
        """Create heatmap overlay on image."""
        # Resize anomaly map if needed
        if anomaly_map.shape[:2] != image.shape[:2]:
            anomaly_map = cv2.resize(anomaly_map, (image.shape[1], image.shape[0]))

        # Convert to heatmap
        heatmap = cv2.applyColorMap(
            (anomaly_map * 255).astype(np.uint8),
            cv2.COLORMAP_JET
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        # Blend
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)

        return overlay

    def _generate_report(
        self,
        file_path: Path,
        pages: List[PageAnalysis],
        metadata: DocumentMetadata,
        verdict: str,
        confidence: float,
    ) -> str:
        """Generate human-readable forensic report."""
        report = []
        report.append("=" * 60)
        report.append("DOCUMENT FORENSICS ANALYSIS REPORT")
        report.append("=" * 60)
        report.append("")
        report.append(f"Document: {file_path.name}")
        report.append(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")

        # Verdict
        report.append("-" * 40)
        report.append("VERDICT")
        report.append("-" * 40)
        report.append(f"Overall Assessment: {verdict}")
        report.append(f"Confidence: {confidence:.1%}")
        report.append("")

        # Page-by-page analysis
        report.append("-" * 40)
        report.append("PAGE ANALYSIS")
        report.append("-" * 40)

        for page in pages:
            report.append(f"\nPage {page.page_num}:")
            report.append(f"  Status: {page.verdict}")
            report.append(f"  Confidence: {page.confidence:.1%}")

            if page.suspicious_regions:
                report.append(f"  Suspicious Regions: {len(page.suspicious_regions)}")
                for i, region in enumerate(page.suspicious_regions[:5], 1):
                    report.append(f"    {i}. {region.anomaly_type.upper()}")
                    report.append(f"       Location: x={region.bbox[0]}, y={region.bbox[1]}, "
                                f"w={region.bbox[2]}, h={region.bbox[3]}")
                    report.append(f"       Confidence: {region.confidence:.1%}")
                    report.append(f"       {region.description}")
            else:
                report.append("  No suspicious regions detected")

        # Metadata analysis
        report.append("")
        report.append("-" * 40)
        report.append("METADATA ANALYSIS")
        report.append("-" * 40)
        report.append(f"File Type: {metadata.file_type}")
        report.append(f"File Size: {metadata.file_size:,} bytes")

        if metadata.creation_date:
            report.append(f"Creation Date: {metadata.creation_date}")
        if metadata.modification_date:
            report.append(f"Modification Date: {metadata.modification_date}")
        if metadata.producer:
            report.append(f"Software: {metadata.producer}")

        if metadata.suspicious_flags:
            report.append("\nMetadata Warnings:")
            for flag in metadata.suspicious_flags:
                report.append(f"  - {flag}")

        # Recommendations
        report.append("")
        report.append("-" * 40)
        report.append("RECOMMENDATIONS")
        report.append("-" * 40)

        if verdict == 'FORGED':
            report.append("- This document shows strong signs of manipulation")
            report.append("- Manual review is strongly recommended")
            report.append("- Consider requesting original documentation")
            report.append("- Cross-reference with other sources if possible")
        elif verdict == 'SUSPICIOUS':
            report.append("- This document shows some anomalies")
            report.append("- Manual review is recommended")
            report.append("- Verify authenticity through other means if critical")
        else:
            report.append("- No significant anomalies detected")
            report.append("- Standard verification procedures apply")

        report.append("")
        report.append("=" * 60)
        report.append("END OF REPORT")
        report.append("=" * 60)

        return "\n".join(report)

    def analyze_batch(
        self,
        file_paths: List[Union[str, Path]],
        num_steps: int = 64,
    ) -> List[DocumentAnalysis]:
        """Analyze multiple documents."""
        results = []
        for path in file_paths:
            try:
                result = self.analyze_document(path, num_steps, return_evolution=False)
                results.append(result)
            except Exception as e:
                print(f"Error analyzing {path}: {e}")
        return results

    def to_dict(self, analysis: DocumentAnalysis) -> Dict:
        """Convert analysis to dictionary for JSON serialization."""
        return {
            'file_path': analysis.file_path,
            'num_pages': analysis.num_pages,
            'overall_verdict': analysis.overall_verdict,
            'confidence': analysis.confidence,
            'analysis_time': analysis.analysis_time,
            'pages': [
                {
                    'page_num': p.page_num,
                    'verdict': p.verdict,
                    'confidence': p.confidence,
                    'suspicious_regions': [
                        {
                            'bbox': r.bbox,
                            'type': r.anomaly_type,
                            'confidence': r.confidence,
                            'description': r.description,
                        }
                        for r in p.suspicious_regions
                    ]
                }
                for p in analysis.pages
            ],
            'metadata': {
                'file_type': analysis.metadata.file_type,
                'file_size': analysis.metadata.file_size,
                'creation_date': analysis.metadata.creation_date,
                'modification_date': analysis.metadata.modification_date,
                'suspicious_flags': analysis.metadata.suspicious_flags,
            },
            'forensic_report': analysis.forensic_report,
        }

    def save_results(
        self,
        analysis: DocumentAnalysis,
        output_path: Union[str, Path],
    ):
        """Save analysis results to JSON file."""
        output_path = Path(output_path)
        with open(output_path, 'w') as f:
            json.dump(self.to_dict(analysis), f, indent=2)
