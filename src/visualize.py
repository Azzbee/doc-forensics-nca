"""
Visualization Module for DocForensicsNCA

Creates compelling visualizations for demos and reports:
- Animated GIFs showing NCA evolution
- Heatmap overlays with annotations
- Side-by-side comparisons
- PDF forensic reports

Architectural Improvements:
- Modular visualization components
- Configurable styling
- Export to multiple formats
- Interactive elements for Gradio
"""

import io
from typing import List, Optional, Tuple, Union
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

import torch

try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

from .inference import DocumentAnalysis, PageAnalysis, SuspiciousRegion


@dataclass
class VisualizationConfig:
    """Configuration for visualizations."""
    # Colors (RGB)
    suspicious_color: Tuple[int, int, int] = (255, 0, 0)  # Red
    warning_color: Tuple[int, int, int] = (255, 165, 0)  # Orange
    safe_color: Tuple[int, int, int] = (0, 255, 0)  # Green

    # Heatmap
    heatmap_alpha: float = 0.4
    colormap: int = cv2.COLORMAP_JET

    # Annotations
    font_scale: float = 0.6
    line_thickness: int = 2
    show_confidence: bool = True
    max_regions_to_label: int = 5

    # GIF
    gif_fps: int = 10
    gif_duration_seconds: float = 3.0

    # Output
    output_quality: int = 95


class ForensicsVisualizer:
    """
    Create visualizations for document forensics results.
    """

    def __init__(self, config: Optional[VisualizationConfig] = None):
        self.config = config or VisualizationConfig()

    def create_evolution_gif(
        self,
        original_image: np.ndarray,
        nca_history: List[torch.Tensor],
        nca_model,
        output_path: Optional[Union[str, Path]] = None,
    ) -> bytes:
        """
        Create animated GIF showing how NCA detects anomalies over time.

        Layout: [Original Image] | [Anomaly Heatmap Evolving]

        Args:
            original_image: Original document image (RGB, uint8)
            nca_history: List of NCA states from evolution
            nca_model: NCA model for extracting anomaly maps
            output_path: Optional path to save GIF

        Returns:
            GIF as bytes
        """
        if not HAS_IMAGEIO:
            raise ImportError("imageio required for GIF creation. Install with: pip install imageio")

        frames = []
        h, w = original_image.shape[:2]

        # Sample frames for reasonable GIF size
        total_frames = int(self.config.gif_fps * self.config.gif_duration_seconds)
        indices = np.linspace(0, len(nca_history) - 1, total_frames, dtype=int)

        for i, idx in enumerate(indices):
            state = nca_history[idx]

            # Get anomaly map
            with torch.no_grad():
                anomaly_map = nca_model.get_anomaly_map(state)
            anomaly_np = anomaly_map[0].cpu().numpy()

            # Create frame
            frame = self._create_comparison_frame(
                original_image,
                anomaly_np,
                step=idx,
                total_steps=len(nca_history) - 1,
            )
            frames.append(frame)

        # Create GIF
        if output_path:
            imageio.mimsave(str(output_path), frames, fps=self.config.gif_fps)

        # Return as bytes
        buffer = io.BytesIO()
        imageio.mimsave(buffer, frames, format='gif', fps=self.config.gif_fps)
        buffer.seek(0)
        return buffer.getvalue()

    def create_evolution_gif_from_frames(
        self,
        frames: List[np.ndarray],
        output_path: Optional[Union[str, Path]] = None,
    ) -> bytes:
        """
        Create GIF from pre-computed frames.

        Args:
            frames: List of frame images
            output_path: Optional save path

        Returns:
            GIF as bytes
        """
        if not HAS_IMAGEIO:
            raise ImportError("imageio required")

        if output_path:
            imageio.mimsave(str(output_path), frames, fps=self.config.gif_fps)

        buffer = io.BytesIO()
        imageio.mimsave(buffer, frames, format='gif', fps=self.config.gif_fps)
        buffer.seek(0)
        return buffer.getvalue()

    def _create_comparison_frame(
        self,
        original: np.ndarray,
        anomaly_map: np.ndarray,
        step: int,
        total_steps: int,
    ) -> np.ndarray:
        """Create a single comparison frame for the GIF."""
        h, w = original.shape[:2]

        # Resize anomaly map if needed
        if anomaly_map.shape[:2] != (h, w):
            anomaly_map = cv2.resize(anomaly_map, (w, h))

        # Create heatmap
        heatmap = cv2.applyColorMap(
            (anomaly_map * 255).astype(np.uint8),
            self.config.colormap
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        # Blend with original
        overlay = cv2.addWeighted(
            original, 1 - self.config.heatmap_alpha,
            heatmap, self.config.heatmap_alpha, 0
        )

        # Create side-by-side comparison
        frame = np.hstack([original, overlay])

        # Add labels
        frame = self._add_frame_labels(frame, step, total_steps, w)

        return frame

    def _add_frame_labels(
        self,
        frame: np.ndarray,
        step: int,
        total_steps: int,
        original_width: int,
    ) -> np.ndarray:
        """Add text labels to frame."""
        frame = frame.copy()
        h = frame.shape[0]

        # Add header bar
        header_height = 40
        header = np.ones((header_height, frame.shape[1], 3), dtype=np.uint8) * 40
        frame = np.vstack([header, frame])

        # Text settings
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        color = (255, 255, 255)
        thickness = 2

        # Original label
        cv2.putText(frame, "Original", (10, 28), font, font_scale, color, thickness)

        # Heatmap label with step
        progress = step / max(total_steps, 1)
        label = f"Detection (Step {step}/{total_steps})"
        cv2.putText(frame, label, (original_width + 10, 28), font, font_scale, color, thickness)

        # Progress bar
        bar_width = 200
        bar_height = 10
        bar_x = frame.shape[1] - bar_width - 10
        bar_y = 15

        # Background
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + bar_width, bar_y + bar_height),
            (100, 100, 100), -1
        )
        # Progress
        progress_width = int(bar_width * progress)
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + progress_width, bar_y + bar_height),
            (0, 200, 0), -1
        )

        return frame

    def create_forensic_overlay(
        self,
        image: np.ndarray,
        anomaly_map: np.ndarray,
        suspicious_regions: List[SuspiciousRegion],
    ) -> np.ndarray:
        """
        Create annotated image with heatmap overlay and bounding boxes.

        Args:
            image: Original image (RGB, uint8)
            anomaly_map: Anomaly probability map
            suspicious_regions: List of detected suspicious regions

        Returns:
            Annotated image
        """
        h, w = image.shape[:2]

        # Resize anomaly map if needed
        if anomaly_map.shape[:2] != (h, w):
            anomaly_map = cv2.resize(anomaly_map, (w, h))

        # Create heatmap
        heatmap = cv2.applyColorMap(
            (anomaly_map * 255).astype(np.uint8),
            self.config.colormap
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        # Blend
        overlay = cv2.addWeighted(
            image, 1 - self.config.heatmap_alpha,
            heatmap, self.config.heatmap_alpha, 0
        )

        # Draw bounding boxes and labels
        for i, region in enumerate(suspicious_regions[:self.config.max_regions_to_label]):
            x, y, rw, rh = region.bbox

            # Color based on confidence
            if region.confidence > 0.8:
                color = self.config.suspicious_color
            elif region.confidence > 0.5:
                color = self.config.warning_color
            else:
                color = (255, 200, 0)

            # Draw rectangle
            cv2.rectangle(
                overlay, (x, y), (x + rw, y + rh),
                color, self.config.line_thickness
            )

            # Draw label background
            label = f"{region.anomaly_type}"
            if self.config.show_confidence:
                label += f" ({region.confidence:.0%})"

            (label_w, label_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX,
                self.config.font_scale, 1
            )

            cv2.rectangle(
                overlay,
                (x, y - label_h - 10),
                (x + label_w + 8, y),
                color, -1
            )

            # Draw label text
            cv2.putText(
                overlay, label,
                (x + 4, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.config.font_scale,
                (255, 255, 255),
                1
            )

        return overlay

    def create_verdict_banner(
        self,
        verdict: str,
        confidence: float,
        width: int = 800,
        height: int = 100,
    ) -> np.ndarray:
        """
        Create a verdict banner for the UI.

        Args:
            verdict: 'AUTHENTIC', 'SUSPICIOUS', or 'FORGED'
            confidence: Confidence score
            width: Banner width
            height: Banner height

        Returns:
            Banner image
        """
        # Background color based on verdict
        if verdict == 'FORGED':
            bg_color = (180, 40, 40)  # Red
            text = "FORGED"
        elif verdict == 'SUSPICIOUS':
            bg_color = (200, 140, 40)  # Orange
            text = "SUSPICIOUS"
        else:
            bg_color = (40, 140, 40)  # Green
            text = "AUTHENTIC"

        # Create banner
        banner = np.full((height, width, 3), bg_color, dtype=np.uint8)

        # Add text
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Verdict text
        cv2.putText(
            banner, text,
            (20, height // 2 + 15),
            font, 1.5, (255, 255, 255), 3
        )

        # Confidence text
        conf_text = f"Confidence: {confidence:.1%}"
        cv2.putText(
            banner, conf_text,
            (width - 250, height // 2 + 10),
            font, 0.8, (255, 255, 255), 2
        )

        return banner

    def create_analysis_visualization(
        self,
        page_analysis: PageAnalysis,
    ) -> np.ndarray:
        """
        Create complete visualization for a page analysis.

        Layout:
        [Verdict Banner]
        [Original | Heatmap Overlay]

        Args:
            page_analysis: PageAnalysis object

        Returns:
            Complete visualization image
        """
        original = page_analysis.original_image
        h, w = original.shape[:2]

        # Create overlay
        overlay = self.create_forensic_overlay(
            original,
            page_analysis.anomaly_heatmap,
            page_analysis.suspicious_regions,
        )

        # Create side-by-side
        comparison = np.hstack([original, overlay])

        # Add verdict banner
        banner = self.create_verdict_banner(
            page_analysis.verdict,
            page_analysis.confidence,
            width=comparison.shape[1],
        )

        # Stack vertically
        visualization = np.vstack([banner, comparison])

        return visualization

    def create_summary_grid(
        self,
        analysis: DocumentAnalysis,
        max_pages: int = 4,
        thumbnail_size: int = 300,
    ) -> np.ndarray:
        """
        Create a grid summary of multiple pages.

        Args:
            analysis: Full document analysis
            max_pages: Maximum pages to show
            thumbnail_size: Size of each thumbnail

        Returns:
            Grid image
        """
        pages_to_show = analysis.pages[:max_pages]
        n_pages = len(pages_to_show)

        if n_pages == 0:
            return np.zeros((thumbnail_size, thumbnail_size, 3), dtype=np.uint8)

        # Determine grid layout
        if n_pages == 1:
            cols, rows = 1, 1
        elif n_pages == 2:
            cols, rows = 2, 1
        else:
            cols = 2
            rows = (n_pages + 1) // 2

        # Create thumbnails
        thumbnails = []
        for page in pages_to_show:
            # Create mini visualization
            overlay = self.create_forensic_overlay(
                page.original_image,
                page.anomaly_heatmap,
                page.suspicious_regions[:3],
            )

            # Resize to thumbnail
            thumb = cv2.resize(overlay, (thumbnail_size, thumbnail_size))

            # Add page number and verdict
            cv2.putText(
                thumb, f"Page {page.page_num}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2
            )

            # Verdict indicator
            if page.verdict == 'FORGED':
                color = (255, 50, 50)
            elif page.verdict == 'SUSPICIOUS':
                color = (255, 180, 50)
            else:
                color = (50, 200, 50)

            cv2.circle(thumb, (thumbnail_size - 25, 25), 15, color, -1)

            thumbnails.append(thumb)

        # Pad with blank thumbnails if needed
        while len(thumbnails) < cols * rows:
            blank = np.ones((thumbnail_size, thumbnail_size, 3), dtype=np.uint8) * 50
            thumbnails.append(blank)

        # Arrange in grid
        rows_images = []
        for i in range(rows):
            row_thumbs = thumbnails[i * cols:(i + 1) * cols]
            row_image = np.hstack(row_thumbs)
            rows_images.append(row_image)

        grid = np.vstack(rows_images)

        return grid

    def create_report_pdf(
        self,
        analysis: DocumentAnalysis,
        output_path: Union[str, Path],
    ):
        """
        Generate a PDF forensic report.

        Args:
            analysis: Document analysis results
            output_path: Path to save PDF
        """
        if not HAS_REPORTLAB:
            raise ImportError("reportlab required for PDF generation")

        output_path = Path(output_path)
        doc = SimpleDocTemplate(str(output_path), pagesize=letter)
        styles = getSampleStyleSheet()
        story = []

        # Title
        title_style = ParagraphStyle(
            'Title',
            parent=styles['Title'],
            fontSize=24,
            spaceAfter=30,
        )
        story.append(Paragraph("Document Forensics Report", title_style))

        # Summary
        story.append(Paragraph(f"<b>File:</b> {Path(analysis.file_path).name}", styles['Normal']))
        story.append(Paragraph(f"<b>Pages:</b> {analysis.num_pages}", styles['Normal']))
        story.append(Paragraph(f"<b>Verdict:</b> {analysis.overall_verdict}", styles['Normal']))
        story.append(Paragraph(f"<b>Confidence:</b> {analysis.confidence:.1%}", styles['Normal']))
        story.append(Spacer(1, 20))

        # Per-page results table
        table_data = [['Page', 'Verdict', 'Confidence', 'Suspicious Regions']]
        for page in analysis.pages:
            table_data.append([
                str(page.page_num),
                page.verdict,
                f"{page.confidence:.1%}",
                str(len(page.suspicious_regions)),
            ])

        table = Table(table_data)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ]))
        story.append(table)
        story.append(Spacer(1, 20))

        # Detailed findings
        story.append(Paragraph("<b>Detailed Findings</b>", styles['Heading2']))

        for page in analysis.pages:
            story.append(Paragraph(f"<b>Page {page.page_num}</b>", styles['Heading3']))

            if page.suspicious_regions:
                for i, region in enumerate(page.suspicious_regions[:5], 1):
                    story.append(Paragraph(
                        f"{i}. <b>{region.anomaly_type.upper()}</b> - "
                        f"Confidence: {region.confidence:.1%}",
                        styles['Normal']
                    ))
                    story.append(Paragraph(
                        f"   {region.description}",
                        styles['Normal']
                    ))
            else:
                story.append(Paragraph("No suspicious regions detected.", styles['Normal']))

            story.append(Spacer(1, 10))

        # Metadata
        story.append(Paragraph("<b>Metadata Analysis</b>", styles['Heading2']))
        story.append(Paragraph(f"File Type: {analysis.metadata.file_type}", styles['Normal']))
        story.append(Paragraph(f"File Size: {analysis.metadata.file_size:,} bytes", styles['Normal']))

        if analysis.metadata.creation_date:
            story.append(Paragraph(f"Creation Date: {analysis.metadata.creation_date}", styles['Normal']))

        if analysis.metadata.suspicious_flags:
            story.append(Paragraph("<b>Warnings:</b>", styles['Normal']))
            for flag in analysis.metadata.suspicious_flags:
                story.append(Paragraph(f"  - {flag}", styles['Normal']))

        doc.build(story)

    def save_visualization(
        self,
        image: np.ndarray,
        output_path: Union[str, Path],
    ):
        """Save visualization image."""
        output_path = Path(output_path)

        # Convert RGB to BGR for OpenCV
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Save with quality setting
        if output_path.suffix.lower() in ['.jpg', '.jpeg']:
            cv2.imwrite(
                str(output_path), bgr,
                [cv2.IMWRITE_JPEG_QUALITY, self.config.output_quality]
            )
        else:
            cv2.imwrite(str(output_path), bgr)


def create_demo_visualization(
    analyzer,
    image_path: Union[str, Path],
    output_dir: Union[str, Path],
):
    """
    Create all visualizations for a demo.

    Args:
        analyzer: DocumentForensicsAnalyzer instance
        image_path: Path to document
        output_dir: Directory to save outputs
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    visualizer = ForensicsVisualizer()

    # Analyze document
    print(f"Analyzing {image_path}...")
    analysis = analyzer.analyze_document(image_path, return_evolution=True)

    # Save results JSON
    analyzer.save_results(analysis, output_dir / "results.json")

    # Create visualizations for each page
    for page in analysis.pages:
        page_dir = output_dir / f"page_{page.page_num}"
        page_dir.mkdir(exist_ok=True)

        # Full visualization
        viz = visualizer.create_analysis_visualization(page)
        visualizer.save_visualization(viz, page_dir / "visualization.png")

        # Heatmap only
        overlay = visualizer.create_forensic_overlay(
            page.original_image,
            page.anomaly_heatmap,
            page.suspicious_regions,
        )
        visualizer.save_visualization(overlay, page_dir / "heatmap.png")

        # Evolution GIF if available
        if page.evolution_frames:
            gif_bytes = visualizer.create_evolution_gif_from_frames(
                page.evolution_frames,
                page_dir / "evolution.gif"
            )

    # Summary grid
    grid = visualizer.create_summary_grid(analysis)
    visualizer.save_visualization(grid, output_dir / "summary_grid.png")

    # PDF report
    if HAS_REPORTLAB:
        visualizer.create_report_pdf(analysis, output_dir / "report.pdf")

    print(f"Visualizations saved to {output_dir}")
    print(f"Verdict: {analysis.overall_verdict} ({analysis.confidence:.1%})")

    return analysis
