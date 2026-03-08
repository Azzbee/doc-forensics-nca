"""
Gradio Demo Application for DocForensicsNCA

Interactive web interface for document forensics analysis.
Upload a document and see:
- Anomaly detection heatmap
- NCA evolution animation
- Suspicious regions with classifications
- Full forensic report
"""

import os
import io
import tempfile
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import gradio as gr

# Import our modules
from src.document_processor import DocumentProcessor
from src.feature_extractor import DocumentFeatureExtractor, FeatureConfig
from src.nca_core import DocForensicsNCA
from src.inference import DocumentForensicsAnalyzer
from src.visualize import ForensicsVisualizer
from src.utils import get_device


class ForensicsDemo:
    """
    Gradio demo application for document forensics.
    """

    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the demo.

        Args:
            model_path: Path to trained model (uses untrained if None)
        """
        self.device = get_device()
        print(f"Using device: {self.device}")

        # Check for trained model
        if model_path is None:
            model_path = "models/best_model.pth"

        if Path(model_path).exists():
            print(f"Loading model from {model_path}")
            self.analyzer = DocumentForensicsAnalyzer(model_path, self.device)
        else:
            print("No trained model found. Using untrained model for demo.")
            print("Train a model first with: python -m src.train --create-sample-data")
            self.analyzer = DocumentForensicsAnalyzer(None, self.device)

        self.visualizer = ForensicsVisualizer()

    def analyze(
        self,
        file,
        num_steps: int = 64,
    ) -> Tuple[str, np.ndarray, Optional[str], str]:
        """
        Analyze uploaded document.

        Args:
            file: Uploaded file object
            num_steps: Number of NCA evolution steps

        Returns:
            (verdict_markdown, heatmap_image, evolution_gif_path, report)
        """
        if file is None:
            return (
                "## Please upload a document",
                np.zeros((100, 100, 3), dtype=np.uint8),
                None,
                "No document uploaded."
            )

        try:
            # Get file path
            file_path = file.name if hasattr(file, 'name') else str(file)

            # Run analysis
            print(f"Analyzing: {file_path}")
            result = self.analyzer.analyze_document(
                file_path,
                num_steps=num_steps,
                return_evolution=True,
            )

            # Format verdict
            verdict_text = self._format_verdict(result)

            # Create heatmap visualization
            if result.pages:
                first_page = result.pages[0]
                heatmap_image = self.visualizer.create_forensic_overlay(
                    first_page.original_image,
                    first_page.anomaly_heatmap,
                    first_page.suspicious_regions,
                )

                # Create evolution GIF
                evolution_path = None
                if first_page.evolution_frames:
                    # Save to temp file
                    with tempfile.NamedTemporaryFile(suffix='.gif', delete=False) as f:
                        gif_bytes = self.visualizer.create_evolution_gif_from_frames(
                            first_page.evolution_frames
                        )
                        f.write(gif_bytes)
                        evolution_path = f.name
            else:
                heatmap_image = np.zeros((100, 100, 3), dtype=np.uint8)
                evolution_path = None

            # Format report
            report = result.forensic_report

            return verdict_text, heatmap_image, evolution_path, report

        except Exception as e:
            import traceback
            traceback.print_exc()
            return (
                f"## Error analyzing document\n\n{str(e)}",
                np.zeros((100, 100, 3), dtype=np.uint8),
                None,
                f"Error: {str(e)}"
            )

    def _format_verdict(self, result) -> str:
        """Format the verdict as markdown."""
        # Verdict color/emoji
        if result.overall_verdict == 'FORGED':
            emoji = "🚨"
            color = "red"
        elif result.overall_verdict == 'SUSPICIOUS':
            emoji = "⚠️"
            color = "orange"
        else:
            emoji = "✅"
            color = "green"

        verdict_text = f"""
## {emoji} Analysis Result

**Verdict**: <span style="color: {color}; font-weight: bold;">{result.overall_verdict}</span>

**Confidence**: {result.confidence:.1%}

**Pages Analyzed**: {result.num_pages}

**Analysis Time**: {result.analysis_time:.2f}s

---

### Suspicious Regions Found:
"""

        for page in result.pages:
            verdict_text += f"\n**Page {page.page_num}**: {page.verdict} ({page.confidence:.1%})"

            if page.suspicious_regions:
                verdict_text += f"\n- {len(page.suspicious_regions)} suspicious region(s):"
                for i, region in enumerate(page.suspicious_regions[:3], 1):
                    verdict_text += f"\n  {i}. **{region.anomaly_type}**: {region.confidence:.0%} confidence"
            else:
                verdict_text += "\n- No suspicious regions detected"

        return verdict_text

    def launch(self, share: bool = False, server_port: int = 7860):
        """Launch the Gradio interface."""

        with gr.Blocks(
            title="DocForensicsNCA",
            theme=gr.themes.Soft(),
            css="""
            .verdict-box { padding: 20px; border-radius: 10px; }
            .forged { background-color: #ffebee; }
            .suspicious { background-color: #fff3e0; }
            .authentic { background-color: #e8f5e9; }
            """
        ) as demo:
            gr.Markdown("""
            # 🔍 Document Forensics with Neural Cellular Automata

            Upload a document (PDF, image) to analyze for potential forgery or manipulation.

            The system uses Neural Cellular Automata (NCA) to detect:
            - **Copy-move manipulations** (duplicated regions)
            - **Spliced content** (content from different sources)
            - **Digital edits** (modified text, numbers, dates)
            - **AI-generated content** (synthetic signatures, stamps)
            - **Compression artifacts** (evidence of re-saving)

            The key advantage: **Watch the detection evolve** in real-time as cells communicate
            and reach consensus on suspicious regions.
            """)

            with gr.Row():
                with gr.Column(scale=1):
                    file_input = gr.File(
                        label="Upload Document",
                        file_types=[".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif"],
                        type="filepath",
                    )

                    with gr.Row():
                        steps_slider = gr.Slider(
                            minimum=16,
                            maximum=128,
                            value=64,
                            step=16,
                            label="NCA Evolution Steps",
                            info="More steps = more thorough analysis"
                        )

                    analyze_btn = gr.Button(
                        "🔬 Analyze Document",
                        variant="primary",
                        size="lg",
                    )

                    gr.Markdown("""
                    ### How it works:

                    1. **Upload** a document (PDF or image)
                    2. **Extract** forensic features (edges, noise, frequency)
                    3. **Run NCA** for local anomaly detection
                    4. **Visualize** results with heatmap and animation

                    The NCA cells "communicate" with neighbors and reach
                    consensus on which regions are suspicious.
                    """)

                with gr.Column(scale=2):
                    verdict_output = gr.Markdown(
                        label="Analysis Result",
                        value="Upload a document to begin analysis..."
                    )

            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Forensic Heatmap")
                    heatmap_output = gr.Image(
                        label="Forensic Heatmap",
                        type="numpy",
                    )
                with gr.Column():
                    gr.Markdown("### Detection Evolution")
                    evolution_output = gr.Image(
                        label="NCA Evolution",
                        type="filepath",
                    )

            with gr.Accordion("📋 Full Forensic Report", open=False):
                report_output = gr.Textbox(
                    label="Detailed Report",
                    lines=20,
                    max_lines=50,
                )

            # Examples
            example_dir = Path("data/real")
            if example_dir.exists():
                examples = list(example_dir.glob("*.png"))[:3]
                if examples:
                    gr.Examples(
                        examples=[[str(e)] for e in examples],
                        inputs=[file_input],
                        label="Example Documents",
                    )

            # Event handlers
            analyze_btn.click(
                fn=self.analyze,
                inputs=[file_input, steps_slider],
                outputs=[verdict_output, heatmap_output, evolution_output, report_output],
            )

            # Footer
            gr.Markdown("""
            ---
            ### About DocForensicsNCA

            This system uses **Neural Cellular Automata** - a biologically-inspired approach
            where each pixel acts as a cell that can only see its immediate neighbors.
            Through local communication, cells reach consensus on global anomalies.

            **Key Differentiators:**
            - 🔍 **Explainable**: Watch detection evolve frame-by-frame
            - 📄 **Document-specific**: Handles PDFs, scans, multi-page documents
            - 🎯 **Multi-modal**: Combines frequency, texture, ELA, copy-move detection
            - ⚡ **Lightweight**: ~50K parameters vs millions for typical CNNs
            - 📊 **Audit-ready**: Generates forensic reports suitable for compliance

            Built for KPMG Hackathon 2024.
            """)

        demo.launch(
            share=share,
            server_port=server_port,
            show_error=True,
        )


def main():
    """Main entry point for the demo."""
    import argparse

    parser = argparse.ArgumentParser(description="DocForensicsNCA Demo")
    parser.add_argument(
        '--model', type=str, default='models/best_model.pth',
        help='Path to trained model'
    )
    parser.add_argument(
        '--share', action='store_true',
        help='Create public share link'
    )
    parser.add_argument(
        '--port', type=int, default=7860,
        help='Server port'
    )
    args = parser.parse_args()

    demo = ForensicsDemo(args.model)
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
