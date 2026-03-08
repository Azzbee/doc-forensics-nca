# DocForensicsNCA: Neural Cellular Automata for Document Fraud Detection

A document forensics system that uses Neural Cellular Automata (NCA) to detect forged and manipulated documents with **explainable, visualizable detection**.

## Key Features

- **Explainable Detection**: Watch the detection evolve frame-by-frame as NCA cells reach consensus
- **Multi-Modal Analysis**: Combines pixel, frequency, ELA, and copy-move features
- **Document-Specific**: Handles PDFs, scanned images, and multi-page documents
- **Lightweight**: ~50K parameters vs millions for typical CNNs
- **Audit-Ready**: Generates detailed forensic reports

## Quick Start

### Installation

```bash
cd doc-forensics-nca
pip install -r requirements.txt

# For PDF support (optional)
# macOS: brew install poppler
# Ubuntu: sudo apt-get install poppler-utils
```

### Generate Sample Data & Train

```bash
# Create synthetic training documents
python -m src.train --create-sample-data

# Train the model
python -m src.train --epochs 50 --batch-size 4
```

### Run the Demo

```bash
python app.py
# Open http://localhost:7860 in your browser
```

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                     Document Input                               │
│               (PDF, Image, Scanned Document)                     │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Document Processor                              │
│  • PDF rendering (PyMuPDF/pdf2image)                            │
│  • Region extraction (text, signatures, stamps, tables)          │
│  • Metadata extraction                                           │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│               Multi-Modal Feature Extractor                      │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐            │
│  │   Pixel      │ │  Frequency   │ │     ELA      │            │
│  │  Features    │ │   Features   │ │   Features   │            │
│  │ • Sobel      │ │ • DCT        │ │ • Error      │            │
│  │ • SRM noise  │ │ • FFT        │ │   Levels     │            │
│  │ • Gradients  │ │ • Blocking   │ │ • Variance   │            │
│  └──────────────┘ └──────────────┘ └──────────────┘            │
│  ┌──────────────┐ ┌──────────────┐                              │
│  │  Copy-Move   │ │    Text      │                              │
│  │  Detection   │ │ Consistency  │                              │
│  │ • DCT blocks │ │ • OCR conf.  │                              │
│  │ • Keypoints  │ │ • Alignment  │                              │
│  └──────────────┘ └──────────────┘                              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│              Neural Cellular Automata (NCA)                      │
│                                                                  │
│  Cell State (24 channels per pixel):                            │
│  ┌─────┬───────┬──────────┬──────────┬──────────┬─────────┐    │
│  │ RGB │ Alpha │ Features │  Hidden  │ Anomaly  │  Conf.  │    │
│  │ 0-2 │   3   │   4-7    │   8-15   │  20-21   │  22-23  │    │
│  └─────┴───────┴──────────┴──────────┴──────────┴─────────┘    │
│                                                                  │
│  Update Rule:                                                    │
│  1. Perceive: Sobel + Laplacian neighborhood filters            │
│  2. Update: MLP computes state delta                            │
│  3. Mask: Stochastic + alive masking                            │
│  4. Apply: Residual update                                       │
│                                                                  │
│  Run for 32-96 steps → Cells reach consensus on anomalies       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Analysis & Visualization                       │
│  • Anomaly heatmap extraction                                    │
│  • Suspicious region identification                              │
│  • Anomaly classification (copy-move, splice, edit, etc.)       │
│  • Evolution GIF generation                                      │
│  • PDF report generation                                         │
└─────────────────────────────────────────────────────────────────┘
```

## Project Structure

```
doc-forensics-nca/
├── src/
│   ├── __init__.py           # Package exports
│   ├── document_processor.py # PDF/image loading, region extraction
│   ├── feature_extractor.py  # Multi-modal forensic features
│   ├── nca_core.py           # Neural Cellular Automata model
│   ├── train.py              # Training pipeline + synthetic forgeries
│   ├── inference.py          # Analysis pipeline
│   ├── visualize.py          # Visualization utilities
│   └── utils.py              # Helper functions
├── app.py                    # Gradio demo application
├── data/
│   ├── real/                 # Authentic documents for training
│   ├── forged/               # Forged documents with masks
│   └── synthetic/            # Generated forgeries
├── models/                   # Saved model checkpoints
├── outputs/                  # Analysis outputs
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Architecture Improvements (vs. Original Spec)

### 1. Enhanced Feature Extraction

**Original**: Basic feature extraction
**Improved**:
- Added SRM (Steganalysis Rich Model) filters for noise residual analysis
- Implemented multi-scale DCT analysis for JPEG artifact detection
- Added block-based copy-move detection with both DCT and keypoint matching
- Text consistency analysis via OCR confidence mapping

### 2. Robust NCA Architecture

**Original**: Basic NCA with Sobel perception
**Improved**:
- Added Laplacian filter to perception for 2nd-order edge detection
- Implemented alive masking for computational efficiency
- Added gradient checkpointing for memory-efficient training
- Zero-initialized output layer for stable training dynamics
- Configurable update probability for asynchronous updates

### 3. Advanced Training Pipeline

**Original**: Basic training loop
**Improved**:
- Synthetic forgery generator with 5 forgery types (copy-move, splice, noise, blur, brightness)
- Difficulty-based curriculum learning (easy → hard forgeries)
- Mixed precision training (AMP) for faster GPU training
- Multi-component loss: classification + localization + consistency + alive regularization
- Proper data augmentation (flip, rotation, brightness/contrast)

### 4. Comprehensive Inference

**Original**: Basic prediction
**Improved**:
- Rule-based anomaly classification (copy-move, splice, AI-generated, edit, compression)
- Confidence calibration combining detection and classification
- Detailed metadata forensics with suspicious flag detection
- Batch processing support for multiple documents

### 5. Rich Visualization

**Original**: Basic heatmap
**Improved**:
- Side-by-side comparison frames with progress indicators
- Animated GIF showing NCA evolution over time
- Annotated overlays with bounding boxes and labels
- Summary grids for multi-page documents
- PDF report generation with tables and findings

## Usage Examples

### Programmatic Analysis

```python
from src.inference import DocumentForensicsAnalyzer

# Initialize analyzer
analyzer = DocumentForensicsAnalyzer('models/best_model.pth')

# Analyze a document
result = analyzer.analyze_document('document.pdf')

print(f"Verdict: {result.overall_verdict}")
print(f"Confidence: {result.confidence:.1%}")

for page in result.pages:
    print(f"Page {page.page_num}: {len(page.suspicious_regions)} suspicious regions")
    for region in page.suspicious_regions:
        print(f"  - {region.anomaly_type}: {region.confidence:.1%}")

# Save results
analyzer.save_results(result, 'output/results.json')
```

### Custom Training

```python
from src.train import TrainingConfig, Trainer, DocumentForgeryDataset
from torch.utils.data import DataLoader

# Configure training
config = TrainingConfig(
    real_dir='data/real',
    forged_dir='data/forged',
    num_epochs=100,
    batch_size=8,
    learning_rate=1e-3,
)

# Create dataset
dataset = DocumentForgeryDataset(
    real_dir=config.real_dir,
    synthetic_ratio=0.5,
    difficulty=0.5,
)

# Train
trainer = Trainer(config)
trainer.train(train_loader, val_loader)
```

### Create Visualizations

```python
from src.visualize import ForensicsVisualizer, create_demo_visualization
from src.inference import DocumentForensicsAnalyzer

analyzer = DocumentForensicsAnalyzer('models/best_model.pth')

# Create all visualizations
analysis = create_demo_visualization(
    analyzer,
    'document.pdf',
    'output/visualizations/'
)

# Or create specific visualizations
visualizer = ForensicsVisualizer()
page = analysis.pages[0]

# Heatmap overlay
overlay = visualizer.create_forensic_overlay(
    page.original_image,
    page.anomaly_heatmap,
    page.suspicious_regions,
)

# Evolution GIF
gif_bytes = visualizer.create_evolution_gif_from_frames(
    page.evolution_frames,
    'evolution.gif'
)
```

## Detection Capabilities

| Forgery Type | Detection Method | Confidence |
|-------------|------------------|------------|
| Copy-Move | DCT block matching + keypoint duplicates | High |
| Splice | Edge discontinuity + noise inconsistency | Medium-High |
| Text Edit | OCR confidence variation + font analysis | Medium |
| AI-Generated | Texture regularity + frequency artifacts | Medium |
| Re-compression | DCT coefficient analysis + blocking | High |

## Performance

- **Model Size**: ~50K parameters
- **Inference Speed**: ~2-5 seconds per page (CPU), ~0.5-1 second (GPU)
- **Memory**: ~500MB GPU memory for 512x512 images
- **Training**: ~2 hours for 1000 images on RTX 3080

## Limitations

1. **Training Data**: Performance depends heavily on quality and diversity of training data
2. **Subtle Forgeries**: Very subtle manipulations may not be detected
3. **New Techniques**: Novel forgery techniques may require retraining
4. **Document Types**: Best performance on scanned documents; digital-native PDFs may differ

## Future Improvements

1. **Attention Mechanisms**: Add self-attention for global context
2. **Multi-Scale Processing**: Hierarchical NCA for different granularities
3. **Active Learning**: Human-in-the-loop for continuous improvement
4. **Explainability**: SHAP/LIME integration for feature attribution
5. **Real-Time**: Optimizations for video document verification

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- Neural Cellular Automata concept from Mordvintsev et al. (Growing Neural Cellular Automata)
- Document forensics techniques from academic literature on image forgery detection
- Built for KPMG Hackathon 2024
