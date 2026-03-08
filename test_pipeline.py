"""Quick end-to-end pipeline test with minimal settings."""
import os
import torch
import numpy as np

# Force CPU for predictability
os.environ['CUDA_VISIBLE_DEVICES'] = ''
torch.set_num_threads(4)

print("=" * 50)
print("DocForensicsNCA - Pipeline Test")
print("=" * 50)

# 1. Test Document Processor
print("\n[1/6] Testing DocumentProcessor...")
from src.document_processor import DocumentProcessor

processor = DocumentProcessor(max_dimension=128)

# Create a simple test image
test_img = np.ones((128, 128, 3), dtype=np.uint8) * 255
# Add some text-like lines
for y in range(20, 110, 15):
    test_img[y:y+2, 20:100] = 50
print("  OK - DocumentProcessor initialized, test image created")

# 2. Test Region Extraction
print("\n[2/6] Testing region extraction...")
regions = processor.extract_regions(test_img)
print(f"  Found: {len(regions.text_regions)} text, "
      f"{len(regions.signature_regions)} signature, "
      f"{len(regions.stamp_regions)} stamp regions")

# 3. Test Feature Extractor (pixel-only for speed)
print("\n[3/6] Testing FeatureExtractor (pixel features only)...")
from src.feature_extractor import DocumentFeatureExtractor, FeatureConfig

config = FeatureConfig(
    output_channels=4,
    use_frequency_features=False,
    use_ela_features=False,
    use_copy_move_features=False,
    use_text_features=False,
)
extractor = DocumentFeatureExtractor(config)
extractor.eval()

image_tensor = torch.from_numpy(test_img).float().permute(2, 0, 1).unsqueeze(0) / 255.0
with torch.no_grad():
    features = extractor(image_tensor)
print(f"  Input shape: {image_tensor.shape}")
print(f"  Output features shape: {features.shape}")

# 4. Test NCA Model
print("\n[4/6] Testing DocForensicsNCA...")
from src.nca_core import DocForensicsNCA

nca = DocForensicsNCA(n_channels=24, hidden_dim=64, num_layers=2)
nca.eval()

param_count = sum(p.numel() for p in nca.parameters())
print(f"  Model parameters: {param_count:,}")

# Initialize state
state = nca.initialize_state(image_tensor, features)
print(f"  Initial state shape: {state.shape}")

# Run NCA for a few steps
with torch.no_grad():
    final_state, history = nca(state, steps=8, return_history=True)
print(f"  After 8 steps - state shape: {final_state.shape}")
print(f"  History length: {len(history)}")

# Get anomaly map
anomaly_map = nca.get_anomaly_map(final_state)
print(f"  Anomaly map shape: {anomaly_map.shape}")
print(f"  Anomaly range: [{anomaly_map.min():.4f}, {anomaly_map.max():.4f}]")

# 5. Test Training Step
print("\n[5/6] Testing training step...")
from src.nca_core import NCALoss
import random

nca.train()
optimizer = torch.optim.Adam(nca.parameters(), lr=1e-3)
criterion = NCALoss()

# Simulate a batch
labels = torch.tensor([1.0])  # Forged
mask = torch.zeros(1, 128, 128)
mask[0, 40:80, 30:90] = 1.0  # Forged region

optimizer.zero_grad()
state = nca.initialize_state(image_tensor, features)
steps = random.randint(8, 16)
final_state, hist = nca(state, steps=steps, return_history=True)
anomaly_map = nca.get_anomaly_map(final_state)
loss, loss_dict = criterion(anomaly_map, labels, mask, hist, nca)
loss.backward()
optimizer.step()
print(f"  Training step loss: {loss.item():.4f}")
print(f"  Loss components: {loss_dict}")

# 6. Test Inference Pipeline
print("\n[6/6] Testing inference pipeline...")
from src.inference import DocumentForensicsAnalyzer

nca.eval()
# Save temp model
nca.save("models/test_model.pth")

analyzer = DocumentForensicsAnalyzer("models/test_model.pth", device=torch.device('cpu'))

# Analyze a page
page_result = analyzer.analyze_page(test_img, page_num=1, num_steps=8, return_evolution=False)
print(f"  Page verdict: {page_result.verdict}")
print(f"  Confidence: {page_result.confidence:.4f}")
print(f"  Suspicious regions: {len(page_result.suspicious_regions)}")

# Clean up temp model
os.remove("models/test_model.pth")

print("\n" + "=" * 50)
print("ALL TESTS PASSED")
print("=" * 50)
print(f"\nModel size: {param_count:,} parameters")
print("Pipeline: Image → Features → NCA → Anomaly Map → Verdict")
print("\nTo train: python -m src.train --create-sample-data --epochs 50 --image-size 128 --min-steps 16 --max-steps 32")
print("To demo:  python app.py")
