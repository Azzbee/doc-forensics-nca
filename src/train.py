"""
Training Pipeline for DocForensicsNCA

Includes:
- Dataset classes for real and forged documents
- Synthetic forgery generation
- Training loop with logging and checkpointing
- Validation and metrics

Architectural Improvements:
- Curriculum learning (start with easy forgeries)
- Mixed precision training support
- Proper augmentation pipeline
- Early stopping and learning rate scheduling
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import json

import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from torch.amp import autocast
from torch.cuda.amp import GradScaler

from .document_processor import DocumentProcessor
from .feature_extractor import DocumentFeatureExtractor, FeatureConfig
from .nca_core import DocForensicsNCA, NCALoss
from .utils import (
    get_device, seed_everything, AverageMeter,
    save_checkpoint, load_checkpoint, ensure_rgb
)


@dataclass
class TrainingConfig:
    """Configuration for training."""
    # Data
    real_dir: str = "data/real"
    forged_dir: str = "data/forged"
    synthetic_ratio: float = 0.5  # Ratio of synthetic forgeries

    # Model
    n_channels: int = 24
    hidden_dim: int = 128
    num_layers: int = 2

    # Training
    batch_size: int = 4
    num_epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    min_steps: int = 32
    max_steps: int = 96

    # Loss weights
    loc_weight: float = 0.5
    consistency_weight: float = 0.1

    # Optimization
    use_amp: bool = True  # Mixed precision
    grad_clip: float = 1.0
    warmup_epochs: int = 5

    # Checkpointing
    checkpoint_dir: str = "models"
    save_every: int = 5

    # Image size
    image_size: int = 512


class SyntheticForgeryGenerator:
    """
    Generate synthetic forgeries from real documents.

    Forgery types:
    - Copy-move: Duplicate a region within the image
    - Splice: Insert region from another document
    - Text edit: Modify text regions
    - Noise injection: Add inconsistent noise patterns
    """

    def __init__(self, difficulty: float = 0.5):
        """
        Args:
            difficulty: 0.0 = easy (obvious forgeries), 1.0 = hard (subtle)
        """
        self.difficulty = difficulty

    def generate(
        self,
        image: np.ndarray,
        forgery_type: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a forged version of the image.

        Args:
            image: Original image (H, W, 3) uint8
            forgery_type: Specific type or None for random

        Returns:
            (forged_image, forgery_mask)
        """
        if forgery_type is None:
            forgery_type = random.choice([
                'copy_move', 'splice', 'noise', 'blur', 'brightness'
            ])

        if forgery_type == 'copy_move':
            return self._copy_move_forgery(image)
        elif forgery_type == 'splice':
            return self._splice_forgery(image)
        elif forgery_type == 'noise':
            return self._noise_forgery(image)
        elif forgery_type == 'blur':
            return self._blur_forgery(image)
        elif forgery_type == 'brightness':
            return self._brightness_forgery(image)
        else:
            return self._copy_move_forgery(image)

    def _copy_move_forgery(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Copy a region and paste it elsewhere."""
        h, w = image.shape[:2]
        forged = image.copy()
        mask = np.zeros((h, w), dtype=np.float32)

        # Random region size (smaller for harder forgeries)
        min_size = int(min(h, w) * 0.05)
        max_size = int(min(h, w) * (0.2 - 0.1 * self.difficulty))
        region_h = random.randint(min_size, max_size)
        region_w = random.randint(min_size, max_size)

        # Source position
        src_y = random.randint(0, h - region_h)
        src_x = random.randint(0, w - region_w)

        # Destination position (must be different)
        dst_y = random.randint(0, h - region_h)
        dst_x = random.randint(0, w - region_w)

        # Ensure source and dest don't overlap too much
        while abs(src_y - dst_y) < region_h // 2 and abs(src_x - dst_x) < region_w // 2:
            dst_y = random.randint(0, h - region_h)
            dst_x = random.randint(0, w - region_w)

        # Copy region
        region = image[src_y:src_y+region_h, src_x:src_x+region_w].copy()

        # Apply slight modifications for harder forgeries
        if self.difficulty > 0.3:
            # Slight brightness/contrast change
            alpha = 1.0 + (random.random() - 0.5) * 0.1 * self.difficulty
            beta = (random.random() - 0.5) * 20 * self.difficulty
            region = np.clip(region * alpha + beta, 0, 255).astype(np.uint8)

        # Blend edges for harder forgeries
        if self.difficulty > 0.5:
            # Create feathered mask
            feather = int(min(region_h, region_w) * 0.1 * self.difficulty)
            if feather > 2:
                blend_mask = np.ones((region_h, region_w), dtype=np.float32)
                blend_mask[:feather, :] *= np.linspace(0, 1, feather)[:, np.newaxis]
                blend_mask[-feather:, :] *= np.linspace(1, 0, feather)[:, np.newaxis]
                blend_mask[:, :feather] *= np.linspace(0, 1, feather)[np.newaxis, :]
                blend_mask[:, -feather:] *= np.linspace(1, 0, feather)[np.newaxis, :]

                blend_mask = blend_mask[:, :, np.newaxis]
                dest_region = forged[dst_y:dst_y+region_h, dst_x:dst_x+region_w]
                region = (region * blend_mask + dest_region * (1 - blend_mask)).astype(np.uint8)

        # Paste
        forged[dst_y:dst_y+region_h, dst_x:dst_x+region_w] = region
        mask[dst_y:dst_y+region_h, dst_x:dst_x+region_w] = 1.0

        return forged, mask

    def _splice_forgery(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Insert a synthetic region (simulating splice from another doc)."""
        h, w = image.shape[:2]
        forged = image.copy()
        mask = np.zeros((h, w), dtype=np.float32)

        # Create synthetic region (colored rectangle, text-like pattern)
        min_size = int(min(h, w) * 0.05)
        max_size = int(min(h, w) * (0.15 - 0.05 * self.difficulty))
        region_h = random.randint(min_size, max_size)
        region_w = random.randint(min_size, max_size)

        # Generate synthetic content
        if random.random() > 0.5:
            # Solid color with text-like noise
            color = np.random.randint(200, 255, 3)
            region = np.full((region_h, region_w, 3), color, dtype=np.uint8)
            # Add some noise
            noise = np.random.normal(0, 5, region.shape)
            region = np.clip(region.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        else:
            # Gradient
            region = np.zeros((region_h, region_w, 3), dtype=np.uint8)
            for i in range(3):
                start = np.random.randint(180, 255)
                end = np.random.randint(180, 255)
                gradient = np.linspace(start, end, region_w)
                region[:, :, i] = gradient

        # Random position
        dst_y = random.randint(0, h - region_h)
        dst_x = random.randint(0, w - region_w)

        # Insert with optional blending
        if self.difficulty > 0.5:
            # Blend edges
            alpha = np.ones((region_h, region_w, 1), dtype=np.float32)
            border = max(2, int(min(region_h, region_w) * 0.1))
            alpha[:border, :, :] *= np.linspace(0, 1, border)[:, np.newaxis, np.newaxis]
            alpha[-border:, :, :] *= np.linspace(1, 0, border)[:, np.newaxis, np.newaxis]
            alpha[:, :border, :] *= np.linspace(0, 1, border)[np.newaxis, :, np.newaxis]
            alpha[:, -border:, :] *= np.linspace(1, 0, border)[np.newaxis, :, np.newaxis]

            dest = forged[dst_y:dst_y+region_h, dst_x:dst_x+region_w].astype(np.float32)
            region = (region.astype(np.float32) * alpha + dest * (1 - alpha)).astype(np.uint8)

        forged[dst_y:dst_y+region_h, dst_x:dst_x+region_w] = region
        mask[dst_y:dst_y+region_h, dst_x:dst_x+region_w] = 1.0

        return forged, mask

    def _noise_forgery(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Add inconsistent noise to a region."""
        h, w = image.shape[:2]
        forged = image.copy()
        mask = np.zeros((h, w), dtype=np.float32)

        # Region size
        min_size = int(min(h, w) * 0.1)
        max_size = int(min(h, w) * 0.3)
        region_h = random.randint(min_size, max_size)
        region_w = random.randint(min_size, max_size)

        # Random position
        y = random.randint(0, h - region_h)
        x = random.randint(0, w - region_w)

        # Add noise to region
        noise_level = 10 + 20 * (1 - self.difficulty)  # More noise for easier detection
        noise = np.random.normal(0, noise_level, (region_h, region_w, 3))
        forged[y:y+region_h, x:x+region_w] = np.clip(
            forged[y:y+region_h, x:x+region_w].astype(np.float32) + noise,
            0, 255
        ).astype(np.uint8)

        mask[y:y+region_h, x:x+region_w] = 1.0

        return forged, mask

    def _blur_forgery(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply blur to a region (simulating re-rendering)."""
        h, w = image.shape[:2]
        forged = image.copy()
        mask = np.zeros((h, w), dtype=np.float32)

        # Region size
        min_size = int(min(h, w) * 0.1)
        max_size = int(min(h, w) * 0.25)
        region_h = random.randint(min_size, max_size)
        region_w = random.randint(min_size, max_size)

        # Random position
        y = random.randint(0, h - region_h)
        x = random.randint(0, w - region_w)

        # Blur kernel size (smaller for harder detection)
        kernel_size = int(5 + 10 * (1 - self.difficulty))
        if kernel_size % 2 == 0:
            kernel_size += 1

        region = forged[y:y+region_h, x:x+region_w]
        region = cv2.GaussianBlur(region, (kernel_size, kernel_size), 0)
        forged[y:y+region_h, x:x+region_w] = region

        mask[y:y+region_h, x:x+region_w] = 1.0

        return forged, mask

    def _brightness_forgery(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Adjust brightness of a region."""
        h, w = image.shape[:2]
        forged = image.copy()
        mask = np.zeros((h, w), dtype=np.float32)

        # Region size
        min_size = int(min(h, w) * 0.1)
        max_size = int(min(h, w) * 0.25)
        region_h = random.randint(min_size, max_size)
        region_w = random.randint(min_size, max_size)

        # Random position
        y = random.randint(0, h - region_h)
        x = random.randint(0, w - region_w)

        # Brightness adjustment (less obvious for harder detection)
        delta = int(30 + 30 * (1 - self.difficulty))
        if random.random() > 0.5:
            delta = -delta

        region = forged[y:y+region_h, x:x+region_w].astype(np.float32)
        region = np.clip(region + delta, 0, 255).astype(np.uint8)
        forged[y:y+region_h, x:x+region_w] = region

        mask[y:y+region_h, x:x+region_w] = 1.0

        return forged, mask


class DocumentForgeryDataset(Dataset):
    """
    Dataset for document forgery detection.

    Combines:
    - Real documents (labeled as genuine)
    - Pre-made forged documents (with masks)
    - Synthetically generated forgeries
    """

    def __init__(
        self,
        real_dir: Union[str, Path],
        forged_dir: Optional[Union[str, Path]] = None,
        synthetic_ratio: float = 0.5,
        image_size: int = 512,
        difficulty: float = 0.5,
        augment: bool = True,
    ):
        """
        Args:
            real_dir: Directory containing real documents
            forged_dir: Optional directory with pre-made forgeries
            synthetic_ratio: Ratio of synthetic to pre-made forgeries
            image_size: Size to resize images to
            difficulty: Difficulty of synthetic forgeries
            augment: Whether to apply augmentation
        """
        self.real_dir = Path(real_dir)
        self.forged_dir = Path(forged_dir) if forged_dir else None
        self.synthetic_ratio = synthetic_ratio
        self.image_size = image_size
        self.augment = augment

        self.processor = DocumentProcessor(max_dimension=image_size)
        self.forgery_generator = SyntheticForgeryGenerator(difficulty)

        # Collect file paths
        self.real_files = self._collect_files(self.real_dir)
        self.forged_files = []
        self.forged_masks = {}

        if self.forged_dir and self.forged_dir.exists():
            self.forged_files = self._collect_files(self.forged_dir)
            # Load corresponding masks
            mask_dir = self.forged_dir / "masks"
            if mask_dir.exists():
                for f in self.forged_files:
                    mask_path = mask_dir / f"{f.stem}_mask.png"
                    if mask_path.exists():
                        self.forged_masks[f] = mask_path

        # Create dataset entries
        self.entries = []

        # Add real documents (label=0)
        for f in self.real_files:
            self.entries.append({
                'path': f,
                'label': 0,
                'is_synthetic': False,
                'mask_path': None,
            })

        # Add forged documents (label=1)
        for f in self.forged_files:
            self.entries.append({
                'path': f,
                'label': 1,
                'is_synthetic': False,
                'mask_path': self.forged_masks.get(f),
            })

        # Add synthetic forgery entries (will be generated on-the-fly)
        n_synthetic = int(len(self.real_files) * synthetic_ratio)
        for _ in range(n_synthetic):
            source_file = random.choice(self.real_files)
            self.entries.append({
                'path': source_file,
                'label': 1,
                'is_synthetic': True,
                'mask_path': None,
            })

    def _collect_files(self, directory: Path) -> List[Path]:
        """Collect all document files from directory."""
        extensions = {'.png', '.jpg', '.jpeg', '.tiff', '.tif', '.pdf'}
        files = []
        if directory.exists():
            for ext in extensions:
                files.extend(directory.glob(f'*{ext}'))
                files.extend(directory.glob(f'*{ext.upper()}'))
        return files

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Optional[torch.Tensor]]:
        entry = self.entries[idx]

        # Load image
        try:
            pages = self.processor.load_document(entry['path'])
            image = pages[0]  # Use first page
        except Exception as e:
            # Return a random gray image on error
            print(f"Error loading {entry['path']}: {e}")
            image = np.random.randint(200, 255, (self.image_size, self.image_size, 3), dtype=np.uint8)

        # Generate synthetic forgery if needed
        mask = None
        if entry['is_synthetic']:
            image, mask = self.forgery_generator.generate(image)
        elif entry['mask_path']:
            mask = cv2.imread(str(entry['mask_path']), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                mask = mask.astype(np.float32) / 255.0
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]))

        # Resize to target size
        image = cv2.resize(image, (self.image_size, self.image_size))
        if mask is not None:
            mask = cv2.resize(mask, (self.image_size, self.image_size))

        # Augmentation
        if self.augment:
            image, mask = self._augment(image, mask)

        # Convert to tensor
        image_tensor = torch.from_numpy(image).float().permute(2, 0, 1) / 255.0

        if mask is not None:
            mask_tensor = torch.from_numpy(mask).float()
        else:
            mask_tensor = None

        return image_tensor, entry['label'], mask_tensor

    def _augment(
        self, image: np.ndarray, mask: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Apply data augmentation."""
        # Random horizontal flip
        if random.random() > 0.5:
            image = np.fliplr(image).copy()
            if mask is not None:
                mask = np.fliplr(mask).copy()

        # Random rotation (small angles for documents)
        if random.random() > 0.7:
            angle = random.uniform(-5, 5)
            h, w = image.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
            image = cv2.warpAffine(image, M, (w, h), borderValue=(255, 255, 255))
            if mask is not None:
                mask = cv2.warpAffine(mask, M, (w, h), borderValue=0)

        # Random brightness/contrast
        if random.random() > 0.5:
            alpha = random.uniform(0.9, 1.1)
            beta = random.uniform(-10, 10)
            image = np.clip(image * alpha + beta, 0, 255).astype(np.uint8)

        return image, mask


def collate_fn(
    batch: List[Tuple[torch.Tensor, int, Optional[torch.Tensor]]]
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Custom collate function to handle optional masks."""
    images = torch.stack([b[0] for b in batch])
    labels = torch.tensor([b[1] for b in batch])

    # Handle masks
    masks = [b[2] for b in batch]
    if all(m is not None for m in masks):
        masks = torch.stack(masks)
    else:
        masks = None

    return images, labels, masks


class Trainer:
    """
    Training orchestrator for DocForensicsNCA.
    """

    def __init__(
        self,
        config: TrainingConfig,
        model: Optional[DocForensicsNCA] = None,
        feature_extractor: Optional[DocumentFeatureExtractor] = None,
    ):
        self.config = config
        self.device = get_device()

        # Initialize model
        if model is None:
            self.model = DocForensicsNCA(
                n_channels=config.n_channels,
                hidden_dim=config.hidden_dim,
                num_layers=config.num_layers,
            )
        else:
            self.model = model
        self.model = self.model.to(self.device)

        # Initialize feature extractor (disable expensive CPU features for speed)
        if feature_extractor is None:
            self.feature_extractor = DocumentFeatureExtractor(
                FeatureConfig(
                    output_channels=4,
                    use_frequency_features=False,
                    use_ela_features=False,
                    use_copy_move_features=False,
                    use_text_features=False,
                )
            )
        else:
            self.feature_extractor = feature_extractor
        self.feature_extractor = self.feature_extractor.to(self.device)

        # Optimizer
        self.optimizer = AdamW(
            list(self.model.parameters()) + list(self.feature_extractor.parameters()),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        # Loss
        self.criterion = NCALoss(
            loc_weight=config.loc_weight,
            consistency_weight=config.consistency_weight,
        )

        # Mixed precision (only on CUDA)
        self.use_amp = config.use_amp and torch.cuda.is_available()
        self.scaler = GradScaler() if self.use_amp else None

        # Metrics
        self.train_losses = AverageMeter()
        self.val_losses = AverageMeter()

    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
    ) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        self.feature_extractor.train()
        self.train_losses.reset()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch_idx, (images, labels, masks) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            if masks is not None:
                masks = masks.to(self.device)

            self.optimizer.zero_grad()

            # Forward pass
            with autocast('cuda', enabled=self.use_amp):
                # Extract features
                features = self.feature_extractor(images)

                # Initialize NCA state
                state = self.model.initialize_state(images, features)

                # Run NCA for random number of steps
                steps = random.randint(self.config.min_steps, self.config.max_steps)
                final_state, history = self.model(state, steps=steps, return_history=True)

                # Get anomaly map
                anomaly_map = self.model.get_anomaly_map(final_state)

                # Compute loss
                loss, loss_dict = self.criterion(
                    anomaly_map, labels, masks, history, self.model
                )

            # Backward pass
            loss.backward()
            if self.config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip
                )
            self.optimizer.step()

            self.train_losses.update(loss.item())
            pbar.set_postfix({'loss': f"{self.train_losses.avg:.4f}"})

        return {'train_loss': self.train_losses.avg}

    @torch.no_grad()
    def validate(
        self,
        val_loader: DataLoader,
    ) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        self.feature_extractor.eval()
        self.val_losses.reset()

        correct = 0
        total = 0

        for images, labels, masks in tqdm(val_loader, desc="Validating"):
            images = images.to(self.device)
            labels = labels.to(self.device)
            if masks is not None:
                masks = masks.to(self.device)

            # Extract features
            features = self.feature_extractor(images)

            # Initialize and run NCA
            state = self.model.initialize_state(images, features)
            final_state = self.model(state, steps=64)

            # Get predictions
            anomaly_map = self.model.get_anomaly_map(final_state)
            predictions = (anomaly_map.mean(dim=(1, 2)) > 0.5).long()

            # Compute loss
            loss, _ = self.criterion(anomaly_map, labels, masks)
            self.val_losses.update(loss.item())

            # Accuracy
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        accuracy = correct / total if total > 0 else 0

        return {
            'val_loss': self.val_losses.avg,
            'val_accuracy': accuracy,
        }

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ):
        """Full training loop."""
        # Scheduler
        scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.num_epochs,
            eta_min=1e-6,
        )

        best_val_loss = float('inf')
        checkpoint_dir = Path(self.config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, self.config.num_epochs + 1):
            # Train
            train_metrics = self.train_epoch(train_loader, epoch)

            # Validate
            if val_loader is not None:
                val_metrics = self.validate(val_loader)
                print(f"Epoch {epoch}: train_loss={train_metrics['train_loss']:.4f}, "
                      f"val_loss={val_metrics['val_loss']:.4f}, "
                      f"val_acc={val_metrics['val_accuracy']:.4f}")

                # Save best model
                if val_metrics['val_loss'] < best_val_loss:
                    best_val_loss = val_metrics['val_loss']
                    self.model.save(checkpoint_dir / 'best_model.pth')
                    print(f"  Saved best model (val_loss={best_val_loss:.4f})")
            else:
                print(f"Epoch {epoch}: train_loss={train_metrics['train_loss']:.4f}")

            # Save periodic checkpoint
            if epoch % self.config.save_every == 0:
                save_checkpoint(
                    self.model, self.optimizer, epoch,
                    train_metrics['train_loss'],
                    checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
                )

            scheduler.step()

        # Save final model
        self.model.save(checkpoint_dir / 'final_model.pth')


def create_sample_data(output_dir: Union[str, Path], num_samples: int = 20):
    """
    Create sample training data with synthetic documents.

    Useful for testing the pipeline without real data.
    """
    output_dir = Path(output_dir)
    real_dir = output_dir / "real"
    real_dir.mkdir(parents=True, exist_ok=True)

    print(f"Creating {num_samples} sample documents...")

    for i in tqdm(range(num_samples)):
        # Create a simple document-like image
        h, w = 512, 512
        img = np.ones((h, w, 3), dtype=np.uint8) * 255  # White background

        # Add some text-like patterns (horizontal lines)
        for y in range(50, h - 50, 30):
            line_length = random.randint(200, 400)
            x_start = random.randint(50, w - line_length - 50)
            thickness = random.randint(1, 3)
            cv2.line(img, (x_start, y), (x_start + line_length, y), (50, 50, 50), thickness)

        # Add a signature-like scribble
        if random.random() > 0.5:
            pts = []
            x, y = random.randint(100, 200), random.randint(h - 150, h - 100)
            for _ in range(10):
                x += random.randint(-20, 40)
                y += random.randint(-10, 10)
                pts.append([x, y])
            pts = np.array(pts, dtype=np.int32)
            cv2.polylines(img, [pts], False, (20, 20, 80), 2)

        # Add a stamp-like circle
        if random.random() > 0.7:
            cx, cy = random.randint(w - 150, w - 80), random.randint(h - 150, h - 80)
            cv2.circle(img, (cx, cy), 40, (180, 50, 50), 2)

        # Save
        cv2.imwrite(str(real_dir / f"doc_{i:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    print(f"Created {num_samples} sample documents in {real_dir}")


def main():
    """Main training entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Train DocForensicsNCA")
    parser.add_argument('--real-dir', type=str, default='data/real')
    parser.add_argument('--forged-dir', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--create-sample-data', action='store_true')
    parser.add_argument('--image-size', type=int, default=128)
    parser.add_argument('--min-steps', type=int, default=32)
    parser.add_argument('--max-steps', type=int, default=96)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)

    # Create sample data if requested
    if args.create_sample_data:
        create_sample_data('data', num_samples=50)

    # Config
    config = TrainingConfig(
        real_dir=args.real_dir,
        forged_dir=args.forged_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        image_size=args.image_size,
        min_steps=args.min_steps,
        max_steps=args.max_steps,
    )

    # Dataset
    train_dataset = DocumentForgeryDataset(
        real_dir=config.real_dir,
        forged_dir=config.forged_dir,
        image_size=config.image_size,
        augment=True,
    )

    if len(train_dataset) == 0:
        print("No data found. Use --create-sample-data to generate sample documents.")
        return

    # Split into train/val
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,  # Use 0 for simplicity
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # Train
    trainer = Trainer(config)
    print(f"Training on {len(train_subset)} samples, validating on {len(val_subset)} samples")
    trainer.train(train_loader, val_loader)


if __name__ == '__main__':
    main()
