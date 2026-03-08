"""
Multi-Modal Feature Extraction Module

Extracts forensic features at multiple levels for document analysis:
- Pixel-level features (edges, textures, noise)
- Frequency domain features (DCT, FFT)
- Error Level Analysis (ELA)
- Copy-move detection features
- Text consistency features

Architectural Improvements:
- Modular feature extractors with registry pattern
- GPU-accelerated where possible
- Configurable feature channels
- Caching for expensive computations
"""

from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass
import numpy as np
import cv2
from scipy import fftpack
from scipy.ndimage import generic_filter

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import (
    to_tensor, to_numpy, ensure_grayscale, ensure_rgb,
    create_sobel_kernels, gaussian_kernel, apply_conv2d, get_device
)
from .document_processor import DocumentRegions


@dataclass
class FeatureConfig:
    """Configuration for feature extraction."""
    use_pixel_features: bool = True
    use_frequency_features: bool = True
    use_ela_features: bool = True
    use_copy_move_features: bool = True
    use_text_features: bool = True

    # ELA parameters
    ela_quality: int = 90
    ela_scale: float = 15.0

    # Copy-move parameters
    block_size: int = 16
    similarity_threshold: float = 0.95

    # Output
    output_channels: int = 16  # Number of feature channels for NCA


class PixelFeatureExtractor(nn.Module):
    """
    Extract low-level pixel features.

    Features:
    - Edge maps (Sobel gradients)
    - Local Binary Patterns (texture)
    - Noise residuals (high-pass filtering)
    - Color channel statistics
    """

    def __init__(self):
        super().__init__()

        # Sobel kernels
        sobel_x, sobel_y = create_sobel_kernels()
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))

        # High-pass filter for noise residual
        hp_kernel = torch.tensor([
            [-1, -1, -1],
            [-1,  8, -1],
            [-1, -1, -1],
        ], dtype=torch.float32) / 8.0
        self.register_buffer('hp_kernel', hp_kernel.view(1, 1, 3, 3))

        # SRM (Steganalysis Rich Model) filters for noise analysis
        srm_filters = self._create_srm_filters()
        self.register_buffer('srm_filters', srm_filters)

    def _create_srm_filters(self) -> torch.Tensor:
        """Create SRM filters for noise residual extraction."""
        filters = []

        # 1st order edge filter
        f1 = torch.tensor([
            [0, 0, 0],
            [0, -1, 1],
            [0, 0, 0],
        ], dtype=torch.float32)
        filters.append(f1)

        # 2nd order edge filter
        f2 = torch.tensor([
            [0, 0, 0],
            [1, -2, 1],
            [0, 0, 0],
        ], dtype=torch.float32)
        filters.append(f2)

        # 3rd order SQUARE filter
        f3 = torch.tensor([
            [-1, 2, -1],
            [2, -4, 2],
            [-1, 2, -1],
        ], dtype=torch.float32) / 4.0
        filters.append(f3)

        # Edge 3x3 filter
        f4 = torch.tensor([
            [-1, 2, -1],
            [-1, 2, -1],
            [-1, 2, -1],
        ], dtype=torch.float32) / 6.0
        filters.append(f4)

        return torch.stack(filters).unsqueeze(1)  # [4, 1, 3, 3]

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Extract pixel-level features.

        Args:
            image: Input tensor [B, 3, H, W] normalized to [0, 1]

        Returns:
            Features tensor [B, 8, H, W]
        """
        B, C, H, W = image.shape

        # Convert to grayscale for some features
        gray = 0.299 * image[:, 0] + 0.587 * image[:, 1] + 0.114 * image[:, 2]
        gray = gray.unsqueeze(1)  # [B, 1, H, W]

        features = []

        # 1. Sobel gradients (2 channels)
        sobel_x = self.sobel_x.expand(1, -1, -1, -1)
        sobel_y = self.sobel_y.expand(1, -1, -1, -1)

        grad_x = F.conv2d(gray, sobel_x, padding=1)
        grad_y = F.conv2d(gray, sobel_y, padding=1)

        features.append(grad_x)
        features.append(grad_y)

        # 2. Gradient magnitude (1 channel)
        grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        features.append(grad_mag)

        # 3. High-pass noise residual (1 channel)
        hp = F.conv2d(gray, self.hp_kernel, padding=1)
        features.append(hp)

        # 4. SRM noise features (4 channels)
        for i in range(self.srm_filters.shape[0]):
            srm_filter = self.srm_filters[i:i+1]
            srm_response = F.conv2d(gray, srm_filter, padding=1)
            features.append(srm_response)

        return torch.cat(features, dim=1)  # [B, 8, H, W]


class FrequencyFeatureExtractor:
    """
    Extract frequency domain features.

    Features:
    - DCT coefficients (JPEG artifact detection)
    - FFT magnitude spectrum
    - Block-wise frequency analysis

    Note: Uses numpy/scipy as some operations are easier on CPU
    """

    def __init__(self, block_size: int = 8):
        self.block_size = block_size

    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Extract frequency features.

        Args:
            image: Input image (H, W, 3) uint8

        Returns:
            Features (H, W, 4)
        """
        gray = ensure_grayscale(image).astype(np.float32)
        h, w = gray.shape

        features = []

        # 1. Global FFT magnitude (1 channel)
        fft = fftpack.fft2(gray)
        fft_shift = fftpack.fftshift(fft)
        magnitude = np.log1p(np.abs(fft_shift))
        magnitude = (magnitude - magnitude.min()) / (magnitude.max() - magnitude.min() + 1e-8)
        features.append(magnitude)

        # 2. Block DCT analysis for JPEG artifacts (1 channel)
        dct_artifacts = self._compute_dct_artifacts(gray)
        features.append(dct_artifacts)

        # 3. High frequency energy map (1 channel)
        hf_energy = self._compute_hf_energy(gray)
        features.append(hf_energy)

        # 4. DCT coefficient histogram deviation (1 channel)
        dct_deviation = self._compute_dct_deviation(gray)
        features.append(dct_deviation)

        return np.stack(features, axis=-1)  # [H, W, 4]

    def _compute_dct_artifacts(self, gray: np.ndarray) -> np.ndarray:
        """Detect JPEG block artifacts via DCT analysis."""
        h, w = gray.shape
        block_size = self.block_size
        artifact_map = np.zeros((h, w), dtype=np.float32)

        # Stride by block_size*2 for speed (sample every other block)
        stride = block_size * 2

        # Compute DCT for sampled blocks
        for y in range(0, h - block_size + 1, stride):
            for x in range(0, w - block_size + 1, stride):
                block = gray[y:y+block_size, x:x+block_size]
                dct_block = fftpack.dct(fftpack.dct(block.T, norm='ortho').T, norm='ortho')

                # High frequency energy ratio (indicates compression)
                low_freq_energy = np.sum(np.abs(dct_block[:4, :4]) ** 2)
                high_freq_energy = np.sum(np.abs(dct_block[4:, 4:]) ** 2)
                ratio = high_freq_energy / (low_freq_energy + 1e-8)

                artifact_map[y:y+block_size, x:x+block_size] = ratio

        # Normalize
        if artifact_map.max() > artifact_map.min():
            artifact_map = (artifact_map - artifact_map.min()) / (artifact_map.max() - artifact_map.min())

        return artifact_map

    def _compute_hf_energy(self, gray: np.ndarray) -> np.ndarray:
        """Compute local high-frequency energy."""
        # Laplacian as high-frequency detector
        gray_u8 = gray.astype(np.uint8) if gray.dtype != np.uint8 else gray
        laplacian = cv2.Laplacian(gray_u8, cv2.CV_32F)

        # Local energy via squared response
        energy = laplacian ** 2

        # Smooth with Gaussian
        energy = cv2.GaussianBlur(energy.astype(np.float32), (15, 15), 0)

        # Normalize
        if energy.max() > energy.min():
            energy = (energy - energy.min()) / (energy.max() - energy.min())

        return energy

    def _compute_dct_deviation(self, gray: np.ndarray) -> np.ndarray:
        """Compute deviation from expected DCT coefficient distribution."""
        h, w = gray.shape
        block_size = self.block_size
        deviation_map = np.zeros((h, w), dtype=np.float32)

        # Expected distribution: DCT coefficients should decay
        expected_decay = np.array([
            [1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05],
            [0.8, 0.6, 0.5, 0.3, 0.2, 0.15, 0.08, 0.04],
            [0.6, 0.5, 0.4, 0.25, 0.15, 0.1, 0.06, 0.03],
            [0.4, 0.3, 0.25, 0.2, 0.12, 0.08, 0.04, 0.02],
            [0.3, 0.2, 0.15, 0.12, 0.1, 0.06, 0.03, 0.015],
            [0.2, 0.15, 0.1, 0.08, 0.06, 0.04, 0.02, 0.01],
            [0.1, 0.08, 0.06, 0.04, 0.03, 0.02, 0.01, 0.005],
            [0.05, 0.04, 0.03, 0.02, 0.015, 0.01, 0.005, 0.002],
        ])

        # Stride by block_size*2 for speed
        stride = block_size * 2
        for y in range(0, h - block_size + 1, stride):
            for x in range(0, w - block_size + 1, stride):
                block = gray[y:y+block_size, x:x+block_size]
                dct_block = fftpack.dct(fftpack.dct(block.T, norm='ortho').T, norm='ortho')

                # Normalize DCT coefficients
                dct_norm = np.abs(dct_block) / (np.max(np.abs(dct_block)) + 1e-8)

                # Compute deviation from expected
                deviation = np.mean(np.abs(dct_norm - expected_decay))
                deviation_map[y:y+block_size, x:x+block_size] = deviation

        # Normalize
        if deviation_map.max() > deviation_map.min():
            deviation_map = (deviation_map - deviation_map.min()) / (deviation_map.max() - deviation_map.min())

        return deviation_map


class ELAFeatureExtractor:
    """
    Error Level Analysis (ELA) feature extractor.

    ELA detects regions that have been modified by comparing
    the error levels after recompression at a known quality level.
    """

    def __init__(self, quality: int = 90, scale: float = 15.0):
        """
        Args:
            quality: JPEG quality for recompression
            scale: Scale factor for error visualization
        """
        self.quality = quality
        self.scale = scale

    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Perform Error Level Analysis.

        Args:
            image: Input image (H, W, 3) uint8

        Returns:
            ELA features (H, W, 2): [ela_magnitude, ela_variance]
        """
        image = ensure_rgb(image)

        # Recompress the image
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
        _, encoded = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR), encode_param)
        recompressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        recompressed = cv2.cvtColor(recompressed, cv2.COLOR_BGR2RGB)

        # Compute error
        ela = np.abs(image.astype(np.float32) - recompressed.astype(np.float32))

        # Magnitude (across channels)
        ela_magnitude = np.mean(ela, axis=-1)
        ela_magnitude = np.clip(ela_magnitude * self.scale, 0, 255) / 255.0

        # Local variance of ELA (indicates edited regions)
        ela_gray = np.mean(ela, axis=-1)
        ela_variance = generic_filter(ela_gray, np.var, size=5)
        ela_variance = np.clip(ela_variance / 100.0, 0, 1)

        return np.stack([ela_magnitude, ela_variance], axis=-1)


class CopyMoveFeatureExtractor:
    """
    Copy-move forgery detection feature extractor.

    Detects regions that have been duplicated within the same image
    using block-based matching and keypoint analysis.
    """

    def __init__(
        self,
        block_size: int = 16,
        similarity_threshold: float = 0.9,
        min_matches: int = 5,
    ):
        self.block_size = block_size
        self.similarity_threshold = similarity_threshold
        self.min_matches = min_matches

        # ORB detector for keypoint matching
        self.orb = cv2.ORB_create(nfeatures=1000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Extract copy-move detection features.

        Args:
            image: Input image (H, W, 3) uint8

        Returns:
            Features (H, W, 2): [block_similarity, keypoint_density]
        """
        h, w = image.shape[:2]
        gray = ensure_grayscale(image)

        # 1. Block-based DCT matching
        similarity_map = self._compute_block_similarity(gray)

        # 2. Keypoint-based duplicate detection
        keypoint_map = self._compute_keypoint_duplicates(gray)

        return np.stack([similarity_map, keypoint_map], axis=-1)

    def _compute_block_similarity(self, gray: np.ndarray) -> np.ndarray:
        """Find similar blocks via DCT coefficients."""
        h, w = gray.shape
        bs = self.block_size
        similarity_map = np.zeros((h, w), dtype=np.float32)

        # Extract DCT features for each block (stride by bs for speed)
        blocks = []
        positions = []

        for y in range(0, h - bs + 1, bs):
            for x in range(0, w - bs + 1, bs):
                block = gray[y:y+bs, x:x+bs].astype(np.float32)
                dct = fftpack.dct(fftpack.dct(block.T, norm='ortho').T, norm='ortho')
                # Use top-left coefficients as feature
                feature = dct[:bs//2, :bs//2].flatten()
                feature = feature / (np.linalg.norm(feature) + 1e-8)
                blocks.append(feature)
                positions.append((y, x))

        if len(blocks) < 2:
            return similarity_map

        blocks = np.array(blocks)

        # Cap comparisons for performance
        max_blocks = min(len(blocks), 200)
        if len(blocks) > max_blocks:
            indices = np.random.choice(len(blocks), max_blocks, replace=False)
            blocks = blocks[indices]
            positions = [positions[i] for i in indices]

        # Find similar blocks (excluding neighbors)
        for i, (feat_i, pos_i) in enumerate(zip(blocks, positions)):
            for j in range(i + 1, min(len(blocks), i + 50)):
                feat_j = blocks[j]
                pos_j = positions[j]

                # Skip nearby blocks
                dist = np.sqrt((pos_i[0] - pos_j[0])**2 + (pos_i[1] - pos_j[1])**2)
                if dist < bs * 2:
                    continue

                # Compute similarity
                similarity = np.dot(feat_i, feat_j)

                if similarity > self.similarity_threshold:
                    # Mark both regions
                    y1, x1 = pos_i
                    y2, x2 = pos_j
                    similarity_map[y1:y1+bs, x1:x1+bs] = max(
                        similarity_map[y1:y1+bs, x1:x1+bs].max(), similarity
                    )
                    similarity_map[y2:y2+bs, x2:x2+bs] = max(
                        similarity_map[y2:y2+bs, x2:x2+bs].max(), similarity
                    )

        return similarity_map

    def _compute_keypoint_duplicates(self, gray: np.ndarray) -> np.ndarray:
        """Find duplicate regions via keypoint matching."""
        h, w = gray.shape
        keypoint_map = np.zeros((h, w), dtype=np.float32)

        # Detect keypoints
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)

        if descriptors is None or len(descriptors) < 10:
            return keypoint_map

        # Self-matching (find duplicates within image)
        # Split descriptors and match between halves for efficiency
        n = len(descriptors)
        mid = n // 2

        try:
            matches = self.bf.match(descriptors[:mid], descriptors[mid:])
        except cv2.error:
            return keypoint_map

        # Filter good matches
        good_matches = [m for m in matches if m.distance < 50]

        if len(good_matches) < self.min_matches:
            return keypoint_map

        # Mark matched keypoint regions
        for match in good_matches:
            kp1 = keypoints[match.queryIdx]
            kp2 = keypoints[mid + match.trainIdx]

            # Check spatial distance (duplicates should be far apart)
            dist = np.sqrt((kp1.pt[0] - kp2.pt[0])**2 + (kp1.pt[1] - kp2.pt[1])**2)

            if dist > 50:  # Minimum distance threshold
                # Mark regions around keypoints
                size = int(kp1.size * 2)
                x1, y1 = int(kp1.pt[0]), int(kp1.pt[1])
                x2, y2 = int(kp2.pt[0]), int(kp2.pt[1])

                # Safe bounds
                y1_min, y1_max = max(0, y1-size), min(h, y1+size)
                x1_min, x1_max = max(0, x1-size), min(w, x1+size)
                y2_min, y2_max = max(0, y2-size), min(h, y2+size)
                x2_min, x2_max = max(0, x2-size), min(w, x2+size)

                score = 1.0 - match.distance / 100.0
                keypoint_map[y1_min:y1_max, x1_min:x1_max] = max(
                    keypoint_map[y1_min:y1_max, x1_min:x1_max].max(), score
                )
                keypoint_map[y2_min:y2_max, x2_min:x2_max] = max(
                    keypoint_map[y2_min:y2_max, x2_min:x2_max].max(), score
                )

        return keypoint_map


class TextConsistencyExtractor:
    """
    Extract text consistency features.

    Analyzes:
    - Font consistency across regions
    - Baseline alignment
    - Character spacing patterns
    - OCR confidence variations
    """

    def __init__(self):
        # Check for OCR availability
        try:
            import pytesseract
            self.has_tesseract = True
            self.pytesseract = pytesseract
        except ImportError:
            self.has_tesseract = False

    def extract(
        self,
        image: np.ndarray,
        text_regions: List,
    ) -> np.ndarray:
        """
        Extract text consistency features.

        Args:
            image: Input image (H, W, 3) uint8
            text_regions: List of text region bounding boxes

        Returns:
            Features (H, W, 2): [consistency_score, confidence_map]
        """
        h, w = image.shape[:2]
        consistency_map = np.zeros((h, w), dtype=np.float32)
        confidence_map = np.zeros((h, w), dtype=np.float32)

        if not self.has_tesseract or len(text_regions) == 0:
            return np.stack([consistency_map, confidence_map], axis=-1)

        gray = ensure_grayscale(image)

        region_features = []

        for region in text_regions:
            x, y, rw, rh = region.coords
            roi = gray[y:y+rh, x:x+rw]

            if roi.size == 0:
                continue

            # Get OCR data
            try:
                data = self.pytesseract.image_to_data(
                    roi, output_type=self.pytesseract.Output.DICT
                )

                # Extract confidence scores
                confidences = [
                    float(c) for c in data['conf'] if int(c) > 0
                ]

                if confidences:
                    avg_conf = np.mean(confidences)
                    conf_var = np.var(confidences)

                    # Store for comparison
                    region_features.append({
                        'bbox': (x, y, rw, rh),
                        'avg_conf': avg_conf,
                        'conf_var': conf_var,
                        'confidences': confidences,
                    })

                    # Fill confidence map
                    confidence_map[y:y+rh, x:x+rw] = avg_conf / 100.0

            except Exception:
                continue

        # Compute consistency across regions
        if len(region_features) > 1:
            all_conf = [r['avg_conf'] for r in region_features]
            global_mean = np.mean(all_conf)
            global_std = np.std(all_conf) + 1e-8

            for rf in region_features:
                x, y, rw, rh = rf['bbox']
                # Deviation from global mean indicates inconsistency
                deviation = abs(rf['avg_conf'] - global_mean) / global_std
                consistency_score = np.exp(-deviation)  # Higher = more consistent
                consistency_map[y:y+rh, x:x+rw] = 1.0 - consistency_score

        return np.stack([consistency_map, confidence_map], axis=-1)


class DocumentFeatureExtractor(nn.Module):
    """
    Main feature extractor combining all forensic features.

    Combines:
    - Pixel features (8 channels)
    - Frequency features (4 channels)
    - ELA features (2 channels)
    - Copy-move features (2 channels)
    - Text consistency features (2 channels)

    Total: 18 channels + 3 RGB = 21 input channels for NCA
    """

    def __init__(self, config: Optional[FeatureConfig] = None):
        super().__init__()

        self.config = config or FeatureConfig()
        self.device = get_device()

        # Sub-extractors
        self.pixel_extractor = PixelFeatureExtractor()
        self.frequency_extractor = FrequencyFeatureExtractor()
        self.ela_extractor = ELAFeatureExtractor(
            quality=self.config.ela_quality,
            scale=self.config.ela_scale,
        )
        self.copy_move_extractor = CopyMoveFeatureExtractor(
            block_size=self.config.block_size,
            similarity_threshold=self.config.similarity_threshold,
        )
        self.text_extractor = TextConsistencyExtractor()

        # Learned projection to desired output channels
        self.projection = nn.Conv2d(
            in_channels=21,  # Total raw features
            out_channels=self.config.output_channels,
            kernel_size=1,
            bias=True,
        )

    def forward(
        self,
        image: torch.Tensor,
        regions: Optional[DocumentRegions] = None,
    ) -> torch.Tensor:
        """
        Extract all features from image.

        Args:
            image: Input tensor [B, 3, H, W] normalized to [0, 1]
            regions: Optional detected regions for text analysis

        Returns:
            Feature tensor [B, output_channels, H, W]
        """
        B, C, H, W = image.shape
        device = image.device

        all_features = [image]  # Start with RGB (3 channels)

        # 1. Pixel features (on GPU)
        if self.config.use_pixel_features:
            self.pixel_extractor = self.pixel_extractor.to(device)
            pixel_feats = self.pixel_extractor(image)  # [B, 8, H, W]
            all_features.append(pixel_feats)

        # 2-4. CPU-based features (process per batch item)
        freq_feats_list = []
        ela_feats_list = []
        copy_move_feats_list = []
        text_feats_list = []

        for b in range(B):
            img_np = (image[b].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

            # Frequency features
            if self.config.use_frequency_features:
                freq = self.frequency_extractor.extract(img_np)
                freq_feats_list.append(torch.from_numpy(freq).permute(2, 0, 1))

            # ELA features
            if self.config.use_ela_features:
                ela = self.ela_extractor.extract(img_np)
                ela_feats_list.append(torch.from_numpy(ela).permute(2, 0, 1))

            # Copy-move features
            if self.config.use_copy_move_features:
                copy_move = self.copy_move_extractor.extract(img_np)
                copy_move_feats_list.append(torch.from_numpy(copy_move).permute(2, 0, 1))

            # Text consistency features
            if self.config.use_text_features and regions is not None:
                text = self.text_extractor.extract(img_np, regions.text_regions)
                text_feats_list.append(torch.from_numpy(text).permute(2, 0, 1))

        # Stack and move to device
        if freq_feats_list:
            freq_feats = torch.stack(freq_feats_list).to(device, dtype=image.dtype)
            all_features.append(freq_feats)

        if ela_feats_list:
            ela_feats = torch.stack(ela_feats_list).to(device, dtype=image.dtype)
            all_features.append(ela_feats)

        if copy_move_feats_list:
            copy_move_feats = torch.stack(copy_move_feats_list).to(device, dtype=image.dtype)
            all_features.append(copy_move_feats)

        if text_feats_list:
            text_feats = torch.stack(text_feats_list).to(device, dtype=image.dtype)
            all_features.append(text_feats)
        elif self.config.use_text_features:
            # Add zeros if no regions provided
            text_feats = torch.zeros(B, 2, H, W, device=device, dtype=image.dtype)
            all_features.append(text_feats)

        # Concatenate all features
        combined = torch.cat(all_features, dim=1)

        # Rebuild projection if input channels changed
        if combined.shape[1] != self.projection.in_channels:
            self.projection = nn.Conv2d(
                in_channels=combined.shape[1],
                out_channels=self.config.output_channels,
                kernel_size=1,
                bias=True,
            ).to(device, dtype=combined.dtype)

        # Project to output channels
        self.projection = self.projection.to(device)
        output = self.projection(combined)

        return output

    def extract_numpy(
        self,
        image: np.ndarray,
        regions: Optional[DocumentRegions] = None,
    ) -> np.ndarray:
        """
        Convenience method for numpy input/output.

        Args:
            image: Input image (H, W, 3) uint8
            regions: Optional detected regions

        Returns:
            Features (H, W, output_channels)
        """
        # Convert to tensor
        tensor = torch.from_numpy(image).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        tensor = tensor.to(self.device)

        # Extract features
        with torch.no_grad():
            features = self.forward(tensor, regions)

        # Convert back to numpy
        return features[0].permute(1, 2, 0).cpu().numpy()
