"""
Neural Cellular Automata Core Module

Implements the NCA model for document forensics:
- Each cell (pixel) maintains a state vector
- Cells communicate with neighbors via learned rules
- Cells reach consensus on anomaly detection through local interactions

This approach provides:
- Explainability: Watch detection evolve step by step
- Efficiency: ~50K parameters vs millions for CNNs
- Robustness: Local rules generalize to different document sizes

Architectural Improvements:
- Added alive masking for efficiency
- Multiple perception modes (Sobel, Laplacian, identity)
- Configurable update rule architecture
- Support for persistence and regeneration training
- Gradient checkpointing for memory efficiency
"""

from typing import Optional, Tuple, List, Dict, Union
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .utils import create_sobel_kernels, get_device


class PerceptionModule(nn.Module):
    """
    Perceive local neighborhood via fixed filters.

    Each cell perceives:
    - Its own state
    - Horizontal gradient (Sobel X)
    - Vertical gradient (Sobel Y)
    - Laplacian (2nd order)

    This gives the cell information about local structure and gradients.
    """

    def __init__(self, n_channels: int, use_laplacian: bool = True):
        super().__init__()
        self.n_channels = n_channels
        self.use_laplacian = use_laplacian

        # Sobel filters
        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1],
        ], dtype=torch.float32) / 8.0

        sobel_y = torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1],
        ], dtype=torch.float32) / 8.0

        # Expand for all channels: [n_channels, 1, 3, 3]
        sobel_x = sobel_x.view(1, 1, 3, 3).repeat(n_channels, 1, 1, 1)
        sobel_y = sobel_y.view(1, 1, 3, 3).repeat(n_channels, 1, 1, 1)

        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

        if use_laplacian:
            laplacian = torch.tensor([
                [0, 1, 0],
                [1, -4, 1],
                [0, 1, 0],
            ], dtype=torch.float32)
            laplacian = laplacian.view(1, 1, 3, 3).repeat(n_channels, 1, 1, 1)
            self.register_buffer('laplacian', laplacian)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply perception filters.

        Args:
            x: State tensor [B, C, H, W]

        Returns:
            Perception tensor [B, C * num_filters, H, W]
            where num_filters = 3 (identity, sobel_x, sobel_y) or 4 with Laplacian
        """
        # Identity (own state)
        identity = x

        # Sobel gradients (grouped convolution for efficiency)
        grad_x = F.conv2d(x, self.sobel_x, padding=1, groups=self.n_channels)
        grad_y = F.conv2d(x, self.sobel_y, padding=1, groups=self.n_channels)

        if self.use_laplacian:
            lap = F.conv2d(x, self.laplacian, padding=1, groups=self.n_channels)
            return torch.cat([identity, grad_x, grad_y, lap], dim=1)

        return torch.cat([identity, grad_x, grad_y], dim=1)

    @property
    def output_channels(self) -> int:
        """Number of output channels per input channel."""
        return 4 if self.use_laplacian else 3


class UpdateModule(nn.Module):
    """
    Learned update rule for NCA.

    Takes perception vector and outputs state update.
    Uses a small MLP with ReLU activations.
    Final layer initialized to zero for stable training.
    """

    def __init__(
        self,
        perception_dim: int,
        n_channels: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
    ):
        super().__init__()

        layers = []

        # Input layer
        layers.append(nn.Conv2d(perception_dim, hidden_dim, kernel_size=1))
        layers.append(nn.ReLU(inplace=True))

        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1))
            layers.append(nn.ReLU(inplace=True))

        # Output layer (initialized to zero)
        output_layer = nn.Conv2d(hidden_dim, n_channels, kernel_size=1)
        nn.init.zeros_(output_layer.weight)
        nn.init.zeros_(output_layer.bias)
        layers.append(output_layer)

        self.network = nn.Sequential(*layers)

    def forward(self, perception: torch.Tensor) -> torch.Tensor:
        """
        Compute state update from perception.

        Args:
            perception: [B, perception_dim, H, W]

        Returns:
            Update tensor [B, n_channels, H, W]
        """
        return self.network(perception)


class DocForensicsNCA(nn.Module):
    """
    Neural Cellular Automata for document anomaly detection.

    Cell State Channels (default 24):
    - [0-2]: RGB (visible representation)
    - [3]: Alpha/alive mask
    - [4-7]: Feature channels (from feature extractor)
    - [8-15]: Hidden communication channels
    - [16-19]: Intermediate processing
    - [20-21]: Anomaly scores (genuine, forged)
    - [22-23]: Confidence channels

    Key Properties:
    - Local rules: Each cell only sees 3x3 neighborhood
    - Stochastic updates: Asynchronous for robustness
    - Residual updates: Stable training dynamics
    """

    # Channel indices
    RGB_CHANNELS = slice(0, 3)
    ALPHA_CHANNEL = 3
    FEATURE_CHANNELS = slice(4, 8)
    HIDDEN_CHANNELS = slice(8, 16)
    PROCESSING_CHANNELS = slice(16, 20)
    ANOMALY_CHANNELS = slice(20, 22)  # [genuine, forged]
    CONFIDENCE_CHANNELS = slice(22, 24)

    def __init__(
        self,
        n_channels: int = 24,
        hidden_dim: int = 128,
        num_layers: int = 2,
        use_laplacian: bool = True,
        alive_threshold: float = 0.1,
        update_prob: float = 0.5,
        use_gradient_checkpointing: bool = False,
    ):
        """
        Initialize the NCA model.

        Args:
            n_channels: Total state channels per cell
            hidden_dim: Hidden dimension in update MLP
            num_layers: Number of layers in update MLP
            use_laplacian: Whether to include Laplacian in perception
            alive_threshold: Alpha threshold for alive mask
            update_prob: Probability of updating each cell
            use_gradient_checkpointing: Trade compute for memory
        """
        super().__init__()

        self.n_channels = n_channels
        self.alive_threshold = alive_threshold
        self.update_prob = update_prob
        self.use_gradient_checkpointing = use_gradient_checkpointing

        # Perception module
        self.perception = PerceptionModule(n_channels, use_laplacian)
        perception_dim = n_channels * self.perception.output_channels

        # Update module
        self.update_module = UpdateModule(
            perception_dim=perception_dim,
            n_channels=n_channels,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        )

    def perceive(self, x: torch.Tensor) -> torch.Tensor:
        """
        Each cell perceives its neighbors.

        Args:
            x: State tensor [B, C, H, W]

        Returns:
            Perception tensor [B, C * num_filters, H, W]
        """
        return self.perception(x)

    def get_alive_mask(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute alive mask based on alpha channel.

        A cell is alive if it or any of its neighbors has alpha > threshold.

        Args:
            x: State tensor [B, C, H, W]

        Returns:
            Alive mask [B, 1, H, W]
        """
        alpha = x[:, self.ALPHA_CHANNEL:self.ALPHA_CHANNEL+1]

        # Max pool to check if any neighbor is alive
        alive = F.max_pool2d(
            alpha, kernel_size=3, stride=1, padding=1
        ) > self.alive_threshold

        return alive.float()

    def update(
        self,
        x: torch.Tensor,
        training: bool = True,
    ) -> torch.Tensor:
        """
        Apply one update step.

        Args:
            x: Current state [B, C, H, W]
            training: Whether in training mode (enables stochastic updates)

        Returns:
            Updated state [B, C, H, W]
        """
        # Compute perception
        perception = self.perceive(x)

        # Compute update
        if self.use_gradient_checkpointing and self.training:
            dx = checkpoint(self.update_module, perception, use_reentrant=False)
        else:
            dx = self.update_module(perception)

        # Stochastic update mask (asynchronous updates)
        if training and self.update_prob < 1.0:
            mask = (
                torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device)
                > (1.0 - self.update_prob)
            ).float()
        else:
            mask = 1.0

        # Alive mask
        alive_mask = self.get_alive_mask(x)

        # Residual update with masks
        x = x + dx * mask * alive_mask

        return x

    def forward(
        self,
        x: torch.Tensor,
        steps: int = 64,
        return_history: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        """
        Run NCA for multiple steps.

        Args:
            x: Initial state [B, C, H, W]
            steps: Number of update steps
            return_history: Whether to return intermediate states

        Returns:
            Final state, or (final state, history list) if return_history=True
        """
        history = [x.detach().clone()] if return_history else None

        for _ in range(steps):
            x = self.update(x, training=self.training)
            if return_history:
                history.append(x.detach().clone())

        if return_history:
            return x, history
        return x

    def get_anomaly_map(self, state: torch.Tensor) -> torch.Tensor:
        """
        Extract anomaly probability map from state.

        Channels 20-21 contain [genuine_score, forged_score].
        Apply softmax to get probabilities.

        Args:
            state: NCA state [B, C, H, W]

        Returns:
            Anomaly probability map [B, H, W]
        """
        scores = state[:, self.ANOMALY_CHANNELS]  # [B, 2, H, W]
        probs = F.softmax(scores, dim=1)
        return probs[:, 1]  # Return forgery probability

    def get_confidence_map(self, state: torch.Tensor) -> torch.Tensor:
        """
        Extract confidence map from state.

        Args:
            state: NCA state [B, C, H, W]

        Returns:
            Confidence map [B, H, W]
        """
        confidence = state[:, self.CONFIDENCE_CHANNELS]  # [B, 2, H, W]
        # Average and sigmoid for [0, 1] range
        return torch.sigmoid(confidence.mean(dim=1))

    def initialize_state(
        self,
        image: torch.Tensor,
        features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Initialize NCA state from image and optional features.

        Args:
            image: Input image [B, 3, H, W] normalized to [0, 1]
            features: Optional feature tensor [B, F, H, W]

        Returns:
            Initial state [B, n_channels, H, W]
        """
        B, _, H, W = image.shape
        device = image.device
        dtype = image.dtype

        # Initialize full state
        state = torch.zeros(B, self.n_channels, H, W, device=device, dtype=dtype)

        # RGB channels
        state[:, self.RGB_CHANNELS] = image

        # Alpha channel (all pixels alive initially)
        state[:, self.ALPHA_CHANNEL] = 1.0

        # Feature channels (if provided)
        if features is not None:
            n_features = min(features.shape[1], 4)
            state[:, self.FEATURE_CHANNELS][:, :n_features] = features[:, :n_features]

        # Initialize anomaly scores to neutral
        state[:, self.ANOMALY_CHANNELS] = 0.0

        # Initialize confidence to low
        state[:, self.CONFIDENCE_CHANNELS] = -2.0  # Sigmoid(-2) ≈ 0.12

        return state

    def save(self, path: Union[str, Path]):
        """Save model weights and config."""
        path = Path(path)
        torch.save({
            'state_dict': self.state_dict(),
            'config': {
                'n_channels': self.n_channels,
                'hidden_dim': self.update_module.network[0].out_channels,
                'alive_threshold': self.alive_threshold,
                'update_prob': self.update_prob,
            }
        }, path)

    @classmethod
    def load(cls, path: Union[str, Path], device: Optional[torch.device] = None) -> 'DocForensicsNCA':
        """Load model from checkpoint."""
        path = Path(path)
        if device is None:
            device = get_device()

        checkpoint = torch.load(path, map_location=device)
        config = checkpoint['config']

        model = cls(
            n_channels=config['n_channels'],
            hidden_dim=config['hidden_dim'],
            alive_threshold=config['alive_threshold'],
            update_prob=config['update_prob'],
        )
        model.load_state_dict(checkpoint['state_dict'])
        model.to(device)
        model.eval()

        return model


class NCALoss(nn.Module):
    """
    Combined loss function for training the NCA.

    Components:
    - Classification loss: BCE for document-level forgery detection
    - Localization loss: BCE for pixel-level forgery mask
    - Consistency loss: Encourage stable predictions across steps
    - Alive loss: Encourage meaningful alive patterns
    """

    def __init__(
        self,
        loc_weight: float = 0.5,
        consistency_weight: float = 0.1,
        alive_weight: float = 0.01,
    ):
        super().__init__()
        self.loc_weight = loc_weight
        self.consistency_weight = consistency_weight
        self.alive_weight = alive_weight

    def forward(
        self,
        anomaly_map: torch.Tensor,
        labels: torch.Tensor,
        masks: Optional[torch.Tensor] = None,
        history: Optional[List[torch.Tensor]] = None,
        nca: Optional[DocForensicsNCA] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute combined loss.

        Args:
            anomaly_map: Predicted anomaly map [B, H, W]
            labels: Document-level labels [B] (0=genuine, 1=forged)
            masks: Optional pixel-level masks [B, H, W]
            history: Optional list of intermediate states for consistency loss
            nca: NCA model for extracting anomaly maps from history

        Returns:
            Total loss and dict of individual losses
        """
        losses = {}

        # 1. Classification loss (global prediction)
        global_pred = anomaly_map.mean(dim=(1, 2))  # Average over spatial dims
        cls_loss = F.binary_cross_entropy(global_pred, labels.float())
        losses['cls_loss'] = cls_loss.item()

        total_loss = cls_loss

        # 2. Localization loss (if masks provided)
        if masks is not None:
            loc_loss = F.binary_cross_entropy(anomaly_map, masks.float())
            losses['loc_loss'] = loc_loss.item()
            total_loss = total_loss + self.loc_weight * loc_loss

        # 3. Consistency loss (predictions should stabilize)
        if history is not None and nca is not None and len(history) > 1:
            # Compare predictions at different steps
            final_anomaly = anomaly_map.detach()

            # Check intermediate steps
            mid_idx = len(history) // 2
            mid_state = history[mid_idx]
            mid_anomaly = nca.get_anomaly_map(mid_state)

            consistency_loss = F.mse_loss(mid_anomaly, final_anomaly)
            losses['consistency_loss'] = consistency_loss.item()
            total_loss = total_loss + self.consistency_weight * consistency_loss

        # 4. Alive loss (encourage spread of alive cells)
        # This helps prevent collapse to trivial solutions
        if history is not None and nca is not None:
            final_state = history[-1]
            alive_mask = nca.get_alive_mask(final_state)
            alive_ratio = alive_mask.mean()

            # Penalize if too few or too many cells are alive
            target_ratio = 0.5
            alive_loss = (alive_ratio - target_ratio) ** 2
            losses['alive_loss'] = alive_loss.item()
            total_loss = total_loss + self.alive_weight * alive_loss

        losses['total_loss'] = total_loss.item()

        return total_loss, losses


class PooledNCA(nn.Module):
    """
    NCA with pooling for multi-scale processing.

    Useful for large documents where full-resolution NCA
    would be too slow. Runs NCA at reduced resolution
    and upsamples results.
    """

    def __init__(
        self,
        nca: DocForensicsNCA,
        pool_factor: int = 2,
    ):
        super().__init__()
        self.nca = nca
        self.pool_factor = pool_factor

    def forward(
        self,
        x: torch.Tensor,
        steps: int = 64,
        return_history: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        """Run NCA at pooled resolution."""
        _, _, H, W = x.shape

        # Pool input
        if self.pool_factor > 1:
            x_pooled = F.avg_pool2d(x, self.pool_factor)
        else:
            x_pooled = x

        # Run NCA
        result = self.nca(x_pooled, steps, return_history)

        # Upsample output
        if self.pool_factor > 1:
            if return_history:
                final_state, history = result
                final_state = F.interpolate(
                    final_state, size=(H, W), mode='bilinear', align_corners=False
                )
                history = [
                    F.interpolate(h, size=(H, W), mode='bilinear', align_corners=False)
                    for h in history
                ]
                return final_state, history
            else:
                return F.interpolate(
                    result, size=(H, W), mode='bilinear', align_corners=False
                )

        return result
