"""
Utility functions for DocForensicsNCA
"""

import os
from pathlib import Path
from typing import Union, Tuple, Optional, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import cv2


def get_device() -> torch.device:
    """Get the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_tensor(
    image: Union[np.ndarray, Image.Image],
    device: Optional[torch.device] = None,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Convert image to tensor.

    Args:
        image: Input image (HWC numpy array or PIL Image)
        device: Target device
        normalize: Whether to normalize to [0, 1]

    Returns:
        Tensor of shape [1, C, H, W]
    """
    if isinstance(image, Image.Image):
        image = np.array(image)

    if image.dtype == np.uint8 and normalize:
        image = image.astype(np.float32) / 255.0

    # Handle grayscale
    if len(image.shape) == 2:
        image = np.expand_dims(image, axis=-1)

    # HWC -> CHW
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)

    if device is not None:
        tensor = tensor.to(device)

    return tensor


def to_numpy(tensor: torch.Tensor, denormalize: bool = True) -> np.ndarray:
    """
    Convert tensor to numpy array.

    Args:
        tensor: Input tensor [B, C, H, W] or [C, H, W] or [H, W]
        denormalize: Whether to convert from [0, 1] to [0, 255]

    Returns:
        Numpy array (HWC format, uint8 if denormalized)
    """
    if tensor.dim() == 4:
        tensor = tensor[0]

    if tensor.dim() == 3:
        # CHW -> HWC
        array = tensor.detach().cpu().permute(1, 2, 0).numpy()
    else:
        array = tensor.detach().cpu().numpy()

    if denormalize:
        array = np.clip(array * 255, 0, 255).astype(np.uint8)

    return array


def resize_to_multiple(
    image: np.ndarray,
    multiple: int = 32,
    max_size: int = 1024,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Resize image so dimensions are multiples of `multiple`.

    Args:
        image: Input image (HWC)
        multiple: Dimensions will be multiples of this
        max_size: Maximum dimension size

    Returns:
        Resized image and original size for restoration
    """
    original_size = (image.shape[1], image.shape[0])  # (W, H)

    h, w = image.shape[:2]

    # Scale down if too large
    scale = min(max_size / max(h, w), 1.0)
    if scale < 1.0:
        w = int(w * scale)
        h = int(h * scale)

    # Round to multiple
    new_w = ((w + multiple - 1) // multiple) * multiple
    new_h = ((h + multiple - 1) // multiple) * multiple

    if (new_w, new_h) != (image.shape[1], image.shape[0]):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    return image, original_size


def restore_size(image: np.ndarray, original_size: Tuple[int, int]) -> np.ndarray:
    """Restore image to original size."""
    if (image.shape[1], image.shape[0]) != original_size:
        image = cv2.resize(image, original_size, interpolation=cv2.INTER_LINEAR)
    return image


def create_sobel_kernels() -> Tuple[torch.Tensor, torch.Tensor]:
    """Create Sobel filter kernels for gradient computation."""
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

    return sobel_x, sobel_y


def create_laplacian_kernel() -> torch.Tensor:
    """Create Laplacian kernel for edge detection."""
    return torch.tensor([
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0],
    ], dtype=torch.float32)


def gaussian_kernel(size: int = 5, sigma: float = 1.0) -> torch.Tensor:
    """Create a Gaussian kernel."""
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    grid = torch.stack(torch.meshgrid(coords, coords, indexing='ij'), dim=-1)
    kernel = torch.exp(-torch.sum(grid ** 2, dim=-1) / (2 * sigma ** 2))
    return kernel / kernel.sum()


def apply_conv2d(
    image: torch.Tensor,
    kernel: torch.Tensor,
    padding: str = 'same',
) -> torch.Tensor:
    """
    Apply 2D convolution with a kernel.

    Args:
        image: Input tensor [B, C, H, W]
        kernel: Convolution kernel [kH, kW]
        padding: Padding mode ('same' or 'valid')

    Returns:
        Convolved tensor
    """
    # Expand kernel for all channels
    C = image.shape[1]
    kernel = kernel.view(1, 1, *kernel.shape).repeat(C, 1, 1, 1)
    kernel = kernel.to(image.device, image.dtype)

    if padding == 'same':
        pad_h = kernel.shape[2] // 2
        pad_w = kernel.shape[3] // 2
        image = F.pad(image, (pad_w, pad_w, pad_h, pad_h), mode='reflect')
        padding_val = 0
    else:
        padding_val = 0

    return F.conv2d(image, kernel, padding=padding_val, groups=C)


def compute_image_hash(image: np.ndarray, hash_size: int = 8) -> str:
    """Compute perceptual hash of an image for caching."""
    # Resize
    resized = cv2.resize(image, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    if len(resized.shape) == 3:
        resized = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    # Compute difference hash
    diff = resized[:, 1:] > resized[:, :-1]
    return ''.join(str(int(b)) for b in diff.flatten())


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    """Ensure image is in RGB format."""
    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    elif image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return image


def ensure_grayscale(image: np.ndarray) -> np.ndarray:
    """Ensure image is in grayscale format."""
    if len(image.shape) == 3:
        if image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        elif image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        elif image.shape[2] == 1:
            return image[:, :, 0]
    return image


class AverageMeter:
    """Computes and stores the average and current value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def seed_everything(seed: int = 42):
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: Union[str, Path],
    **kwargs,
):
    """Save a training checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        **kwargs,
    }
    torch.save(checkpoint, path)


def load_checkpoint(
    path: Union[str, Path],
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None,
) -> dict:
    """Load a training checkpoint."""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint
