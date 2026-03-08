"""
Document Processor Module

Handles loading various document formats (PDF, images) and extracting
semantic regions for forensic analysis.
"""

import io
import os
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union
from dataclasses import dataclass, field

import numpy as np
import cv2
from PIL import Image

# PDF processing
try:
    import fitz  # PyMuPDF
    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False

try:
    from pdf2image import convert_from_path
    HAS_PDF2IMAGE = True
except ImportError:
    HAS_PDF2IMAGE = False

from .utils import ensure_rgb, resize_to_multiple


@dataclass
class BoundingBox:
    """Represents a bounding box with optional label."""
    x: int
    y: int
    width: int
    height: int
    label: str = ""
    confidence: float = 1.0

    @property
    def coords(self) -> Tuple[int, int, int, int]:
        """Return (x, y, w, h) tuple."""
        return (self.x, self.y, self.width, self.height)

    @property
    def xyxy(self) -> Tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) tuple."""
        return (self.x, self.y, self.x + self.width, self.y + self.height)

    def area(self) -> int:
        """Return area of bounding box."""
        return self.width * self.height


@dataclass
class DocumentRegions:
    """Container for detected document regions."""
    text_regions: List[BoundingBox] = field(default_factory=list)
    signature_regions: List[BoundingBox] = field(default_factory=list)
    stamp_regions: List[BoundingBox] = field(default_factory=list)
    image_regions: List[BoundingBox] = field(default_factory=list)
    table_regions: List[BoundingBox] = field(default_factory=list)
    line_regions: List[BoundingBox] = field(default_factory=list)

    def all_regions(self) -> List[BoundingBox]:
        """Return all regions as a flat list."""
        return (
            self.text_regions +
            self.signature_regions +
            self.stamp_regions +
            self.image_regions +
            self.table_regions +
            self.line_regions
        )


@dataclass
class DocumentMetadata:
    """Container for document metadata."""
    file_path: str
    file_size: int
    file_type: str
    creation_date: Optional[str] = None
    modification_date: Optional[str] = None
    author: Optional[str] = None
    producer: Optional[str] = None
    creator: Optional[str] = None
    title: Optional[str] = None
    num_pages: int = 1
    fonts: List[str] = field(default_factory=list)
    has_encryption: bool = False
    has_javascript: bool = False
    suspicious_flags: List[str] = field(default_factory=list)


class DocumentProcessor:
    """
    Convert various document formats to analyzable format.

    Supports:
    - PDF files (via PyMuPDF or pdf2image)
    - Images (PNG, JPG, TIFF, BMP)
    - Document images

    Architectural Improvements:
    - Added support for multiple PDF backends
    - Region extraction uses adaptive thresholding
    - Better handling of multi-page documents
    - Caching support for repeated processing
    """

    SUPPORTED_IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp', '.webp'}
    SUPPORTED_PDF_EXTENSIONS = {'.pdf'}

    def __init__(
        self,
        dpi: int = 150,
        max_dimension: int = 2048,
        resize_multiple: int = 32,
    ):
        """
        Initialize the document processor.

        Args:
            dpi: DPI for PDF rendering
            max_dimension: Maximum image dimension
            resize_multiple: Resize to multiple of this value for NCA
        """
        self.dpi = dpi
        self.max_dimension = max_dimension
        self.resize_multiple = resize_multiple

        # Verify PDF support
        if not HAS_PYMUPDF and not HAS_PDF2IMAGE:
            print("Warning: No PDF library found. PDF support disabled.")

    def load_document(self, file_path: Union[str, Path]) -> List[np.ndarray]:
        """
        Load document and convert to images.

        Args:
            file_path: Path to document file

        Returns:
            List of page images as numpy arrays (RGB, uint8)
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        ext = file_path.suffix.lower()

        if ext in self.SUPPORTED_PDF_EXTENSIONS:
            return self._load_pdf(file_path)
        elif ext in self.SUPPORTED_IMAGE_EXTENSIONS:
            return self._load_image(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    def _load_pdf(self, file_path: Path) -> List[np.ndarray]:
        """Load PDF and render pages as images."""
        if HAS_PYMUPDF:
            return self._load_pdf_pymupdf(file_path)
        elif HAS_PDF2IMAGE:
            return self._load_pdf_pdf2image(file_path)
        else:
            raise RuntimeError("No PDF library available")

    def _load_pdf_pymupdf(self, file_path: Path) -> List[np.ndarray]:
        """Load PDF using PyMuPDF (fitz)."""
        pages = []
        doc = fitz.open(file_path)

        try:
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)

                # Calculate zoom factor for desired DPI
                zoom = self.dpi / 72.0
                mat = fitz.Matrix(zoom, zoom)

                # Render page to pixmap
                pix = page.get_pixmap(matrix=mat, alpha=False)

                # Convert to numpy array
                img = np.frombuffer(pix.samples, dtype=np.uint8)
                img = img.reshape(pix.height, pix.width, pix.n)

                # Ensure RGB
                img = ensure_rgb(img)

                # Resize if needed
                img, _ = resize_to_multiple(
                    img,
                    multiple=self.resize_multiple,
                    max_size=self.max_dimension,
                )

                pages.append(img)
        finally:
            doc.close()

        return pages

    def _load_pdf_pdf2image(self, file_path: Path) -> List[np.ndarray]:
        """Load PDF using pdf2image."""
        pil_images = convert_from_path(
            file_path,
            dpi=self.dpi,
            fmt='RGB',
        )

        pages = []
        for pil_img in pil_images:
            img = np.array(pil_img)
            img, _ = resize_to_multiple(
                img,
                multiple=self.resize_multiple,
                max_size=self.max_dimension,
            )
            pages.append(img)

        return pages

    def _load_image(self, file_path: Path) -> List[np.ndarray]:
        """Load image file."""
        img = cv2.imread(str(file_path))
        if img is None:
            # Try with PIL as fallback
            pil_img = Image.open(file_path)
            img = np.array(pil_img.convert('RGB'))
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img, _ = resize_to_multiple(
            img,
            multiple=self.resize_multiple,
            max_size=self.max_dimension,
        )

        return [img]

    def extract_regions(self, page_image: np.ndarray) -> DocumentRegions:
        """
        Segment document into semantic regions.

        Uses a combination of:
        - Morphological operations for text block detection
        - Contour analysis for signatures/stamps
        - Connected component analysis for images

        Args:
            page_image: Page image as numpy array (RGB)

        Returns:
            DocumentRegions containing detected regions
        """
        regions = DocumentRegions()

        # Convert to grayscale
        gray = cv2.cvtColor(page_image, cv2.COLOR_RGB2GRAY)

        # Detect text regions
        regions.text_regions = self._detect_text_regions(gray)

        # Detect lines (horizontal/vertical)
        regions.line_regions = self._detect_lines(gray)

        # Detect potential signature regions
        regions.signature_regions = self._detect_signatures(gray, page_image)

        # Detect stamp/seal regions
        regions.stamp_regions = self._detect_stamps(page_image)

        # Detect embedded images
        regions.image_regions = self._detect_images(gray, page_image)

        # Detect tables
        regions.table_regions = self._detect_tables(gray, regions.line_regions)

        return regions

    def _detect_text_regions(self, gray: np.ndarray) -> List[BoundingBox]:
        """Detect text block regions."""
        regions = []

        # Adaptive thresholding
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )

        # Dilate to connect text characters into blocks
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        dilated = cv2.dilate(binary, kernel, iterations=2)

        # Find contours
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        h_img, w_img = gray.shape
        min_area = (w_img * h_img) * 0.0001  # Minimum 0.01% of image

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h

            # Filter by size and aspect ratio
            if area > min_area and w > h * 0.3:  # Text is usually wider
                regions.append(BoundingBox(x, y, w, h, label="text"))

        return regions

    def _detect_lines(self, gray: np.ndarray) -> List[BoundingBox]:
        """Detect horizontal and vertical lines."""
        regions = []

        # Edge detection
        edges = cv2.Canny(gray, 50, 150)

        # Detect horizontal lines
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        h_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, h_kernel)

        # Detect vertical lines
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
        v_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, v_kernel)

        # Combine and find contours
        combined = cv2.bitwise_or(h_lines, v_lines)
        contours, _ = cv2.findContours(
            combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w > 20 or h > 20:  # Minimum line length
                regions.append(BoundingBox(x, y, w, h, label="line"))

        return regions

    def _detect_signatures(
        self, gray: np.ndarray, color: np.ndarray
    ) -> List[BoundingBox]:
        """
        Detect potential signature regions.

        Signatures typically have:
        - High curvature/waviness
        - Located in bottom portion of document
        - Often in blue/black ink
        """
        regions = []
        h, w = gray.shape

        # Focus on bottom half (common signature location)
        bottom_half = gray[h // 2:, :]

        # Edge detection with lower threshold for thin strokes
        edges = cv2.Canny(bottom_half, 30, 100)

        # Custom kernel for curved strokes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dilated = cv2.dilate(edges, kernel, iterations=2)

        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            area = bw * bh

            # Signature heuristics
            aspect_ratio = bw / (bh + 1e-6)
            is_signature_size = 1000 < area < (w * h * 0.1)
            is_signature_shape = 1.5 < aspect_ratio < 8

            if is_signature_size and is_signature_shape:
                # Adjust y coordinate for bottom half offset
                regions.append(BoundingBox(
                    x, y + h // 2, bw, bh,
                    label="signature",
                    confidence=0.7
                ))

        return regions

    def _detect_stamps(self, color: np.ndarray) -> List[BoundingBox]:
        """
        Detect stamp/seal regions.

        Stamps typically have:
        - Circular or oval shape
        - Often red or blue color
        - Regular/geometric patterns
        """
        regions = []
        h, w = color.shape[:2]

        # Convert to HSV for color detection
        hsv = cv2.cvtColor(color, cv2.COLOR_RGB2HSV)

        # Red color range (stamps are often red)
        lower_red1 = np.array([0, 50, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 50, 50])
        upper_red2 = np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = cv2.bitwise_or(mask1, mask2)

        # Blue color range
        lower_blue = np.array([100, 50, 50])
        upper_blue = np.array([130, 255, 255])
        blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)

        combined_mask = cv2.bitwise_or(red_mask, blue_mask)

        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(
            combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            area = bw * bh

            # Stamp heuristics
            min_stamp_area = (w * h) * 0.001
            max_stamp_area = (w * h) * 0.15
            aspect_ratio = bw / (bh + 1e-6)

            is_stamp_size = min_stamp_area < area < max_stamp_area
            is_stamp_shape = 0.5 < aspect_ratio < 2.0  # Roughly circular

            # Check circularity
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * cv2.contourArea(contour) / (perimeter ** 2 + 1e-6)

            if is_stamp_size and is_stamp_shape and circularity > 0.3:
                regions.append(BoundingBox(
                    x, y, bw, bh,
                    label="stamp",
                    confidence=circularity
                ))

        return regions

    def _detect_images(
        self, gray: np.ndarray, color: np.ndarray
    ) -> List[BoundingBox]:
        """Detect embedded images/photos in the document."""
        regions = []
        h, w = gray.shape

        # Compute local variance (images have different texture than text)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        variance = cv2.Laplacian(blur, cv2.CV_64F)
        variance = np.abs(variance)

        # Threshold for image regions (lower variance than text)
        _, binary = cv2.threshold(
            variance.astype(np.uint8), 10, 255, cv2.THRESH_BINARY
        )

        # Morphological closing to fill gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            area = bw * bh

            # Image heuristics
            min_area = (w * h) * 0.01  # At least 1% of page
            max_area = (w * h) * 0.5  # At most 50% of page

            if min_area < area < max_area:
                # Check if region has image-like properties
                region = color[y:y+bh, x:x+bw]
                if self._is_image_region(region):
                    regions.append(BoundingBox(
                        x, y, bw, bh, label="image"
                    ))

        return regions

    def _is_image_region(self, region: np.ndarray) -> bool:
        """Check if a region looks like an embedded image."""
        if region.size == 0:
            return False

        # Images typically have:
        # - More color variety
        # - Smoother gradients

        # Check color variety
        if len(region.shape) == 3:
            std_color = np.std(region, axis=(0, 1)).mean()
            if std_color > 30:  # Has color variation
                return True

        return False

    def _detect_tables(
        self, gray: np.ndarray, line_regions: List[BoundingBox]
    ) -> List[BoundingBox]:
        """Detect table regions based on line intersections."""
        regions = []

        if len(line_regions) < 4:
            return regions

        # Group nearby lines
        h, w = gray.shape

        # Create a mask of lines
        line_mask = np.zeros((h, w), dtype=np.uint8)
        for lr in line_regions:
            x, y, bw, bh = lr.coords
            line_mask[y:y+bh, x:x+bw] = 255

        # Dilate to connect nearby lines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))
        dilated = cv2.dilate(line_mask, kernel, iterations=2)

        # Find connected components
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            area = bw * bh

            # Table heuristics
            if area > (w * h) * 0.01:  # Reasonable size
                # Count lines within this region
                lines_in_region = sum(
                    1 for lr in line_regions
                    if x <= lr.x <= x + bw and y <= lr.y <= y + bh
                )

                if lines_in_region >= 4:  # At least 4 lines suggests table
                    regions.append(BoundingBox(
                        x, y, bw, bh, label="table"
                    ))

        return regions

    def extract_metadata(self, file_path: Union[str, Path]) -> DocumentMetadata:
        """
        Extract document metadata for forensic analysis.

        Args:
            file_path: Path to document file

        Returns:
            DocumentMetadata object
        """
        file_path = Path(file_path)
        stat = file_path.stat()
        ext = file_path.suffix.lower()

        metadata = DocumentMetadata(
            file_path=str(file_path),
            file_size=stat.st_size,
            file_type=ext,
        )

        if ext == '.pdf' and HAS_PYMUPDF:
            self._extract_pdf_metadata(file_path, metadata)
        elif ext in self.SUPPORTED_IMAGE_EXTENSIONS:
            self._extract_image_metadata(file_path, metadata)

        return metadata

    def _extract_pdf_metadata(
        self, file_path: Path, metadata: DocumentMetadata
    ):
        """Extract metadata from PDF."""
        doc = fitz.open(file_path)

        try:
            meta = doc.metadata
            metadata.num_pages = len(doc)
            metadata.title = meta.get('title')
            metadata.author = meta.get('author')
            metadata.creator = meta.get('creator')
            metadata.producer = meta.get('producer')
            metadata.creation_date = meta.get('creationDate')
            metadata.modification_date = meta.get('modDate')

            # Extract fonts
            fonts = set()
            for page_num in range(min(len(doc), 5)):  # Check first 5 pages
                page = doc.load_page(page_num)
                font_list = page.get_fonts()
                for font in font_list:
                    if font[3]:  # Font name
                        fonts.add(font[3])
            metadata.fonts = list(fonts)

            # Check for suspicious elements
            if doc.is_encrypted:
                metadata.has_encryption = True
                metadata.suspicious_flags.append("Document is encrypted")

            # Check for JavaScript
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                # Check annotations for JavaScript
                for annot in page.annots() or []:
                    if annot.info.get('javascript'):
                        metadata.has_javascript = True
                        metadata.suspicious_flags.append("Contains JavaScript")
                        break

            # Check for mismatched dates
            if metadata.creation_date and metadata.modification_date:
                if metadata.modification_date < metadata.creation_date:
                    metadata.suspicious_flags.append(
                        "Modification date before creation date"
                    )

        finally:
            doc.close()

    def _extract_image_metadata(
        self, file_path: Path, metadata: DocumentMetadata
    ):
        """Extract metadata from image file."""
        try:
            img = Image.open(file_path)
            exif = img._getexif() if hasattr(img, '_getexif') else None

            if exif:
                # Extract common EXIF tags
                from PIL.ExifTags import TAGS
                for tag_id, value in exif.items():
                    tag = TAGS.get(tag_id, tag_id)
                    if tag == 'DateTime':
                        metadata.creation_date = str(value)
                    elif tag == 'Software':
                        metadata.producer = str(value)

            # Check for editing software
            if metadata.producer:
                editing_software = ['photoshop', 'gimp', 'paint']
                if any(s in metadata.producer.lower() for s in editing_software):
                    metadata.suspicious_flags.append(
                        f"Edited with: {metadata.producer}"
                    )

        except Exception:
            pass  # EXIF extraction is optional
