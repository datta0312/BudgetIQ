"""Image processing and validation for BudgetIQ Vision.

Provides:
- Strict magic byte and MIME type validation
- Image decoding and dimension verification using Pillow
- High-efficiency base64 data URL generation
- SHA-256 content hashing for deduplication and cache key isolation
"""

import io
import base64
import hashlib
from typing import Tuple, Dict, Any, Optional
from pathlib import Path

from vision.config import VisionConfig

# Standard magic byte signatures
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"


def validate_image_bytes(
    file_bytes: bytes,
    filename: str,
    content_type: Optional[str] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Validate image bytes for file size, magic header, MIME type, and decodability.

    Returns:
        tuple of (is_valid: bool, error_message: str, metadata: dict)
    """
    if not file_bytes:
        return False, "Uploaded image file is empty (0 bytes).", {}

    # 1. Size check
    if len(file_bytes) > VisionConfig.MAX_IMAGE_SIZE_BYTES:
        max_mb = VisionConfig.MAX_IMAGE_SIZE_BYTES // (1024 * 1024)
        return False, f"Image file exceeds the maximum allowed size of {max_mb} MB.", {}

    # 2. Extension check
    suffix = Path(filename).suffix.lower()
    if suffix not in VisionConfig.ALLOWED_EXTENSIONS:
        return False, f"Invalid file extension '{suffix}'. Only PNG, JPG, and JPEG images are supported.", {}

    # 3. Magic byte signature check
    is_png = file_bytes.startswith(PNG_MAGIC)
    is_jpeg = file_bytes.startswith(JPEG_MAGIC)

    if not (is_png or is_jpeg):
        return False, "File content does not match genuine PNG or JPEG image signatures.", {}

    detected_mime = "image/png" if is_png else "image/jpeg"
    detected_format = "PNG" if is_png else "JPEG"

    # Optional check against provided content_type
    if content_type:
        clean_content_type = content_type.lower().split(";")[0].strip()
        if clean_content_type not in VisionConfig.ALLOWED_MIME_TYPES:
            return False, f"Unsupported MIME type '{clean_content_type}'. Expected image/png or image/jpeg.", {}

    # 4. Decodability and dimension check with Pillow
    from PIL import Image
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()  # Verifies integrity without decoding all pixels

        # Reopen to read dimensions safely
        with Image.open(io.BytesIO(file_bytes)) as img:
            width, height = img.size
            mode = img.mode

            if width > VisionConfig.MAX_DIMENSION_PIXELS or height > VisionConfig.MAX_DIMENSION_PIXELS:
                return False, f"Image dimensions exceed {VisionConfig.MAX_DIMENSION_PIXELS}px; resize before uploading.", {}

            if width < VisionConfig.MIN_DIMENSION_PIXELS or height < VisionConfig.MIN_DIMENSION_PIXELS:
                return (
                    False,
                    f"Image dimensions ({width}x{height}) are too small. Minimum required dimension is {VisionConfig.MIN_DIMENSION_PIXELS}x{VisionConfig.MIN_DIMENSION_PIXELS} pixels.",
                    {},
                )

    except Exception as e:
        return False, f"Image decoding failed or file is corrupted: {str(e)}", {}

    # 5. Compute SHA-256 digest
    sha256_hash = hashlib.sha256(file_bytes).hexdigest()

    metadata = {
        "filename": filename,
        "mime_type": detected_mime,
        "format": detected_format,
        "width": width,
        "height": height,
        "mode": mode,
        "size_bytes": len(file_bytes),
        "sha256": sha256_hash,
    }

    return True, "", metadata


def format_data_url(file_bytes: bytes, mime_type: str = "image/png") -> str:
    """Format raw image bytes into a base64 Data URL for Groq multimodal messages."""
    b64_encoded = base64.b64encode(file_bytes).decode("ascii")
    return f"data:{mime_type};base64,{b64_encoded}"


def save_image_to_disk(file_bytes: bytes, image_id: str, extension: str) -> Path:
    """Safely persist an image file to local storage."""
    upload_dir = VisionConfig.ensure_upload_dir()
    clean_ext = extension.lower() if extension.startswith(".") else f".{extension.lower()}"
    target_path = (upload_dir / f"{image_id}{clean_ext}").resolve()

    # Prevent path traversal
    if not str(target_path).startswith(str(upload_dir.resolve())):
        raise ValueError("Invalid image filename / path traversal detected.")

    target_path.write_bytes(file_bytes)
    return target_path
