"""Configuration for BudgetIQ Multimodal Vision and Image Understanding.

Configures:
- Vision-Language Model ID (defaults to 'qwen/qwen3.8-27b' on Groq)
- Upload limits (PNG, JPG, JPEG up to 10MB)
- Session TTL and storage paths
- Isolated session storage parameters
"""

import os
from pathlib import Path
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BACKEND_DIR / ".env"

if ENV_FILE.exists():
    load_dotenv(dotenv_path=ENV_FILE, override=False)
else:
    load_dotenv(override=False)


class VisionConfig:
    """Central configuration for image understanding and multi-turn sessions."""

    # Dedicated Vision-Language Model identifier on Groq (kept separate from GROQ_MODEL)
    GROQ_VISION_MODEL: str = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b").strip() or "qwen/qwen3.8-27b"

    # Max upload file size in bytes (default: 10 MB)
    MAX_IMAGE_SIZE_BYTES: int = int(os.getenv("MAX_IMAGE_SIZE_MB", "10")) * 1024 * 1024

    # Permitted MIME types
    ALLOWED_MIME_TYPES: set = {
        "image/png",
        "image/jpeg",
        "image/jpg",
    }

    # Permitted file extensions
    ALLOWED_EXTENSIONS: set = {
        ".png",
        ".jpg",
        ".jpeg",
    }

    # Minimum pixel dimensions required by vision models (e.g., qwen/qwen3.8-27b requires >= 32px)
    MIN_DIMENSION_PIXELS: int = 32

    # Maximum image dimension (images larger than this will be smoothly resized to preserve aspect ratio)
    MAX_DIMENSION_PIXELS: int = 2048

    # Local disk directory for persistent image uploads
    UPLOAD_DIR: Path = BACKEND_DIR / "data" / "image_uploads"

    # Session expiration time-to-live in seconds (default: 86400 = 24 hours)
    SESSION_TTL_SECONDS: int = int(os.getenv("IMAGE_SESSION_TTL_SECONDS", "86400"))

    # Session storage namespace in Redis
    SESSION_NAMESPACE: str = os.getenv("IMAGE_SESSION_NAMESPACE", "budgetiq:imagesession:").strip()

    @classmethod
    def ensure_upload_dir(cls) -> Path:
        """Ensure the upload directory exists and return its path."""
        cls.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        return cls.UPLOAD_DIR
