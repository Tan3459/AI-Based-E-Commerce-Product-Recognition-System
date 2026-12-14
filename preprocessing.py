import io
import numpy as np
from PIL import Image, UnidentifiedImageError
import tensorflow as tf

IMG_SIZE = (224, 224)
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB


def preprocess_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Validate raw bytes, convert to RGB 224x224, and normalize for MobileNetV2."""
    if not image_bytes:
        raise ValueError("Empty file provided.")

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Corrupted or unreadable image file.") from exc

    image = image.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)  # Shape: (1, 224, 224, 3)
    return tf.keras.applications.mobilenet_v2.preprocess_input(arr)