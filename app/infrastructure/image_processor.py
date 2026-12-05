import numpy as np
from PIL import Image
import io


class ImageProcessor:
    """
    Converts a raw image (bytes) into a flat numpy array of 784 values
    scaled to 0.01–1.00, ready to feed directly into NeuralNet.query().

    Steps:
      1. Decode image bytes → PIL Image
      2. Convert to grayscale (L mode)
      3. Resize to 28×28
      4. Invert if background is light (MNIST expects white digit on black)
      5. Scale pixel values from 0–255 to 0.01–1.00
      6. Flatten to a 1D array of 784 values
    """

    TARGET_SIZE = (28, 28)

    def process(self, image_bytes: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(image_bytes)).convert("L")
        img = img.resize(self.TARGET_SIZE, Image.LANCZOS)
        pixels = np.array(img, dtype=np.float32)

        # MNIST uses white digit on black background.
        # Real-world photos typically have dark ink on light paper — invert those.
        if pixels.mean() > 127:
            pixels = 255.0 - pixels

        # Scale to 0.01–1.00 (avoids exact 0/1 which stall the sigmoid)
        inputs = (pixels.flatten() / 255.0 * 0.99) + 0.01
        return inputs
