import numpy as np
from PIL import Image, ImageFilter, ImageOps
import io


class ImageProcessor:
    """
    Converts a raw image (bytes) into a flat numpy array of 784 values
    scaled to 0.01–1.00, ready to feed directly into NeuralNet.query().

    Steps:
      1. Decode image bytes → PIL Image
      2. Convert to grayscale (L mode)
      3. Invert if background is light (MNIST expects white digit on black)
      4. Sharpen contrast — push pixels toward pure black or white
      5. Crop tightly to the bounding box of the digit
      6. Pad with a small border so the digit doesn't touch the edges (MNIST style)
      7. Resize to 28×28
      8. Scale pixel values from 0–255 to 0.01–1.00
      9. Flatten to a 1D array of 784 values
    """

    TARGET_SIZE = (28, 28)
    PADDING = 4       # pixels of black border around the cropped digit
    THRESHOLD = 100   # pixels darker than this (after inversion) are kept as ink

    def process(self, image_bytes: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(image_bytes)).convert("L")

        # Invert if background is light (dark ink on white paper)
        if np.array(img, dtype=np.float32).mean() > 127:
            img = ImageOps.invert(img)

        # Sharpen contrast: pixels below threshold → 0 (background),
        # pixels above → 255 (ink). Removes noise and grey gradients.
        img = img.point(lambda p: 255 if p > self.THRESHOLD else 0)

        # Crop tightly to the bounding box of the digit
        bbox = img.getbbox()
        if bbox:
            img = img.crop(bbox)

        # Add padding so the digit doesn't fill right to the edge (matches MNIST style)
        img = ImageOps.expand(img, border=self.PADDING, fill=0)

        # Resize to 28×28
        img = img.resize(self.TARGET_SIZE, Image.LANCZOS)
        pixels = np.array(img, dtype=np.float32)

        # Scale to 0.01–1.00 (avoids exact 0/1 which stall the sigmoid)
        inputs = (pixels.flatten() / 255.0 * 0.99) + 0.01
        return inputs
