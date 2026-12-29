"""Optional noise filtering and contrast enhancement of the cropped image."""
import cv2
import numpy as np
from PIL import Image

DENOISERS = ('none', 'median', 'gaussian', 'bilateral')
ENHANCERS = ('none', 'clahe', 'equalize')


def _odd(size: int) -> int:
    size = max(3, int(size))
    return size if size % 2 == 1 else size + 1


def denoise(rgb: np.ndarray, method: str, size: int) -> np.ndarray:
    if method == 'median':
        return cv2.medianBlur(rgb, _odd(size))
    if method == 'gaussian':
        return cv2.GaussianBlur(rgb, (_odd(size), _odd(size)), 0)
    if method == 'bilateral':
        # edge-preserving smoothing
        return cv2.bilateralFilter(rgb, _odd(size), 50, 50)
    return rgb


def enhance(rgb: np.ndarray, method: str) -> np.ndarray:
    if method == 'none':
        return rgb
    # the contrast is changed on the lightness only, so that the colours are preserved
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    if method == 'clahe':
        lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    elif method == 'equalize':
        lab[..., 0] = cv2.equalizeHist(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def preprocess_image(image: Image.Image, configuration) -> Image.Image:
    """Applies the configured noise filter and enhancement to an RGBA image;
    the transparency (the area outside the region of interest) is left untouched."""
    denoise_method = configuration.get('denoise')
    enhance_method = configuration.get('enhance')
    if denoise_method == 'none' and enhance_method == 'none':
        return image
    pixels = np.array(image.convert('RGBA'))
    rgb = np.ascontiguousarray(pixels[..., :3])
    rgb = denoise(rgb, denoise_method, configuration.get('denoise_size'))
    rgb = enhance(rgb, enhance_method)
    pixels[..., :3] = rgb
    return Image.fromarray(pixels, 'RGBA')
