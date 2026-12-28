"""PSNR and SSIM as the CUDA version reports them, in numpy."""
import numpy as np


def psnr(image, target):
    return float(20 * np.log10(1 / np.sqrt(np.mean((image - target) ** 2))))


def local_mean(image, taps):
    """A Gaussian blur of an H x W x C image with zeros around it."""
    radius = len(taps) // 2
    for axis in (0, 1):
        padding = [(0, 0)] * 3
        padding[axis] = (radius, radius)
        padded = np.pad(image, padding)
        length = image.shape[axis]
        image = sum(tap * padded.take(range(k, k + length), axis=axis) for k, tap in enumerate(taps))
    return image


def ssim(image, target):
    size, sigma = 11, 1.5
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    taps = np.exp(-(np.arange(size) - size // 2) ** 2 / (2 * sigma ** 2))
    taps /= taps.sum()
    image, target = image.astype(np.float64), target.astype(np.float64)
    mean_a, mean_b = local_mean(image, taps), local_mean(target, taps)
    variance_a = local_mean(image * image, taps) - mean_a ** 2
    variance_b = local_mean(target * target, taps) - mean_b ** 2
    covariance = local_mean(image * target, taps) - mean_a * mean_b
    scores = ((2 * mean_a * mean_b + c1) * (2 * covariance + c2)
              / ((mean_a ** 2 + mean_b ** 2 + c1) * (variance_a + variance_b + c2)))
    return float(scores.mean())
