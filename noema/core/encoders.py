from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class EncodedSignal:
    bands: Dict[Tuple[str, int, int], float]
    sample_rate: int | None = None


class AudioEncoder:
    def __init__(
        self,
        sample_rate: int = 48000,
        frame_size: int = 2048,
        bands: int = 32,
        fmin: float = 20.0,
        fmax: float = 20000.0,
    ):
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.bands = bands
        self.edges = np.geomspace(fmin, fmax, bands + 1)

    def encode(self, samples: np.ndarray) -> EncodedSignal:
        samples = np.asarray(samples, dtype=np.float32)

        if samples.ndim > 1:
            samples = samples.mean(axis=1)

        if len(samples) < self.frame_size:
            pad = self.frame_size - len(samples)
            samples = np.pad(samples, (0, pad))
        else:
            samples = samples[-self.frame_size:]

        window = np.hanning(len(samples))
        spectrum = np.abs(np.fft.rfft(samples * window))
        freqs = np.fft.rfftfreq(len(samples), 1.0 / self.sample_rate)

        out: Dict[Tuple[str, int, int], float] = {}

        for b in range(self.bands):
            mask = (freqs >= self.edges[b]) & (freqs < self.edges[b + 1])
            energy = float(np.sum(spectrum[mask] ** 2))
            out[("audio", b, 0)] = energy

        total = sum(out.values()) or 1.0
        return EncodedSignal(
            bands={k: v / total for k, v in out.items()},
            sample_rate=self.sample_rate,
        )


class ImageEncoder:
    def __init__(self, bands: int = 8, orientations: int = 8):
        self.bands = bands
        self.orientations = orientations

    def encode(self, image: np.ndarray) -> EncodedSignal:
        image = np.asarray(image, dtype=np.float32)

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must have shape (H, W, 3)")

        r = image[..., 0]
        g = image[..., 1]
        b = image[..., 2]

        channels = {
            "lum": 0.299 * r + 0.587 * g + 0.114 * b,
            "rg": r - g,
            "by": b - (r + g) / 2.0,
        }

        out: Dict[Tuple[str, int, int], float] = {}

        for name, channel in channels.items():
            spectrum = np.fft.fftshift(np.fft.fft2(channel))
            magnitude = np.abs(spectrum)

            h, w = channel.shape
            cy, cx = h // 2, w // 2

            y, x = np.indices((h, w))
            dy = y - cy
            dx = x - cx

            radius = np.sqrt(dx * dx + dy * dy)
            max_radius = float(radius.max()) or 1.0

            angle = (np.arctan2(dy, dx) + np.pi) / (2.0 * np.pi)

            for band in range(self.bands):
                r0 = max_radius * band / self.bands
                r1 = max_radius * (band + 1) / self.bands
                radial_mask = (radius >= r0) & (radius < r1)

                for orientation in range(self.orientations):
                    a0 = orientation / self.orientations
                    a1 = (orientation + 1) / self.orientations
                    angular_mask = (angle >= a0) & (angle < a1)

                    energy = float(np.sum(magnitude[radial_mask & angular_mask] ** 2))
                    out[(name, band, orientation)] = energy

        total = sum(out.values()) or 1.0
        return EncodedSignal(bands={k: v / total for k, v in out.items()})
