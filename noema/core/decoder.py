from typing import List, Optional, Tuple

import numpy as np

from .sensors import SensorMapper
from .encoders import AudioEncoder, ImageEncoder


class SensoryDecoder:
    def __init__(
        self,
        mapper: SensorMapper,
        audio_encoder: Optional[AudioEncoder] = None,
        image_encoder: Optional[ImageEncoder] = None,
    ):
        self.mapper = mapper
        self.audio_encoder = audio_encoder
        self.image_encoder = image_encoder

    def _ratio(self, group: List[int], active: set) -> float:
        if not group:
            return 0.0
        return sum(1 for nid in group if nid in active) / len(group)

    def decode_audio(
        self,
        active_ids: List[int],
        duration: float = 0.1,
    ) -> np.ndarray:
        if self.audio_encoder is None:
            raise ValueError("audio_encoder is required for audio decoding")

        sample_rate = self.audio_encoder.sample_rate
        t = np.arange(int(sample_rate * duration)) / sample_rate
        signal = np.zeros_like(t)

        active = set(active_ids)

        for key, group in self.mapper.groups.items():
            if key[0] != "audio":
                continue

            band = key[1]
            ratio = self._ratio(group, active)
            if ratio <= 0.0:
                continue

            low = self.audio_encoder.edges[band]
            high = self.audio_encoder.edges[band + 1]
            frequency = float(np.sqrt(low * high))

            signal += ratio * np.sin(2.0 * np.pi * frequency * t)

        peak = float(np.max(np.abs(signal))) or 1.0
        return (signal / peak).astype(np.float32)

    def decode_image(
        self,
        active_ids: List[int],
        size: Tuple[int, int] = (64, 64),
    ) -> np.ndarray:
        if self.image_encoder is None:
            raise ValueError("image_encoder is required for image decoding")

        h, w = size
        channels = {
            "lum": np.zeros((h, w), dtype=np.complex64),
            "rg": np.zeros((h, w), dtype=np.complex64),
            "by": np.zeros((h, w), dtype=np.complex64),
        }

        active = set(active_ids)

        cy, cx = h // 2, w // 2
        y, x = np.indices((h, w))
        dy = y - cy
        dx = x - cx

        radius = np.sqrt(dx * dx + dy * dy)
        max_radius = float(radius.max()) or 1.0
        angle = (np.arctan2(dy, dx) + np.pi) / (2.0 * np.pi)

        for key, group in self.mapper.groups.items():
            name, band, orientation = key
            if name not in channels:
                continue

            ratio = self._ratio(group, active)
            if ratio <= 0.0:
                continue

            r0 = max_radius * band / self.image_encoder.bands
            r1 = max_radius * (band + 1) / self.image_encoder.bands
            radial_mask = (radius >= r0) & (radius < r1)

            a0 = orientation / self.image_encoder.orientations
            a1 = (orientation + 1) / self.image_encoder.orientations
            angular_mask = (angle >= a0) & (angle < a1)

            mask = radial_mask & angular_mask
            count = int(mask.sum())

            if count == 0:
                continue

            phase = np.exp(1j * np.random.uniform(0.0, 2.0 * np.pi, count))
            channels[name][mask] += ratio * phase

        spatial = {
            name: np.fft.ifft2(np.fft.ifftshift(spec)).real
            for name, spec in channels.items()
        }

        lum = spatial["lum"]
        rg = spatial["rg"]
        by = spatial["by"]

        r = lum + 0.5 * rg - 0.25 * by
        g = lum - 0.5 * rg - 0.25 * by
        b = lum + 0.5 * by

        image = np.stack([r, g, b], axis=-1)

        image -= image.min()
        peak = float(image.max()) or 1.0
        image /= peak

        return image.astype(np.float32)
