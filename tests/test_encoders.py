import numpy as np

from noema.core.encoders import AudioEncoder, ImageEncoder


def test_audio_encoder_finds_440_hz_band():
    sample_rate = 48000
    duration = 2048 / sample_rate
    t = np.linspace(0, duration, 2048, endpoint=False)
    signal = np.sin(2 * np.pi * 440.0 * t).astype(np.float32)

    encoder = AudioEncoder(sample_rate=sample_rate, frame_size=2048, bands=32)
    encoded = encoder.encode(signal)

    best_band = max(
        range(encoder.bands),
        key=lambda b: encoded.bands[("audio", b, 0)],
    )

    low = encoder.edges[best_band]
    high = encoder.edges[best_band + 1]

    assert low <= 440.0 < high


def test_image_encoder_separates_red_from_blue():
    image = np.zeros((64, 64, 3), dtype=np.float32)
    image[..., 0] = 1.0

    encoder = ImageEncoder(bands=8, orientations=8)
    encoded = encoder.encode(image)

    rg_energy = sum(
        value for key, value in encoded.bands.items()
        if key[0] == "rg"
    )
    by_energy = sum(
        value for key, value in encoded.bands.items()
        if key[0] == "by"
    )

    assert rg_energy > by_energy


def test_image_encoder_output_shape():
    image = np.random.rand(32, 32, 3).astype(np.float32)

    encoder = ImageEncoder(bands=4, orientations=4)
    encoded = encoder.encode(image)

    assert len(encoded.bands) == 3 * 4 * 4


if __name__ == "__main__":
    test_audio_encoder_finds_440_hz_band()
    test_image_encoder_separates_red_from_blue()
    test_image_encoder_output_shape()
    print("Encoder tests passed")
