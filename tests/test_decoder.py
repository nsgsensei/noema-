import numpy as np

from noema.core.store import NeuronStore, SynapseStore
from noema.core.regions import RegionManager
from noema.core.runtime import Runtime
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.sensors import SensorMapper
from noema.core.decoder import SensoryDecoder


def test_audio_decoder_returns_waveform():
    neurons = NeuronStore()
    synapses = SynapseStore()

    regions = RegionManager(neurons)
    sensory = regions.create_region("sensory", gate_threshold=0.5)

    runtime = Runtime(neurons, synapses, regions=regions)
    audio_encoder = AudioEncoder(sample_rate=48000, frame_size=2048, bands=32)
    mapper = SensorMapper(runtime, regions, sensory, neurons_per_band=4)

    t = np.arange(2048) / 48000
    signal = np.sin(2 * np.pi * 440.0 * t).astype(np.float32)

    encoded = audio_encoder.encode(signal)
    mapper.apply(encoded)
    active = runtime.tick()

    decoder = SensoryDecoder(mapper, audio_encoder=audio_encoder)
    waveform = decoder.decode_audio(active, duration=0.05)

    assert waveform.ndim == 1
    assert len(waveform) > 0
    assert np.isfinite(waveform).all()
    assert np.max(np.abs(waveform)) > 0.0


def test_image_decoder_returns_rgb_image():
    neurons = NeuronStore()
    synapses = SynapseStore()

    regions = RegionManager(neurons)
    sensory = regions.create_region("sensory", gate_threshold=0.5)

    runtime = Runtime(neurons, synapses, regions=regions)
    image_encoder = ImageEncoder(bands=8, orientations=8)
    mapper = SensorMapper(runtime, regions, sensory, neurons_per_band=4)

    image = np.zeros((32, 32, 3), dtype=np.float32)
    image[..., 0] = 1.0

    encoded = image_encoder.encode(image)
    mapper.apply(encoded)
    active = runtime.tick()

    decoder = SensoryDecoder(mapper, image_encoder=image_encoder)
    reconstructed = decoder.decode_image(active, size=(32, 32))

    assert reconstructed.shape == (32, 32, 3)
    assert np.isfinite(reconstructed).all()
    assert reconstructed.min() >= 0.0
    assert reconstructed.max() <= 1.0


if __name__ == "__main__":
    test_audio_decoder_returns_waveform()
    test_image_decoder_returns_rgb_image()
    print("Decoder tests passed")
