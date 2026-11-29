from noema.core.store import NeuronStore, SynapseStore
from noema.core.regions import RegionManager
from noema.core.runtime import Runtime
from noema.core.sensors import SensorMapper
from noema.core.text import TextEncoder, TextDecoder


def test_text_round_trip():
    neurons = NeuronStore()
    synapses = SynapseStore()

    regions = RegionManager(neurons)
    sensory = regions.create_region("sensory", gate_threshold=0.5)

    runtime = Runtime(neurons, synapses, regions=regions)
    mapper = SensorMapper(runtime, regions, sensory, neurons_per_band=4)

    encoder = TextEncoder()
    decoder = TextDecoder(mapper)

    text = "Hi"
    encoded = encoder.encode(text)

    mapper.apply(encoded)
    active = runtime.tick()

    decoded = decoder.decode(active, byte_length=len(text.encode("utf-8")))

    assert decoded == text


def test_byte_pattern_round_trip():
    neurons = NeuronStore()
    synapses = SynapseStore()

    regions = RegionManager(neurons)
    sensory = regions.create_region("sensory", gate_threshold=0.5)

    runtime = Runtime(neurons, synapses, regions=regions)
    mapper = SensorMapper(runtime, regions, sensory, neurons_per_band=4)

    from noema.core.text import ByteEncoder, ByteDecoder

    encoder = ByteEncoder()
    decoder = ByteDecoder(mapper)

    data = b"\x01\x02"
    encoded = encoder.encode(data)

    mapper.apply(encoded)
    active = runtime.tick()

    decoded = decoder.decode(active, byte_length=len(data))

    assert decoded == data


if __name__ == "__main__":
    test_text_round_trip()
    test_byte_pattern_round_trip()
    print("Text and pattern tests passed")
