from noema.core.store import NeuronStore, SynapseStore
from noema.core.regions import RegionManager
from noema.core.runtime import Runtime
from noema.core.encoders import EncodedSignal
from noema.core.sensors import SensorMapper
from noema.core.wiring import Wiring
from noema.core.experience import Experience, CrossModalBinder


def test_cross_modal_binding_creates_reciprocal_links():
    neurons = NeuronStore()
    synapses = SynapseStore()

    regions = RegionManager(neurons)
    sensory = regions.create_region("sensory", gate_threshold=0.5)

    runtime = Runtime(neurons, synapses, regions=regions)
    mapper = SensorMapper(
        runtime=runtime,
        regions=regions,
        region_id=sensory,
        neurons_per_band=4,
    )
    wiring = Wiring(neurons, synapses)
    binder = CrossModalBinder(mapper, wiring)

    audio = EncodedSignal(
        bands={
            ("audio", 0, 0): 1.0,
            ("audio", 1, 0): 0.2,
        }
    )
    image = EncodedSignal(
        bands={
            ("lum", 0, 0): 1.0,
            ("rg", 0, 0): 0.2,
        }
    )

    experience = Experience(
        channels={
            "audio": audio,
            "image": image,
        }
    )

    links = binder.bind(experience)

    assert links > 0
    assert synapses.size == links * 2

    directions = set(int(d) for d in synapses.direction[:synapses.size])
    assert directions == {0, 1}


def test_binding_is_not_duplicated():
    neurons = NeuronStore()
    synapses = SynapseStore()

    regions = RegionManager(neurons)
    sensory = regions.create_region("sensory", gate_threshold=0.5)

    runtime = Runtime(neurons, synapses, regions=regions)
    mapper = SensorMapper(runtime, regions, sensory, neurons_per_band=4)
    wiring = Wiring(neurons, synapses)
    binder = CrossModalBinder(mapper, wiring)

    audio = EncodedSignal(bands={("audio", 0, 0): 1.0})
    image = EncodedSignal(bands={("lum", 0, 0): 1.0})

    experience = Experience(channels={"audio": audio, "image": image})

    first = binder.bind(experience)
    second = binder.bind(experience)

    assert first > 0
    assert second == 0


if __name__ == "__main__":
    test_cross_modal_binding_creates_reciprocal_links()
    test_binding_is_not_duplicated()
    print("Experience tests passed")
