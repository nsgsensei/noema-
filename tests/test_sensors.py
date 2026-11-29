from noema.core.store import NeuronStore, SynapseStore
from noema.core.regions import RegionManager
from noema.core.runtime import Runtime
from noema.core.encoders import EncodedSignal
from noema.core.sensors import SensorMapper


def test_sensor_mapper_creates_population():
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

    encoded = EncodedSignal(
        bands={
            ("audio", 0, 0): 1.0,
            ("audio", 1, 0): 0.5,
        }
    )

    mapper.apply(encoded)

    assert len(mapper.groups) == 2
    assert len(mapper.groups[("audio", 0, 0)]) == 4
    assert len(mapper.groups[("audio", 1, 0)]) == 4
    assert runtime.neurons.size == 8


def test_sensor_mapper_drives_spikes():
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

    encoded = EncodedSignal(
        bands={
            ("audio", 0, 0): 1.0,
            ("audio", 1, 0): 0.5,
        }
    )

    mapper.apply(encoded)
    spikes = runtime.tick()

    assert len(spikes) > 0


if __name__ == "__main__":
    test_sensor_mapper_creates_population()
    test_sensor_mapper_drives_spikes()
    print("Sensor tests passed")
