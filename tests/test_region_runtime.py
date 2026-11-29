from noema.core.store import NeuronStore, SynapseStore
from noema.core.regions import RegionManager
from noema.core.runtime import Runtime


def test_sleeping_region_does_not_process():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1, bias=2.0, threshold=1.0)

    regions = RegionManager(neurons)
    vision = regions.create_region("vision", gate_threshold=0.5)
    regions.assign(1, vision)

    runtime = Runtime(neurons, synapses, regions=regions)
    runtime.stimulate(1, value=1.0)

    assert runtime.tick() == []

    regions.wake(vision, 1.0)
    assert runtime.tick() == [1]


def test_cross_region_signal_wakes_target_region():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1, bias=0.0, threshold=1.0)
    neurons.add(2, bias=0.0, threshold=1.0)

    regions = RegionManager(neurons)
    region_a = regions.create_region("a", gate_threshold=0.5)
    region_b = regions.create_region("b", gate_threshold=0.5)

    regions.assign(1, region_a)
    regions.assign(2, region_b)

    regions.wake(region_a, 1.0)

    synapses.add(source=1, target=2, weight=1.0)

    runtime = Runtime(neurons, synapses, regions=regions)
    runtime.stimulate(1, value=1.0)

    assert runtime.tick() == [1]
    assert regions.regions[region_b].active is True

    assert runtime.tick() == [2]


if __name__ == "__main__":
    test_sleeping_region_does_not_process()
    test_cross_region_signal_wakes_target_region()
    print("Region runtime tests passed")
