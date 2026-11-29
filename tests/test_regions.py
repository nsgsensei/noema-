from noema.core.store import NeuronStore, SynapseStore
from noema.core.regions import RegionManager
from noema.core.wiring import Wiring


def test_region_assignment():
    neurons = NeuronStore()
    neurons.add(1)
    neurons.add(2)

    regions = RegionManager(neurons)
    vision = regions.create_region("vision", gate_threshold=0.5)

    regions.assign(1, vision)
    regions.assign(2, vision)

    assert int(neurons.region[0]) == vision
    assert int(neurons.region[1]) == vision
    assert regions.neurons_in(vision) == {1, 2}


def test_region_gate_wakes_only_with_enough_signal():
    neurons = NeuronStore()
    neurons.add(1)

    regions = RegionManager(neurons)
    vision = regions.create_region("vision", gate_threshold=0.5)

    assert regions.wake(vision, 0.2) is False
    assert regions.active_regions() == []

    assert regions.wake(vision, 0.8) is True
    assert regions.active_regions() == [vision]


def test_reciprocal_links_are_stored_in_both_directions():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1)
    neurons.add(2)

    wiring = Wiring(neurons, synapses)
    forward, feedback = wiring.connect_reciprocal(
        1, 2,
        forward_weight=0.7,
        feedback_weight=0.3,
    )

    assert forward == 0
    assert feedback == 1

    assert int(synapses.source[0]) == 1
    assert int(synapses.target[0]) == 2
    assert int(synapses.direction[0]) == 0
    assert abs(float(synapses.weight[0]) - 0.7) < 1e-6

    assert int(synapses.source[1]) == 2
    assert int(synapses.target[1]) == 1
    assert int(synapses.direction[1]) == 1
    assert abs(float(synapses.weight[1]) - 0.3) < 1e-6


if __name__ == "__main__":
    test_region_assignment()
    test_region_gate_wakes_only_with_enough_signal()
    test_reciprocal_links_are_stored_in_both_directions()
    print("Region and wiring tests passed")
