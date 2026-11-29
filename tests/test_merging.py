from noema.core.encoders import EncodedSignal
from noema.core.maintenance import Maintenance
from noema.core.regions import RegionManager
from noema.core.runtime import Runtime
from noema.core.sensors import SensorMapper
from noema.core.store import NeuronStore, SynapseStore


def make_duplicates():
    neurons = NeuronStore()
    synapses = SynapseStore()

    for nid in (1, 2, 10, 11):
        neurons.add(nid, bias=0.0, threshold=1.0)

    neurons.bias[neurons.index_of(2)] = 0.04

    synapses.add(source=1, target=10, weight=0.6)
    synapses.add(source=1, target=11, weight=0.4)
    synapses.add(source=2, target=10, weight=0.62)
    synapses.add(source=2, target=11, weight=0.38)

    neurons.fires[neurons.index_of(1)] = 5
    neurons.fires[neurons.index_of(2)] = 1

    runtime = Runtime(neurons, synapses)
    return neurons, synapses, runtime, Maintenance(runtime)


def weight_between(synapses, source, target):
    si = synapses.find(source, target, 0)
    return None if si is None else float(synapses.weight[si])


def test_near_duplicates_are_merged():
    neurons, synapses, runtime, maintenance = make_duplicates()

    assert maintenance.merge_duplicates() == 1

    assert neurons.contains(1)
    assert not neurons.contains(2)
    assert synapses.outgoing_for(2) == []


def test_merge_averages_bias_weights_and_sums_fires():
    neurons, synapses, runtime, maintenance = make_duplicates()

    maintenance.merge_duplicates()

    i = neurons.index_of(1)

    assert abs(float(neurons.bias[i]) - 0.02) < 1e-6
    assert abs(weight_between(synapses, 1, 10) - 0.61) < 1e-5
    assert abs(weight_between(synapses, 1, 11) - 0.39) < 1e-5
    assert int(neurons.fires[i]) == 6
    assert len(synapses.outgoing_for(1)) == 2


def test_the_more_active_neuron_survives():
    neurons, synapses, runtime, maintenance = make_duplicates()

    neurons.fires[neurons.index_of(2)] = 9

    maintenance.merge_duplicates()

    assert neurons.contains(2)
    assert not neurons.contains(1)


def test_merge_is_idempotent():
    neurons, synapses, runtime, maintenance = make_duplicates()

    assert maintenance.merge_duplicates() == 1
    assert maintenance.merge_duplicates() == 0


def test_different_targets_are_not_merged():
    neurons, synapses, runtime, maintenance = make_duplicates()

    neurons.add(12, bias=0.0, threshold=1.0)
    synapses.add(source=2, target=12, weight=0.1)

    assert maintenance.merge_duplicates() == 0
    assert neurons.contains(2)


def test_weights_too_far_apart_are_not_merged():
    neurons, synapses, runtime, maintenance = make_duplicates()

    si = synapses.find(2, 10, 0)
    synapses.weight[si] = 0.9

    assert maintenance.merge_duplicates() == 0


def test_biases_too_far_apart_are_not_merged():
    neurons, synapses, runtime, maintenance = make_duplicates()

    neurons.bias[neurons.index_of(2)] = 0.5

    assert maintenance.merge_duplicates() == 0


def test_different_regions_are_not_merged():
    neurons, synapses, runtime, maintenance = make_duplicates()

    neurons.region[neurons.index_of(2)] = 3

    assert maintenance.merge_duplicates() == 0


def test_neurons_without_outgoing_links_are_never_merged():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1)
    neurons.add(2)

    maintenance = Maintenance(Runtime(neurons, synapses))

    assert maintenance.merge_duplicates() == 0


def test_incoming_links_are_redirected_to_the_survivor():
    neurons, synapses, runtime, maintenance = make_duplicates()

    neurons.add(20, bias=0.0, threshold=1.0)
    synapses.add(source=20, target=2, weight=0.5)

    maintenance.merge_duplicates()

    assert [int(synapses.target[si]) for si in synapses.outgoing_for(20)] == [1]
    assert abs(weight_between(synapses, 20, 1) - 0.5) < 1e-6
    assert synapses.incoming_for(2) == []


def test_shared_incoming_links_are_averaged_into_one():
    neurons, synapses, runtime, maintenance = make_duplicates()

    neurons.add(20, bias=0.0, threshold=1.0)
    synapses.add(source=20, target=1, weight=0.3)
    synapses.add(source=20, target=2, weight=0.5)

    maintenance.merge_duplicates()

    assert len(synapses.outgoing_for(20)) == 1
    assert abs(weight_between(synapses, 20, 1) - 0.4) < 1e-5


def test_links_between_the_pair_disappear():
    neurons, synapses, runtime, maintenance = make_duplicates()

    synapses.add(source=1, target=2, weight=0.2)
    synapses.add(source=2, target=1, weight=0.2)

    maintenance.merge_pair(1, 2)

    assert synapses.find(1, 2, 0) is None
    assert synapses.find(2, 1, 0) is None
    assert all(int(synapses.target[si]) != 1 for si in synapses.outgoing_for(1))
    assert all(int(synapses.source[si]) != 1 for si in synapses.incoming_for(1))


def test_pinned_neurons_are_never_merged():
    neurons, synapses, runtime, maintenance = make_duplicates()

    neurons.pin(1)

    assert maintenance.merge_duplicates() == 0
    assert neurons.contains(1)
    assert neurons.contains(2)


def test_sensor_neurons_are_pinned():
    neurons = NeuronStore()
    synapses = SynapseStore()
    regions = RegionManager(neurons)
    sensory = regions.create_region("sensory")

    runtime = Runtime(neurons, synapses, regions=regions)
    mapper = SensorMapper(runtime, regions, sensory, neurons_per_band=2)

    mapper.apply(EncodedSignal(bands={("audio", 0, 0): 1.0, ("audio", 1, 0): 0.5}))

    assert neurons.size == 4
    assert all(neurons.is_pinned(int(nid)) for nid in neurons.ids[:4])


def test_different_input_sources_block_a_merge():
    neurons, synapses, runtime, maintenance = make_duplicates()

    for nid in (20, 21):
        neurons.add(nid, bias=0.0, threshold=1.0)

    synapses.add(source=20, target=1, weight=0.5)
    synapses.add(source=21, target=2, weight=0.5)

    assert maintenance.merge_duplicates() == 0


def test_a_clone_with_no_inputs_still_merges_into_its_original():
    neurons, synapses, runtime, maintenance = make_duplicates()

    neurons.add(20, bias=0.0, threshold=1.0)
    synapses.add(source=20, target=1, weight=0.5)

    assert maintenance.merge_duplicates() == 1
    assert neurons.contains(1)
    assert not neurons.contains(2)


if __name__ == "__main__":
    test_near_duplicates_are_merged()
    test_merge_averages_bias_weights_and_sums_fires()
    test_the_more_active_neuron_survives()
    test_merge_is_idempotent()
    test_different_targets_are_not_merged()
    test_weights_too_far_apart_are_not_merged()
    test_biases_too_far_apart_are_not_merged()
    test_different_regions_are_not_merged()
    test_neurons_without_outgoing_links_are_never_merged()
    test_incoming_links_are_redirected_to_the_survivor()
    test_shared_incoming_links_are_averaged_into_one()
    test_links_between_the_pair_disappear()
    test_pinned_neurons_are_never_merged()
    test_sensor_neurons_are_pinned()
    test_different_input_sources_block_a_merge()
    test_a_clone_with_no_inputs_still_merges_into_its_original()
    print("Merging tests passed")
