from noema.core.maintenance import Maintenance
from noema.core.regions import RegionManager
from noema.core.runtime import Runtime
from noema.core.store import NeuronStore, SynapseStore, FLAG_PROBATION
from noema.core.structure import StructuralPlasticity


def make_parent(max_probation=1000):
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1, bias=0.0, threshold=1.0)
    neurons.add(2, bias=0.0, threshold=1.0)
    synapses.add(source=1, target=2, weight=0.5)

    neurons.region[0] = 7
    neurons.surprise[0] = 1.0
    neurons.energy[0] = 10.0

    structure = StructuralPlasticity(
        neurons, synapses, max_probation=max_probation
    )
    return neurons, synapses, structure


def test_child_enters_probation_and_inherits_region():
    neurons, synapses, structure = make_parent()

    child = structure.maybe_reproduce(1, t=42)

    ci = neurons.index_of(child)

    assert child in neurons.probation
    assert 1 not in neurons.probation
    assert int(neurons.flags[ci]) & FLAG_PROBATION
    assert int(neurons.born[ci]) == 42
    assert int(neurons.region[ci]) == 7
    assert int(neurons.fires[ci]) == 0


def test_probation_cap_blocks_further_reproduction():
    neurons, synapses, structure = make_parent(max_probation=1)

    assert structure.maybe_reproduce(1, t=0) is not None

    neurons.surprise[0] = 1.0
    neurons.energy[0] = 10.0

    assert structure.maybe_reproduce(1, t=1) is None


def test_review_does_nothing_before_the_window_ends():
    neurons, synapses, structure = make_parent()
    runtime = Runtime(neurons, synapses, structure=structure)

    child = structure.maybe_reproduce(1, t=0)
    runtime.t = 9

    report = Maintenance(runtime, probation_ticks=10).review_probation()

    assert report == {"graduated": 0, "pruned": 0}
    assert child in neurons.probation


def test_active_child_graduates():
    neurons, synapses, structure = make_parent()
    runtime = Runtime(neurons, synapses, structure=structure)

    child = structure.maybe_reproduce(1, t=0)
    neurons.fires[neurons.index_of(child)] = 5
    runtime.t = 10

    report = Maintenance(
        runtime, probation_ticks=10, min_fires=3
    ).review_probation()

    ci = neurons.index_of(child)

    assert report == {"graduated": 1, "pruned": 0}
    assert child not in neurons.probation
    assert not (int(neurons.flags[ci]) & FLAG_PROBATION)
    assert neurons.contains(child)


def test_idle_child_is_pruned_with_its_synapses():
    neurons, synapses, structure = make_parent()
    runtime = Runtime(neurons, synapses, structure=structure)

    child = structure.maybe_reproduce(1, t=0)
    assert len(synapses.outgoing_for(child)) == 1
    assert len(synapses.incoming_for(2)) == 2

    runtime.t = 10

    report = Maintenance(
        runtime, probation_ticks=10, min_fires=3
    ).review_probation()

    assert report == {"graduated": 0, "pruned": 1}
    assert not neurons.contains(child)
    assert child not in neurons.probation
    assert synapses.outgoing_for(child) == []
    assert len(synapses.incoming_for(2)) == 1

    assert neurons.contains(1)
    assert len(synapses.outgoing_for(1)) == 1


def test_pruning_clears_region_and_runtime_references():
    neurons, synapses, structure = make_parent()
    regions = RegionManager(neurons)
    rid = regions.create_region("r")
    regions.assign(1, rid)

    runtime = Runtime(neurons, synapses, structure=structure, regions=regions)

    child = structure.maybe_reproduce(1, t=0)
    regions.assign(child, rid)
    regions.regions[rid].winners.add(child)
    runtime.input_buffer[child] = 1.0
    runtime.active.add(child)
    runtime.t = 10

    Maintenance(runtime, probation_ticks=10, min_fires=3).review_probation()

    assert child not in regions.regions[rid].neurons
    assert child not in regions.regions[rid].winners
    assert child not in runtime.input_buffer
    assert child not in runtime.active


def test_removed_ids_are_never_reused():
    neurons, synapses, structure = make_parent()
    runtime = Runtime(neurons, synapses, structure=structure)

    child = structure.maybe_reproduce(1, t=0)
    runtime.t = 10

    Maintenance(runtime, probation_ticks=10, min_fires=3).review_probation()

    assert neurons.new_id() > child


def test_runtime_counts_fires():
    neurons = NeuronStore()
    synapses = SynapseStore()
    neurons.add(1, bias=0.0, threshold=1.0)

    runtime = Runtime(neurons, synapses)

    for _ in range(3):
        runtime.stimulate(1, 5.0)
        assert runtime.tick() == [1]
        runtime.tick()
        runtime.tick()

    assert int(neurons.fires[0]) == 3


def test_runtime_reproduction_enters_probation_in_the_parents_region():
    neurons = NeuronStore()
    synapses = SynapseStore()
    neurons.add(1, bias=0.0, threshold=1.0)
    neurons.add(2, bias=0.0, threshold=1.0)
    synapses.add(source=1, target=2, weight=0.5)

    regions = RegionManager(neurons)
    rid = regions.create_region("r")
    regions.assign(1, rid)
    regions.wake(rid, 1.0)

    structure = StructuralPlasticity(
        neurons, synapses, surprise_threshold=0.0, energy_threshold=0.0
    )
    runtime = Runtime(neurons, synapses, structure=structure, regions=regions)

    runtime.stimulate(1, 2.0)
    runtime.tick()

    assert len(neurons.probation) == 1

    child = next(iter(neurons.probation))

    assert child in regions.regions[rid].neurons
    assert int(neurons.region[neurons.index_of(child)]) == rid


if __name__ == "__main__":
    test_child_enters_probation_and_inherits_region()
    test_probation_cap_blocks_further_reproduction()
    test_review_does_nothing_before_the_window_ends()
    test_active_child_graduates()
    test_idle_child_is_pruned_with_its_synapses()
    test_pruning_clears_region_and_runtime_references()
    test_removed_ids_are_never_reused()
    test_runtime_counts_fires()
    test_runtime_reproduction_enters_probation_in_the_parents_region()
    print("Probation tests passed")
