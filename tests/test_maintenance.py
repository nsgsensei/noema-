from demo_concepts import WORLD, run
from noema.core.maintenance import Maintenance
from noema.core.runtime import Runtime
from noema.core.store import NeuronStore, SynapseStore, SYN_DEAD
from noema.core.structure import StructuralPlasticity


def test_synapse_kill_unlinks_both_indexes():
    synapses = SynapseStore()
    a = synapses.add(1, 2, weight=0.5)
    b = synapses.add(1, 3, weight=0.5)

    synapses.kill(a)

    assert synapses.outgoing_for(1) == [b]
    assert synapses.incoming_for(2) == []
    assert int(synapses.flags[a]) & SYN_DEAD
    assert float(synapses.weight[a]) == 0.0
    assert synapses.dead_count() == 1


def test_synapse_retarget_and_resource_update_indexes():
    synapses = SynapseStore()
    si = synapses.add(1, 2, weight=0.5)

    synapses.retarget(si, 9)
    assert synapses.incoming_for(2) == []
    assert synapses.incoming_for(9) == [si]
    assert int(synapses.target[si]) == 9

    synapses.resource(si, 5)
    assert synapses.outgoing_for(1) == []
    assert synapses.outgoing_for(5) == [si]
    assert int(synapses.source[si]) == 5


def test_synapse_find_matches_target_and_direction():
    synapses = SynapseStore()
    forward = synapses.add(1, 2, direction=0)
    feedback = synapses.add(1, 2, direction=1)

    assert synapses.find(1, 2, 0) == forward
    assert synapses.find(1, 2, 1) == feedback
    assert synapses.find(1, 3, 0) is None


def test_synapse_compaction_keeps_live_links_working():
    synapses = SynapseStore()
    synapses.add(1, 2, weight=0.1)
    b = synapses.add(1, 3, weight=0.2)
    synapses.add(2, 3, weight=0.3)

    synapses.kill(b)

    assert synapses.compact() == 1
    assert synapses.size == 2
    assert synapses.dead_count() == 0

    targets = sorted(int(synapses.target[si]) for si in synapses.outgoing_for(1))
    assert targets == [2]

    si = synapses.outgoing_for(2)[0]
    assert abs(float(synapses.weight[si]) - 0.3) < 1e-6


def test_neuron_remove_and_compact_keep_lookups_correct():
    neurons = NeuronStore()
    for nid in (1, 2, 3, 4):
        neurons.add(nid, bias=float(nid) / 10.0)

    neurons.remove(2)

    assert not neurons.contains(2)
    assert neurons.dead_count() == 1

    assert neurons.compact() == 1
    assert neurons.size == 3
    assert neurons.dead_count() == 0

    for nid in (1, 3, 4):
        i = neurons.index_of(nid)
        assert int(neurons.ids[i]) == nid
        assert abs(float(neurons.bias[i]) - nid / 10.0) < 1e-6

    assert neurons.new_id() == 5


def test_compact_does_nothing_when_nothing_is_dead():
    neurons = NeuronStore()
    neurons.add(1)
    synapses = SynapseStore()
    synapses.add(1, 1)

    assert neurons.compact() == 0
    assert synapses.compact() == 0


def test_run_reports_every_phase():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1, bias=0.0, threshold=1.0)
    neurons.add(2, bias=0.0, threshold=1.0)
    synapses.add(source=1, target=2, weight=0.5)

    neurons.surprise[0] = 1.0
    neurons.energy[0] = 10.0

    structure = StructuralPlasticity(neurons, synapses)
    runtime = Runtime(neurons, synapses, structure=structure)

    structure.maybe_reproduce(1, t=0)
    runtime.t = 50

    report = Maintenance(runtime, probation_ticks=10, min_fires=3).run(
        compact_ratio=0.1
    )

    assert report["pruned"] == 1
    assert report["graduated"] == 0
    assert report["merged"] == 0
    assert report["neurons_removed"] == 1
    assert report["synapses_removed"] == 1
    assert neurons.size == 2
    assert synapses.size == 1


def test_run_skips_compaction_below_the_ratio():
    neurons = NeuronStore()
    synapses = SynapseStore()

    for nid in range(1, 11):
        neurons.add(nid)

    neurons.remove(1)

    report = Maintenance(Runtime(neurons, synapses)).run(compact_ratio=0.5)

    assert report["neurons_removed"] == 0
    assert neurons.size == 10


def clone_a_concept_then_maintain(report):
    def hook(runtime, mapper, binder):
        concept = binder.concepts[0]
        i = runtime.neurons.index_of(concept)
        runtime.neurons.surprise[i] = 1.0
        runtime.neurons.energy[i] = 10.0

        child = runtime.structure.maybe_reproduce(concept, runtime.t)
        report["child"] = child
        report["neurons_before"] = len(runtime.neurons.id_to_index)

        maintenance = Maintenance(runtime)
        report["merged"] = maintenance.merge_duplicates()
        report["neurons_after"] = len(runtime.neurons.id_to_index)
        report["child_alive"] = runtime.neurons.contains(child)

        report.update(maintenance.compact())

    return hook


def test_merging_a_cloned_concept_keeps_every_memory_recallable():
    report = {}

    results = run(competition=True, before_recall=clone_a_concept_then_maintain(report))

    assert report["child"] is not None
    assert report["merged"] == 1
    assert report["child_alive"] is False
    assert report["neurons_after"] == report["neurons_before"] - 1
    assert report["neurons_removed"] == 1

    assert len(results) == len(WORLD)
    assert all(correct for _, _, correct in results)


if __name__ == "__main__":
    test_synapse_kill_unlinks_both_indexes()
    test_synapse_retarget_and_resource_update_indexes()
    test_synapse_find_matches_target_and_direction()
    test_synapse_compaction_keeps_live_links_working()
    test_neuron_remove_and_compact_keep_lookups_correct()
    test_compact_does_nothing_when_nothing_is_dead()
    test_run_reports_every_phase()
    test_run_skips_compaction_below_the_ratio()
    test_merging_a_cloned_concept_keeps_every_memory_recallable()
    print("Maintenance tests passed")
