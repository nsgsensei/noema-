from noema.core.store import NeuronStore, SynapseStore
from noema.core.homeostasis import Homeostasis
from noema.core.runtime import Runtime
from noema.core.structure import StructuralPlasticity


def eager_reference(threshold, base, energy, ticks,
                    strength=0.001, target=0.1, relax=0.97, decay=0.99):
    for _ in range(ticks):
        energy *= decay
        threshold = base + (threshold - base + strength * (energy - target)) * relax
        threshold = min(max(threshold, base), base * 2.0)
    return threshold, energy


def test_catch_up_matches_eager_ticks():
    neurons = NeuronStore()
    neurons.add(1, bias=0.0, threshold=1.0)

    neurons.threshold[0] = 1.6
    neurons.energy[0] = 3.0

    expected_threshold, expected_energy = eager_reference(1.6, 1.0, 3.0, 25)

    Homeostasis(neurons).catch_up(0, 25)

    assert abs(float(neurons.threshold[0]) - expected_threshold) < 1e-4
    assert abs(float(neurons.energy[0]) - expected_energy) < 1e-4
    assert int(neurons.settled[0]) == 25


def test_catch_up_is_a_no_op_when_no_time_passed():
    neurons = NeuronStore()
    neurons.add(1, bias=0.0, threshold=1.0)

    neurons.threshold[0] = 1.4
    neurons.energy[0] = 2.0

    Homeostasis(neurons).catch_up(0, 0)

    assert abs(float(neurons.threshold[0]) - 1.4) < 1e-6
    assert abs(float(neurons.energy[0]) - 2.0) < 1e-6


def test_catch_up_in_two_steps_equals_one_step():
    a = NeuronStore()
    b = NeuronStore()
    for store in (a, b):
        store.add(1, bias=0.0, threshold=1.0)
        store.threshold[0] = 1.7
        store.energy[0] = 4.0

    Homeostasis(a).catch_up(0, 30)

    homeo_b = Homeostasis(b)
    homeo_b.catch_up(0, 12)
    homeo_b.catch_up(0, 30)

    assert abs(float(a.threshold[0]) - float(b.threshold[0])) < 1e-4
    assert abs(float(a.energy[0]) - float(b.energy[0])) < 1e-4


def test_long_idle_neuron_returns_to_base():
    neurons = NeuronStore()
    neurons.add(1, bias=0.0, threshold=1.0)

    neurons.threshold[0] = 1.8
    neurons.energy[0] = 5.0

    Homeostasis(neurons).catch_up(0, 500)

    assert float(neurons.threshold[0]) < 1.01
    assert float(neurons.energy[0]) < 0.05


def test_settle_all_updates_every_neuron():
    neurons = NeuronStore()
    for nid in (1, 2, 3):
        neurons.add(nid, bias=0.0, threshold=1.0)
        neurons.threshold[neurons.index_of(nid)] = 1.5

    Homeostasis(neurons).settle_all(200)

    for nid in (1, 2, 3):
        i = neurons.index_of(nid)
        assert float(neurons.threshold[i]) < 1.05
        assert int(neurons.settled[i]) == 200


def test_thresholds_stay_within_bounds():
    neurons = NeuronStore()
    neurons.add(1, bias=0.0, threshold=1.0)

    neurons.energy[0] = 1000.0
    Homeostasis(neurons, strength=1.0).catch_up(0, 10)

    assert float(neurons.threshold[0]) <= 2.0 + 1e-6

    neurons.energy[0] = 0.0
    neurons.threshold[0] = 1.0
    neurons.settled[0] = 0
    Homeostasis(neurons, strength=1.0).catch_up(0, 10)

    assert float(neurons.threshold[0]) >= 1.0 - 1e-6


def test_empty_store_is_safe():
    neurons = NeuronStore()
    homeo = Homeostasis(neurons)
    homeo.settle_all(10)
    homeo.apply()


def test_invalid_parameters_are_rejected():
    neurons = NeuronStore()

    for kwargs in ({"relax": 1.0}, {"relax": 0.0}, {"relax": 0.99, "energy_decay": 0.99}):
        try:
            Homeostasis(neurons, **kwargs)
            assert False
        except ValueError:
            pass


def test_eager_apply_still_raises_threshold_when_too_active():
    neurons = NeuronStore()
    neurons.add(1, bias=0.0, threshold=1.0)
    neurons.energy[0] = 10.0

    homeo = Homeostasis(neurons, target_activity=0.1, strength=0.01)
    before = float(neurons.threshold[0])
    homeo.apply()

    assert float(neurons.threshold[0]) > before


def test_runtime_only_touches_active_neurons():
    neurons = NeuronStore()
    synapses = SynapseStore()
    for nid in (1, 2, 3):
        neurons.add(nid, bias=0.0, threshold=1.0)

    runtime = Runtime(neurons, synapses)

    for _ in range(5):
        runtime.tick()

    runtime.stimulate(1, 2.0)
    runtime.tick()

    assert int(neurons.settled[neurons.index_of(1)]) == 5
    assert int(neurons.settled[neurons.index_of(2)]) == 0
    assert int(neurons.settled[neurons.index_of(3)]) == 0


def test_runtime_settle_brings_everyone_up_to_date():
    neurons = NeuronStore()
    synapses = SynapseStore()
    for nid in (1, 2):
        neurons.add(nid, bias=0.0, threshold=1.0)

    runtime = Runtime(neurons, synapses)

    for _ in range(7):
        runtime.tick()

    runtime.settle()

    assert int(neurons.settled[0]) == 7
    assert int(neurons.settled[1]) == 7


def test_reproduction_requires_surprise_and_energy():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1, bias=0.0, threshold=1.0)
    neurons.add(2, bias=0.0, threshold=1.0)

    synapses.add(source=1, target=2, weight=0.5)

    structure = StructuralPlasticity(neurons, synapses)

    neurons.surprise[0] = 0.0
    neurons.energy[0] = 10.0
    assert structure.maybe_reproduce(1) is None

    neurons.surprise[0] = 1.0
    neurons.energy[0] = 10.0
    child = structure.maybe_reproduce(1)

    assert child is not None
    assert neurons.contains(child)
    assert len(synapses.outgoing_for(child)) == 1


if __name__ == "__main__":
    test_catch_up_matches_eager_ticks()
    test_catch_up_is_a_no_op_when_no_time_passed()
    test_catch_up_in_two_steps_equals_one_step()
    test_long_idle_neuron_returns_to_base()
    test_settle_all_updates_every_neuron()
    test_thresholds_stay_within_bounds()
    test_empty_store_is_safe()
    test_invalid_parameters_are_rejected()
    test_eager_apply_still_raises_threshold_when_too_active()
    test_runtime_only_touches_active_neurons()
    test_runtime_settle_brings_everyone_up_to_date()
    test_reproduction_requires_surprise_and_energy()
    print("Homeostasis tests passed")
