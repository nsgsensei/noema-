from noema.core.store import NeuronStore, SynapseStore
from noema.core.plasticity import Plasticity
from noema.core.runtime import Runtime


def make_pair():
    synapses = SynapseStore()
    synapses.add(source=1, target=2, weight=1.0)
    return synapses, Plasticity(synapses, rate=0.01, eligibility_decay=0.95)


def test_effective_eligibility_matches_eager_decay():
    synapses, plasticity = make_pair()

    plasticity.on_source_spike(1, t=0)

    eager = 1.0
    for _ in range(10):
        eager *= 0.95

    assert abs(plasticity.effective_eligibility(0, 10) - eager) < 1e-6


def test_same_tick_eligibility_is_undecayed():
    synapses, plasticity = make_pair()

    plasticity.on_source_spike(1, t=4)

    assert abs(plasticity.effective_eligibility(0, 4) - 1.0) < 1e-6


def test_settle_all_writes_decayed_values():
    synapses, plasticity = make_pair()

    plasticity.on_source_spike(1, t=0)
    plasticity.settle_all(20)

    assert abs(float(synapses.eligibility[0]) - 0.95 ** 20) < 1e-5
    assert int(synapses.settled[0]) == 20


def test_target_spike_uses_decayed_eligibility():
    synapses, plasticity = make_pair()

    plasticity.on_source_spike(1, t=0)
    plasticity.on_target_spike(2, gate=1.0, t=3)

    expected = 1.0 + 0.01 * 1.0 * (0.95 ** 3)

    assert abs(float(synapses.weight[0]) - expected) < 1e-5


def test_stale_eligibility_is_ignored():
    synapses, plasticity = make_pair()

    plasticity.on_source_spike(1, t=0)
    plasticity.on_target_spike(2, gate=1.0, t=1000)

    assert abs(float(synapses.weight[0]) - 1.0) < 1e-9
    assert int(synapses.usage[0]) == 0


def test_consolidated_synapse_learns_ten_times_slower():
    synapses, plasticity = make_pair()
    synapses.flags[0] = 1

    plasticity.on_source_spike(1, t=0)
    plasticity.on_target_spike(2, gate=1.0, t=0)

    assert abs(float(synapses.weight[0]) - 1.001) < 1e-5


def test_repeated_source_spikes_cap_eligibility_at_one():
    synapses, plasticity = make_pair()

    for t in range(5):
        plasticity.on_source_spike(1, t=t)

    assert float(synapses.eligibility[0]) <= 1.0 + 1e-9


def test_invalid_decay_is_rejected():
    synapses = SynapseStore()

    for bad in (0.0, 1.0, 1.5):
        try:
            Plasticity(synapses, eligibility_decay=bad)
            assert False
        except ValueError:
            pass


def test_runtime_only_touches_synapses_of_spiking_neurons():
    neurons = NeuronStore()
    synapses = SynapseStore()

    for nid in (1, 2, 3, 4):
        neurons.add(nid, bias=0.0, threshold=1.0)

    synapses.add(source=1, target=2, weight=1.0)
    synapses.add(source=3, target=4, weight=1.0)

    runtime = Runtime(neurons, synapses)

    for _ in range(6):
        runtime.tick()

    runtime.stimulate(1, 1.0)
    runtime.tick()

    assert int(synapses.settled[0]) == 6
    assert int(synapses.settled[1]) == 0


def test_runtime_settle_updates_every_synapse():
    neurons = NeuronStore()
    synapses = SynapseStore()

    for nid in (1, 2, 3):
        neurons.add(nid, bias=0.0, threshold=1.0)

    synapses.add(source=1, target=2, weight=1.0)
    synapses.add(source=2, target=3, weight=1.0)

    runtime = Runtime(neurons, synapses)

    for _ in range(9):
        runtime.tick()

    runtime.settle()

    assert int(synapses.settled[0]) == 9
    assert int(synapses.settled[1]) == 9


if __name__ == "__main__":
    test_effective_eligibility_matches_eager_decay()
    test_same_tick_eligibility_is_undecayed()
    test_settle_all_writes_decayed_values()
    test_target_spike_uses_decayed_eligibility()
    test_stale_eligibility_is_ignored()
    test_consolidated_synapse_learns_ten_times_slower()
    test_repeated_source_spikes_cap_eligibility_at_one()
    test_invalid_decay_is_rejected()
    test_runtime_only_touches_synapses_of_spiking_neurons()
    test_runtime_settle_updates_every_synapse()
    print("Plasticity tests passed")
