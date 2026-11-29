from noema.core.replay import ReplayBuffer, Consolidator, concept_patterns
from noema.core.runtime import Runtime
from noema.core.store import NeuronStore, SynapseStore, SYN_DEAD


def test_replay_buffer_stores_patterns():
    buffer = ReplayBuffer(capacity=2)

    buffer.store([1, 2])
    buffer.store([3, 4])
    buffer.store([5, 6])

    assert len(buffer) == 2
    assert buffer.patterns[0] == [3, 4]
    assert buffer.patterns[1] == [5, 6]


def test_replay_strengthens_active_link():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1, bias=0.0, threshold=1.0)
    neurons.add(2, bias=0.0, threshold=1.0)

    synapses.add(source=1, target=2, weight=0.5, direction=0)

    runtime = Runtime(neurons, synapses)
    buffer = ReplayBuffer()
    buffer.store([1, 2])

    consolidator = Consolidator(runtime, buffer, steps=2)

    before = float(synapses.weight[0])
    replayed = consolidator.replay()
    after = float(synapses.weight[0])

    assert replayed == 1
    assert after > before


def test_replay_is_homeostatically_neutral_by_default():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1, bias=0.0, threshold=1.0)
    neurons.add(2, bias=0.0, threshold=1.0)
    synapses.add(source=1, target=2, weight=0.5)

    runtime = Runtime(neurons, synapses)
    buffer = ReplayBuffer()
    buffer.store([1, 2])

    Consolidator(runtime, buffer, steps=2).replay(cycles=5)

    for i in range(neurons.size):
        assert abs(float(neurons.energy[i])) < 1e-6
        assert abs(float(neurons.threshold[i]) - 1.0) < 1e-6
        assert int(neurons.fires[i]) > 0


def test_replay_can_be_made_to_count_toward_homeostasis():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1, bias=0.0, threshold=1.0)
    runtime = Runtime(neurons, synapses)

    buffer = ReplayBuffer()
    buffer.store([1])

    Consolidator(runtime, buffer, steps=3).replay(cycles=3, neutral_homeostasis=False)

    assert float(neurons.energy[0]) > 0.5


def test_replay_skips_neurons_that_no_longer_exist():
    neurons = NeuronStore()
    synapses = SynapseStore()
    neurons.add(1, bias=0.0, threshold=1.0)

    runtime = Runtime(neurons, synapses)
    buffer = ReplayBuffer()
    buffer.store([1, 999])

    assert Consolidator(runtime, buffer).replay() == 1


def test_concept_patterns_hold_the_concept_and_its_targets():
    synapses = SynapseStore()
    synapses.add(source=10, target=1)
    synapses.add(source=10, target=2)
    synapses.add(source=11, target=3)

    patterns = concept_patterns(synapses, [10, 11])

    assert patterns == [[10, 1, 2], [11, 3]]


def test_prune_removes_weak_links_and_does_not_recount_them():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1)
    neurons.add(2)

    weak = synapses.add(source=1, target=2, weight=0.001, direction=0)

    runtime = Runtime(neurons, synapses)
    consolidator = Consolidator(runtime, ReplayBuffer())

    assert consolidator.prune(synapses, threshold=0.01) == 1
    assert float(synapses.weight[weak]) == 0.0
    assert int(synapses.flags[weak]) & SYN_DEAD
    assert synapses.outgoing_for(1) == []

    assert consolidator.prune(synapses, threshold=0.01) == 0


def test_prune_keeps_strong_links():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1)
    neurons.add(2)

    strong = synapses.add(source=1, target=2, weight=0.5)

    consolidator = Consolidator(Runtime(neurons, synapses), ReplayBuffer())

    assert consolidator.prune(synapses, threshold=0.01) == 0
    assert synapses.outgoing_for(1) == [strong]


if __name__ == "__main__":
    test_replay_buffer_stores_patterns()
    test_replay_strengthens_active_link()
    test_replay_is_homeostatically_neutral_by_default()
    test_replay_can_be_made_to_count_toward_homeostasis()
    test_replay_skips_neurons_that_no_longer_exist()
    test_concept_patterns_hold_the_concept_and_its_targets()
    test_prune_removes_weak_links_and_does_not_recount_them()
    test_prune_keeps_strong_links()
    print("Replay tests passed")
