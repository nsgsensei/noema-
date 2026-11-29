from noema.core.store import NeuronStore, SynapseStore
from noema.core.runtime import Runtime


def test_learning_strengthens_recent_synapse():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1, bias=0.0, threshold=1.0)
    neurons.add(2, bias=0.0, threshold=1.0)

    synapses.add(source=1, target=2, weight=1.0)

    runtime = Runtime(neurons, synapses)
    runtime.stimulate(1, value=1.0)

    assert runtime.tick() == [1]

    before = float(synapses.weight[0])

    assert runtime.tick() == [2]

    after = float(synapses.weight[0])
    assert after > before


def test_eligibility_decays():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1, bias=0.0, threshold=1.0)
    neurons.add(2, bias=0.0, threshold=1.0)

    synapses.add(source=1, target=2, weight=1.0)

    runtime = Runtime(neurons, synapses)
    runtime.stimulate(1, value=1.0)
    runtime.tick()

    runtime.settle()
    first = float(synapses.eligibility[0])

    runtime.tick()
    runtime.settle()
    second = float(synapses.eligibility[0])

    assert second < first


if __name__ == "__main__":
    test_learning_strengthens_recent_synapse()
    test_eligibility_decays()
    print("Learning tests passed")
