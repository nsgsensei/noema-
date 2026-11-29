from noema.core.store import NeuronStore, SynapseStore
from noema.core.runtime import Runtime


def test_signal_travels_between_neurons():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1, bias=0.0, threshold=1.0)
    neurons.add(2, bias=0.0, threshold=1.0)

    synapses.add(source=1, target=2, weight=1.0)

    runtime = Runtime(neurons, synapses)
    runtime.stimulate(1, value=1.0)

    first = runtime.tick()
    assert first == [1]

    second = runtime.tick()
    assert second == [2]


def test_refractory_blocks_immediate_refire():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1, bias=2.0, threshold=1.0)

    runtime = Runtime(neurons, synapses)
    runtime.stimulate(1, value=1.0)

    assert runtime.tick() == [1]
    assert runtime.tick() == []
    assert runtime.tick() == []


if __name__ == "__main__":
    test_signal_travels_between_neurons()
    test_refractory_blocks_immediate_refire()
    print("Runtime tests passed")
