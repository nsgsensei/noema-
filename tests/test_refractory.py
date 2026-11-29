from noema.core.store import NeuronStore, SynapseStore
from noema.core.runtime import Runtime


def test_neuron_can_fire_again_after_idle_period():
    neurons = NeuronStore()
    synapses = SynapseStore()
    neurons.add(1, bias=0.0, threshold=1.0)

    runtime = Runtime(neurons, synapses)

    runtime.stimulate(1, value=2.0)
    assert runtime.tick() == [1]

    for _ in range(5):
        runtime.tick()

    runtime.stimulate(1, value=2.0)
    assert runtime.tick() == [1]


def test_input_during_refractory_is_dropped():
    neurons = NeuronStore()
    synapses = SynapseStore()
    neurons.add(1, bias=0.0, threshold=1.0)

    runtime = Runtime(neurons, synapses)

    runtime.stimulate(1, value=2.0)
    assert runtime.tick() == [1]

    runtime.stimulate(1, value=2.0)
    assert runtime.tick() == []


if __name__ == "__main__":
    test_neuron_can_fire_again_after_idle_period()
    test_input_during_refractory_is_dropped()
    print("Refractory tests passed")
