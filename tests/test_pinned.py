from noema.core.store import NeuronStore, SynapseStore
from noema.core.structure import StructuralPlasticity


def make(pin):
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1, bias=0.0, threshold=1.0)
    neurons.add(2, bias=0.0, threshold=1.0)
    synapses.add(source=1, target=2, weight=0.5)

    neurons.surprise[0] = 1.0
    neurons.energy[0] = 10.0

    if pin:
        neurons.pin(1)

    return neurons, StructuralPlasticity(neurons, synapses)


def test_pinned_neurons_do_not_reproduce():
    neurons, structure = make(pin=True)

    assert structure.maybe_reproduce(1) is None
    assert neurons.size == 2


def test_unpinned_neurons_still_reproduce():
    neurons, structure = make(pin=False)

    assert structure.maybe_reproduce(1) is not None
    assert neurons.size == 3
