from noema.core.store import NeuronStore, SynapseStore
from noema.core.prediction import Predictor


def test_predictor_ranks_strongest_targets():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1)
    neurons.add(2)
    neurons.add(3)

    synapses.add(source=1, target=2, weight=1.0, direction=0)
    synapses.add(source=1, target=3, weight=0.2, direction=0)

    predictor = Predictor(synapses, top_k=2)
    predicted = predictor.predict([1])

    assert predicted == [2, 3]


def test_surprise_is_zero_for_exact_match():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1)
    neurons.add(2)

    synapses.add(source=1, target=2, weight=1.0, direction=0)

    predictor = Predictor(synapses)
    value = predictor.surprise([1], [2])

    assert value == 0.0


def test_surprise_is_one_for_no_overlap():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1)
    neurons.add(2)
    neurons.add(3)

    synapses.add(source=1, target=2, weight=1.0, direction=0)

    predictor = Predictor(synapses)
    value = predictor.surprise([1], [3])

    assert value == 1.0


if __name__ == "__main__":
    test_predictor_ranks_strongest_targets()
    test_surprise_is_zero_for_exact_match()
    test_surprise_is_one_for_no_overlap()
    print("Prediction tests passed")
