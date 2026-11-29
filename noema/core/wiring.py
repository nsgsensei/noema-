from .store import NeuronStore, SynapseStore


class Wiring:
    def __init__(self, neurons: NeuronStore, synapses: SynapseStore):
        self.neurons = neurons
        self.synapses = synapses

    def connect_reciprocal(
        self,
        a: int,
        b: int,
        forward_weight: float = 0.5,
        feedback_weight: float = 0.5,
    ) -> tuple[int, int]:
        if not self.neurons.contains(a):
            raise KeyError(f"unknown neuron: {a}")
        if not self.neurons.contains(b):
            raise KeyError(f"unknown neuron: {b}")

        forward = self.synapses.add(
            source=a,
            target=b,
            weight=forward_weight,
            direction=0,
        )

        feedback = self.synapses.add(
            source=b,
            target=a,
            weight=feedback_weight,
            direction=1,
        )

        return forward, feedback
