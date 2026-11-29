from noema.core.store import NeuronStore, SynapseStore
from noema.core.regions import RegionManager
from noema.core.runtime import Runtime
from noema.core.wiring import Wiring
from noema.core.imagination import Imagination


def test_imagination_recalls_sensory_neuron():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1, bias=0.0, threshold=1.0)
    neurons.add(2, bias=0.0, threshold=1.0)

    regions = RegionManager(neurons)
    association = regions.create_region("association", gate_threshold=0.5)
    regions.assign(1, association)
    regions.assign(2, association)
    regions.wake(association, 1.0)

    wiring = Wiring(neurons, synapses)
    wiring.connect_reciprocal(
        1,
        2,
        forward_weight=0.5,
        feedback_weight=1.0,
    )

    runtime = Runtime(neurons, synapses, regions=regions)
    imagination = Imagination(
        runtime=runtime,
        regions=regions,
        sensory_region_id=association,
        steps=5,
    )

    active = imagination.recall(2)

    assert 1 in active


if __name__ == "__main__":
    test_imagination_recalls_sensory_neuron()
    print("Imagination tests passed")
