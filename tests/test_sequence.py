from noema.core.store import NeuronStore, SynapseStore
from noema.core.regions import RegionManager
from noema.core.runtime import Runtime
from noema.core.encoders import EncodedSignal
from noema.core.sensors import SensorMapper
from noema.core.wiring import Wiring
from noema.core.experience import Experience
from noema.core.sequence import SequenceLearner


def make_system():
    neurons = NeuronStore()
    synapses = SynapseStore()

    regions = RegionManager(neurons)
    sensory = regions.create_region("sensory", gate_threshold=0.5)

    runtime = Runtime(neurons, synapses, regions=regions)
    mapper = SensorMapper(runtime, regions, sensory, neurons_per_band=4)
    wiring = Wiring(neurons, synapses)
    learner = SequenceLearner(mapper, wiring)

    return neurons, synapses, mapper, learner


def test_sequence_learning_links_previous_to_current():
    neurons, synapses, mapper, learner = make_system()

    first = Experience(
        channels={
            "audio": EncodedSignal(bands={("audio", 0, 0): 1.0})
        }
    )
    second = Experience(
        channels={
            "image": EncodedSignal(bands={("lum", 0, 0): 1.0})
        }
    )

    assert learner.observe(first) == 0
    assert learner.observe(second) == 1

    assert synapses.size == 2

    directions = set(int(d) for d in synapses.direction[:synapses.size])
    assert directions == {0, 1}


def test_sequence_learning_does_not_duplicate_links():
    neurons, synapses, mapper, learner = make_system()

    first = Experience(
        channels={
            "audio": EncodedSignal(bands={("audio", 0, 0): 1.0})
        }
    )
    second = Experience(
        channels={
            "image": EncodedSignal(bands={("lum", 0, 0): 1.0})
        }
    )

    learner.observe(first)
    assert learner.observe(second) == 1
    assert learner.observe(second) == 0


if __name__ == "__main__":
    test_sequence_learning_links_previous_to_current()
    test_sequence_learning_does_not_duplicate_links()
    print("Sequence tests passed")
