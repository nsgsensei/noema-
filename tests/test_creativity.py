from noema.core.store import NeuronStore, SynapseStore
from noema.core.regions import RegionManager
from noema.core.runtime import Runtime
from noema.core.wiring import Wiring
from noema.core.creativity import CreativityEngine


def make_system():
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
    engine = CreativityEngine(runtime, noise=0.1)

    return engine


def test_blend_recalls_sensory_pattern():
    engine = make_system()

    active = engine.blend([2], steps=5, noise=0.0)

    assert 1 in active


def test_evaluate_scores_overlap():
    engine = make_system()

    score = engine.evaluate([1, 2], [1, 2])
    assert score == 1.0

    score = engine.evaluate([1], [2])
    assert score == 0.0


def test_focus_returns_active_and_score():
    engine = make_system()

    active, score = engine.focus([2], target_ids=[1], steps=5)

    assert 1 in active
    assert score > 0.0


if __name__ == "__main__":
    test_blend_recalls_sensory_pattern()
    test_evaluate_scores_overlap()
    test_focus_returns_active_and_score()
    print("Creativity tests passed")
