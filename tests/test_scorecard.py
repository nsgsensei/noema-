from noema.core.store import NeuronStore, SynapseStore
from noema.core.runtime import Runtime
from noema.core.control import GoldenMemories
from noema.core.scorecard import (
    Scorecard,
    completion_score,
    retention_score,
    cost_score,
)


def test_scorecard_reports_pass_and_fail():
    card = Scorecard()
    card.register("good", lambda: 0.9, threshold=0.5)
    card.register("bad", lambda: 0.2, threshold=0.5)

    report = card.run()

    assert report["results"]["good"]["passed"] is True
    assert report["results"]["bad"]["passed"] is False
    assert report["passed"] is False


def test_failing_check_scores_zero():
    card = Scorecard()

    def broken():
        raise RuntimeError("boom")

    card.register("broken", broken, threshold=0.1)
    report = card.run()

    assert report["results"]["broken"]["score"] == 0.0
    assert report["passed"] is False


def test_pattern_completion_from_partial_cue():
    neurons = NeuronStore()
    synapses = SynapseStore()

    for nid in (1, 2, 3):
        neurons.add(nid, bias=0.0, threshold=1.0)

    synapses.add(source=1, target=2, weight=1.0, direction=0)
    synapses.add(source=1, target=3, weight=1.0, direction=0)

    runtime = Runtime(neurons, synapses)

    def run_completion():
        runtime.stimulate(1, value=1.0)
        recalled = set()
        for _ in range(4):
            recalled.update(runtime.tick())
        return completion_score(sorted(recalled), [1, 2, 3])

    card = Scorecard()
    card.register("pattern_completion", run_completion, threshold=0.9)
    report = card.run()

    assert report["results"]["pattern_completion"]["passed"] is True


def test_retention_with_golden_memories():
    golden = GoldenMemories()
    golden.add([1, 2])

    before = golden.retention([1, 2])
    after = golden.retention([1])

    assert retention_score(before, after) == 0.5


def test_cost_score():
    assert cost_score(50, 100) == 1.0
    assert cost_score(200, 100) == 0.5
    assert cost_score(10, 0) == 0.0


if __name__ == "__main__":
    test_scorecard_reports_pass_and_fail()
    test_failing_check_scores_zero()
    test_pattern_completion_from_partial_cue()
    test_retention_with_golden_memories()
    test_cost_score()
    print("Scorecard tests passed")
