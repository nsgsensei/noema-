import numpy as np

from demo_concepts import learn, recall_all
from noema.core.maintenance import Maintenance
from noema.core.promotion import ShadowPromotion
from noema.core.replay import ReplayBuffer, Consolidator, concept_patterns
from noema.core.scorecard import Scorecard
from noema.core.sleep import SleepCycle


def make_stub_scorecard(system):
    card = Scorecard()
    card.register("a", lambda: system["a"], threshold=0.5)
    card.register("b", lambda: system["b"], threshold=0.5)
    return card


def set_values(**values):
    def train(system):
        system.update(values)
    return train


def test_an_improving_change_is_promoted_and_live_is_untouched():
    live = {"a": 0.6, "b": 0.6}

    result = ShadowPromotion(set_values(a=0.9), make_stub_scorecard).run(live)

    assert result.promoted
    assert result.reasons == []
    assert result.system is not live
    assert result.system["a"] == 0.9
    assert live["a"] == 0.6


def test_a_regression_is_rejected_even_if_it_still_passes_thresholds():
    live = {"a": 0.6, "b": 0.9}

    result = ShadowPromotion(set_values(b=0.6), make_stub_scorecard).run(live)

    assert not result.promoted
    assert result.system is live
    assert any("b regressed" in reason for reason in result.reasons)


def test_a_small_regression_is_allowed_within_tolerance():
    live = {"a": 0.6, "b": 0.6}

    gate = ShadowPromotion(
        set_values(b=0.55), make_stub_scorecard, tolerance=0.1
    )

    assert gate.run(live).promoted


def test_unmonitored_checks_only_need_to_meet_their_threshold():
    live = {"a": 0.9, "b": 0.9}

    gate = ShadowPromotion(
        set_values(a=0.6),
        make_stub_scorecard,
        regression_checks=["b"],
    )

    result = gate.run(live)

    assert result.promoted
    assert result.system["a"] == 0.6


def test_monitored_checks_still_catch_regressions():
    live = {"a": 0.9, "b": 0.9}

    gate = ShadowPromotion(
        set_values(b=0.6),
        make_stub_scorecard,
        regression_checks=["b"],
    )

    result = gate.run(live)

    assert not result.promoted
    assert any("b regressed" in reason for reason in result.reasons)


def test_unmonitored_checks_must_still_meet_their_threshold():
    live = {"a": 0.9, "b": 0.9}

    gate = ShadowPromotion(
        set_values(a=0.2),
        make_stub_scorecard,
        regression_checks=["b"],
    )

    result = gate.run(live)

    assert not result.promoted
    assert any("below threshold" in reason for reason in result.reasons)


def test_failing_a_threshold_blocks_promotion_by_default():
    live = {"a": 0.3, "b": 0.9}

    result = ShadowPromotion(set_values(a=0.4), make_stub_scorecard).run(live)

    assert not result.promoted
    assert result.system is live
    assert any("below threshold" in reason for reason in result.reasons)


def test_a_partial_improvement_can_be_allowed():
    live = {"a": 0.3, "b": 0.9}

    gate = ShadowPromotion(
        set_values(a=0.4), make_stub_scorecard, require_all_pass=False
    )

    result = gate.run(live)

    assert result.promoted
    assert result.system["a"] == 0.4


def test_a_crashing_training_step_is_contained():
    live = {"a": 0.6, "b": 0.6}

    def broken(system):
        system["a"] = 0.0
        raise RuntimeError("boom")

    result = ShadowPromotion(broken, make_stub_scorecard).run(live)

    assert not result.promoted
    assert result.system is live
    assert result.candidate is None
    assert live == {"a": 0.6, "b": 0.6}
    assert any("training failed" in reason for reason in result.reasons)


def test_measuring_never_changes_the_live_or_the_promoted_system():
    def make_scorecard(system):
        card = Scorecard()

        def check():
            system["touched"] = True
            return system["a"]

        card.register("a", check, threshold=0.5)
        return card

    live = {"a": 0.6}

    result = ShadowPromotion(set_values(a=0.8), make_scorecard).run(live)

    assert result.promoted
    assert "touched" not in live
    assert "touched" not in result.system


def test_missing_checks_after_training_block_promotion():
    live = {"a": 0.6, "b": 0.6}

    def make_scorecard(system):
        card = Scorecard()
        card.register("a", lambda: system["a"], threshold=0.5)
        if "drop_b" not in system:
            card.register("b", lambda: system["b"], threshold=0.5)
        return card

    result = ShadowPromotion(set_values(drop_b=True), make_scorecard).run(live)

    assert not result.promoted
    assert any("missing" in reason for reason in result.reasons)


def accuracy(system):
    runtime, mapper, binder, truth = system
    results = recall_all(runtime, mapper, truth)
    return sum(1 for _, _, ok in results if ok) / len(results)


def make_network_scorecard(system):
    card = Scorecard()
    card.register("recall", lambda: accuracy(system), threshold=1.0)
    return card


def sleep_training(cycles):
    def train(system):
        runtime, mapper, binder, truth = system

        buffer = ReplayBuffer()
        for pattern in concept_patterns(runtime.synapses, binder.concepts):
            buffer.store(pattern)

        SleepCycle(
            runtime,
            buffer,
            Consolidator(runtime, buffer),
            maintenance=Maintenance(runtime),
        ).run(cycles)

    return train


def damage_first_concept(system):
    runtime, mapper, binder, truth = system
    concept = binder.concepts[0]

    for si in list(runtime.synapses.outgoing_for(concept)):
        runtime.synapses.weight[si] = 0.05
    for si in list(runtime.synapses.incoming_for(concept)):
        runtime.synapses.weight[si] = 0.05


def concept_weights(system):
    runtime, mapper, binder, truth = system
    concept = binder.concepts[0]
    return [
        float(runtime.synapses.weight[si])
        for si in runtime.synapses.outgoing_for(concept)
    ]


def test_a_healthy_sleep_is_promoted_and_recall_is_preserved():
    live = learn(competition=True)
    before = concept_weights(live)

    result = ShadowPromotion(sleep_training(5), make_network_scorecard).run(live)

    assert result.promoted
    assert result.system is not live
    assert result.reasons == []
    assert result.candidate["results"]["recall"]["score"] == 1.0

    assert concept_weights(live) == before
    assert all(b > a for a, b in zip(before, concept_weights(result.system)))
    assert accuracy(result.system) == 1.0


def test_damaging_training_is_rejected_and_live_keeps_working():
    live = learn(competition=True)

    result = ShadowPromotion(damage_first_concept, make_network_scorecard).run(live)

    assert not result.promoted
    assert result.system is live
    assert result.candidate["results"]["recall"]["score"] < 1.0
    assert any("recall" in reason for reason in result.reasons)
    assert accuracy(live) == 1.0


def test_a_rejected_run_leaves_the_live_network_bit_for_bit_unchanged():
    live = learn(competition=True)
    runtime = live[0]

    weights = runtime.synapses.weight[:runtime.synapses.size].copy()
    thresholds = runtime.neurons.threshold[:runtime.neurons.size].copy()
    fires = runtime.neurons.fires[:runtime.neurons.size].copy()
    t = runtime.t

    ShadowPromotion(damage_first_concept, make_network_scorecard).run(live)

    assert runtime.t == t
    assert np.array_equal(weights, runtime.synapses.weight[:runtime.synapses.size])
    assert np.array_equal(thresholds, runtime.neurons.threshold[:runtime.neurons.size])
    assert np.array_equal(fires, runtime.neurons.fires[:runtime.neurons.size])


def test_nightly_loop_promotes_round_after_round():
    system = learn(competition=True)
    gate = ShadowPromotion(sleep_training(3), make_network_scorecard)

    history = [concept_weights(system)]

    for _ in range(3):
        result = gate.run(system)
        assert result.promoted
        system = result.system
        history.append(concept_weights(system))

    for earlier, later in zip(history, history[1:]):
        assert all(b > a for a, b in zip(earlier, later))

    assert accuracy(system) == 1.0


def test_nightly_loop_survives_a_bad_night_in_the_middle():
    system = learn(competition=True)

    good = ShadowPromotion(sleep_training(3), make_network_scorecard)
    bad = ShadowPromotion(damage_first_concept, make_network_scorecard)

    system = good.run(system).system
    after_good = concept_weights(system)

    rejected = bad.run(system)
    assert not rejected.promoted
    assert rejected.system is system
    assert concept_weights(system) == after_good

    resumed = good.run(system)
    assert resumed.promoted
    assert accuracy(resumed.system) == 1.0
