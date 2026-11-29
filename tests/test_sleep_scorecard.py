from demo_concepts import learn, recall_all
from noema.core.maintenance import Maintenance
from noema.core.replay import ReplayBuffer, Consolidator, concept_patterns
from noema.core.scorecard import Scorecard, retention_score
from noema.core.sleep import SleepCycle


def accuracy(runtime, mapper, truth):
    results = recall_all(runtime, mapper, truth)
    return sum(1 for _, _, ok in results if ok) / len(results)


def sleep_for(runtime, binder, cycles):
    buffer = ReplayBuffer()
    for pattern in concept_patterns(runtime.synapses, binder.concepts):
        buffer.store(pattern)

    sleep = SleepCycle(
        runtime,
        buffer,
        Consolidator(runtime, buffer),
        maintenance=Maintenance(runtime),
    )

    return [sleep.run(1) for _ in range(cycles)]


def scorecard_after_sleeping(cycles):
    runtime, mapper, binder, truth = learn(competition=True)

    before = accuracy(runtime, mapper, truth)
    sleep_for(runtime, binder, cycles)
    after = accuracy(runtime, mapper, truth)

    card = Scorecard()
    card.register("recall_before_sleep", lambda: before, threshold=1.0)
    card.register("recall_after_sleep", lambda: after, threshold=1.0)
    card.register(
        "retention_through_sleep",
        lambda: retention_score(before, after),
        threshold=1.0,
    )

    return card.run()


def test_memories_survive_one_sleep_cycle():
    assert scorecard_after_sleeping(1)["passed"]


def test_memories_survive_several_sleep_cycles():
    assert scorecard_after_sleeping(5)["passed"]


def test_memories_survive_many_sleep_cycles():
    assert scorecard_after_sleeping(25)["passed"]


def test_sleep_does_not_create_or_remove_neurons_in_a_healthy_network():
    runtime, mapper, binder, truth = learn(competition=True)

    before = len(runtime.neurons.id_to_index)
    reports = sleep_for(runtime, binder, 10)

    assert len(runtime.neurons.id_to_index) == before
    assert len(runtime.neurons.probation) == 0
    assert all(r["maintenance"]["merged"] == 0 for r in reports)
    assert all(r["maintenance"]["pruned"] == 0 for r in reports)
    assert all(r["pruned"] == 0 for r in reports)


def test_sleep_keeps_concept_thresholds_at_baseline():
    runtime, mapper, binder, truth = learn(competition=True)

    sleep_for(runtime, binder, 10)
    runtime.settle()

    for concept in binder.concepts:
        i = runtime.neurons.index_of(concept)
        assert float(runtime.neurons.threshold[i]) < binder.weight


def test_sleep_strengthens_memory_links_without_runaway():
    runtime, mapper, binder, truth = learn(competition=True)

    concept = binder.concepts[0]
    links = runtime.synapses.outgoing_for(concept)
    before = [float(runtime.synapses.weight[si]) for si in links]

    sleep_for(runtime, binder, 25)

    after = [float(runtime.synapses.weight[si]) for si in links]

    assert all(b > a for a, b in zip(before, after))
    assert all(w < 1.5 for w in after)


if __name__ == "__main__":
    test_memories_survive_one_sleep_cycle()
    test_memories_survive_several_sleep_cycles()
    test_memories_survive_many_sleep_cycles()
    test_sleep_does_not_create_or_remove_neurons_in_a_healthy_network()
    test_sleep_keeps_concept_thresholds_at_baseline()
    test_sleep_strengthens_memory_links_without_runaway()
    print("Sleep scorecard tests passed")
