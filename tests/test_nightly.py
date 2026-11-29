import copy

import numpy as np

import demo_concepts as d
from noema.core.encoders import AudioEncoder, EncodedSignal, ImageEncoder
from noema.core.network import build_network, learn_experience, recall_accuracy
from noema.core.nightly import (
    EventQueue,
    ExperienceEvent,
    NightlyLoop,
    validate_event,
)

AUDIO = AudioEncoder(d.SAMPLE_RATE, d.FRAME, 32)
IMAGE = ImageEncoder(8, 8)

_BASE = []


def base_network():
    if not _BASE:
        network = build_network(competition=True)
        for name, freq, picture in d.WORLD:
            learn_experience(
                network,
                {
                    "audio": AUDIO.encode(d.tone(freq)),
                    "image": IMAGE.encode(picture),
                },
                name,
            )
        _BASE.append(network)

    return copy.deepcopy(_BASE[0])


def event(tenant, label, freq, picture):
    return ExperienceEvent(
        tenant,
        {
            "audio": AUDIO.encode(d.tone(freq)),
            "image": IMAGE.encode(picture),
        },
        label,
    )


def good_a():
    return event("A", "500 Hz + magenta", 500.0, d.solid(1, 0, 1))


def good_b():
    return event("A", "12000 Hz + cyan", 12000.0, d.solid(0, 1, 1))


def good_c():
    return event("A", "4500 Hz + purple", 4500.0, d.solid(0.5, 0, 1))


def conflict():
    return event("A", "300 Hz + blue (conflict)", 300.0, d.solid(0, 0, 1))


def make_loop(**kwargs):
    queue = EventQueue()
    return queue, NightlyLoop(queue, factory=base_network, **kwargs)


def snapshot(network):
    runtime = network.runtime
    return (
        runtime.t,
        runtime.synapses.weight[:runtime.synapses.size].copy(),
        runtime.neurons.threshold[:runtime.neurons.size].copy(),
        len(network.truth),
        len(runtime.neurons.id_to_index),
    )


def unchanged(network, before):
    after = snapshot(network)
    return (
        after[0] == before[0]
        and np.array_equal(after[1], before[1])
        and np.array_equal(after[2], before[2])
        and after[3:] == before[3:]
    )


def test_a_well_formed_event_validates():
    assert validate_event(good_a()) is None


def test_malformed_events_are_rejected_with_a_reason():
    valid = good_a()

    cases = []

    cases.append(ExperienceEvent("", valid.channels))
    cases.append(ExperienceEvent("A", {"audio": valid.channels["audio"]}))
    cases.append(ExperienceEvent("A", "not a dict"))
    cases.append(ExperienceEvent("A", {**valid.channels, "extra": valid.channels["audio"]}))
    cases.append(ExperienceEvent("A", {"audio": EncodedSignal(bands={}), "image": valid.channels["image"]}))
    cases.append(ExperienceEvent("A", {"audio": EncodedSignal(bands={("audio", 0, 0): float("nan")}), "image": valid.channels["image"]}))
    cases.append(ExperienceEvent("A", {"audio": EncodedSignal(bands={("audio", 0, 0): -1.0}), "image": valid.channels["image"]}))
    cases.append(ExperienceEvent("A", {"audio": EncodedSignal(bands={("audio", 0, 0): 0.0}), "image": valid.channels["image"]}))
    cases.append(ExperienceEvent("A", {"audio": EncodedSignal(bands={("lum", 0, 0): 1.0}), "image": valid.channels["image"]}))
    cases.append(ExperienceEvent("A", {"audio": EncodedSignal(bands={"audio": 1.0}), "image": valid.channels["image"]}))
    cases.append(ExperienceEvent("A", {"audio": EncodedSignal(bands={("audio", 0, 0): "loud"}), "image": valid.channels["image"]}))

    for case in cases:
        reason = validate_event(case)
        assert isinstance(reason, str) and reason


def test_too_many_bands_is_rejected():
    valid = good_a()

    assert validate_event(valid, max_bands=3) == "too many bands"


def test_queue_is_first_in_first_out_and_counts_pending():
    queue = EventQueue()

    queue.put(ExperienceEvent("A", {}, "one"))
    queue.put(ExperienceEvent("A", {}, "two"))
    queue.put(ExperienceEvent("B", {}, "other"))

    assert queue.pending("A") == 2
    assert queue.tenants() == ["A", "B"]

    assert [e.label for e in queue.drain("A", limit=1)] == ["one"]
    assert [e.label for e in queue.drain("A")] == ["two"]
    assert queue.pending("A") == 0
    assert queue.pending("B") == 1
    assert queue.drain("nobody") == []


def test_one_tenants_backlog_does_not_block_another():
    queue = EventQueue(max_per_tenant=2)

    queue.put(ExperienceEvent("A", {}))
    queue.put(ExperienceEvent("A", {}))

    try:
        queue.put(ExperienceEvent("A", {}))
        assert False
    except OverflowError:
        pass

    queue.put(ExperienceEvent("B", {}))
    assert queue.pending("B") == 1


def test_good_events_are_learned_and_promoted():
    queue, loop = make_loop()
    live_before = loop.network_for("A")

    queue.put(good_a())
    queue.put(good_b())

    report = loop.run_tenant("A")

    network = loop.networks["A"]

    assert report.received == 2
    assert report.accepted == 2
    assert report.quarantined == 0
    assert report.rejected == []
    assert network is not live_before
    assert len(network.truth) == 8
    assert recall_accuracy(network) == 1.0
    assert network.new_from == len(network.truth)


def test_a_conflicting_event_is_quarantined_and_the_network_is_untouched():
    queue, loop = make_loop()
    network = loop.network_for("A")
    before = snapshot(network)

    queue.put(conflict())

    report = loop.run_tenant("A")

    assert report.accepted == 0
    assert report.quarantined == 1
    assert loop.networks["A"] is network
    assert unchanged(network, before)
    assert recall_accuracy(network) == 1.0

    held, reasons = loop.quarantine["A"][0]
    assert held.label == "300 Hz + blue (conflict)"
    assert reasons
    assert any("memories" in reason for reason in reasons)


def test_invalid_events_never_reach_the_network():
    queue, loop = make_loop()
    network = loop.network_for("A")
    before = snapshot(network)

    queue.put(ExperienceEvent("A", {"audio": EncodedSignal(bands={})}, "broken"))

    report = loop.run_tenant("A")

    assert report.received == 1
    assert report.accepted == 0
    assert report.quarantined == 0
    assert [label for label, _ in report.rejected] == ["broken"]
    assert loop.networks["A"] is network
    assert unchanged(network, before)


def test_one_bad_event_does_not_poison_the_rest_of_the_batch():
    queue, loop = make_loop()

    queue.put(good_a())
    queue.put(conflict())
    queue.put(good_c())

    report = loop.run_tenant("A")

    network = loop.networks["A"]

    assert report.accepted == 2
    assert report.quarantined == 1
    assert [label for label, _ in report.event_reasons] == ["300 Hz + blue (conflict)"]
    assert len(network.truth) == 8
    assert recall_accuracy(network) == 1.0


def test_without_isolation_a_bad_event_sinks_the_whole_batch():
    queue, loop = make_loop(isolate_failures=False)
    network = loop.network_for("A")
    before = snapshot(network)

    queue.put(good_a())
    queue.put(conflict())

    report = loop.run_tenant("A")

    assert report.accepted == 0
    assert report.quarantined == 2
    assert unchanged(loop.networks["A"], before)


def test_a_repeated_lesson_is_accepted_and_merged_not_duplicated():
    queue, loop = make_loop()
    network = loop.network_for("A")
    neurons_before = len(network.runtime.neurons.id_to_index)

    queue.put(event("A", "300 Hz + red again", 300.0, d.solid(1, 0, 0)))

    report = loop.run_tenant("A")

    updated = loop.networks["A"]

    assert report.accepted == 1
    assert len(updated.truth) == 6
    assert len(updated.runtime.neurons.id_to_index) == neurons_before
    assert len(updated.binder.concepts) == 6
    assert recall_accuracy(updated) == 1.0


def test_tenants_never_share_a_network():
    queue, loop = make_loop()

    other = loop.network_for("B")
    before = snapshot(other)

    queue.put(good_a())
    queue.put(event("B", "kept waiting", 12000.0, d.solid(0, 1, 1)))

    loop.run_tenant("A")

    assert loop.networks["A"] is not other
    assert loop.networks["B"] is other
    assert unchanged(other, before)
    assert queue.pending("B") == 1
    assert len(loop.networks["A"].truth) == 7


def test_run_all_serves_every_tenant_with_pending_events():
    queue, loop = make_loop()

    queue.put(good_a())
    queue.put(event("B", "12000 Hz + cyan", 12000.0, d.solid(0, 1, 1)))

    reports = loop.run_all()

    assert set(reports) == {"A", "B"}
    assert reports["A"].accepted == 1
    assert reports["B"].accepted == 1
    assert len(loop.networks["A"].truth) == 7
    assert len(loop.networks["B"].truth) == 7
    assert queue.tenants() == []


def test_a_quiet_night_changes_nothing():
    queue, loop = make_loop()
    network = loop.network_for("A")
    before = snapshot(network)

    report = loop.run_tenant("A")

    assert report.received == 0
    assert report.accepted == 0
    assert loop.networks["A"] is network
    assert unchanged(network, before)


def test_the_limit_leaves_the_rest_of_the_backlog_for_tomorrow():
    queue, loop = make_loop()

    queue.put(good_a())
    queue.put(good_b())

    report = loop.run_tenant("A", limit=1)

    assert report.received == 1
    assert queue.pending("A") == 1


def test_networks_are_created_lazily_once_per_tenant():
    calls = []

    def factory():
        calls.append(1)
        return base_network()

    loop = NightlyLoop(EventQueue(), factory=factory)

    assert calls == []

    first = loop.network_for("A")
    again = loop.network_for("A")
    loop.network_for("B")

    assert first is again
    assert len(calls) == 2


def test_memories_learned_on_one_night_survive_the_next():
    queue, loop = make_loop()

    queue.put(good_a())
    loop.run_tenant("A")

    queue.put(good_b())
    loop.run_tenant("A")

    network = loop.networks["A"]

    assert len(network.truth) == 8
    assert recall_accuracy(network) == 1.0
