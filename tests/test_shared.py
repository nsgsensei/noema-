import numpy as np

import demo_concepts as d
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.network import build_network, learn_experience, recall_accuracy
from noema.core.shared import SharedBase

AUDIO = AudioEncoder(d.SAMPLE_RATE, d.FRAME, 32)
IMAGE = ImageEncoder(8, 8)


def make_base():
    network = build_network(competition=True)
    for name, freq, picture in d.WORLD:
        learn_experience(
            network,
            {"audio": AUDIO.encode(d.tone(freq)), "image": IMAGE.encode(picture)},
            name,
        )
    return SharedBase(network)


def event(freq, picture):
    return {
        "audio": AUDIO.encode(d.tone(freq)),
        "image": IMAGE.encode(picture),
    }


def test_overlay_starts_with_the_base_memories():
    base = make_base()
    overlay = base.new_overlay()

    assert overlay.base_memory_count() == 6
    assert overlay.private_memory_count() == 0
    assert overlay.recall_accuracy() == 1.0


def test_private_learning_does_not_touch_the_base():
    base = make_base()
    before = len(base.network.truth)
    before_neurons = len(base.network.runtime.neurons.id_to_index)

    overlay = base.new_overlay()
    overlay.learn(event(500.0, d.solid(1, 0, 1)), "magenta")

    assert len(base.network.truth) == before
    assert len(base.network.runtime.neurons.id_to_index) == before_neurons
    assert overlay.private_memory_count() == 1
    assert overlay.recall_accuracy() == 1.0


def test_two_overlays_do_not_share_private_memories():
    base = make_base()

    alice = base.new_overlay()
    bob = base.new_overlay()

    alice.learn(event(500.0, d.solid(1, 0, 1)), "alice magenta")

    assert alice.private_memory_count() == 1
    assert bob.private_memory_count() == 0
    assert bob.recall_accuracy() == 1.0


def test_overlay_can_learn_several_private_memories():
    base = make_base()
    overlay = base.new_overlay()

    overlay.learn(event(500.0, d.solid(1, 0, 1)), "magenta")
    overlay.learn(event(12000.0, d.solid(0, 1, 1)), "cyan")
    overlay.learn(event(4500.0, d.solid(0.5, 0, 1)), "purple")

    assert overlay.private_memory_count() == 3
    assert overlay.recall_accuracy() == 1.0


def test_base_weights_are_unchanged_after_overlay_learning():
    base = make_base()
    runtime = base.network.runtime

    weights = runtime.synapses.weight[:runtime.synapses.size].copy()
    thresholds = runtime.neurons.threshold[:runtime.neurons.size].copy()

    overlay = base.new_overlay()
    overlay.learn(event(500.0, d.solid(1, 0, 1)), "magenta")

    assert np.array_equal(weights, runtime.synapses.weight[:runtime.synapses.size])
    assert np.array_equal(thresholds, runtime.neurons.threshold[:runtime.neurons.size])


def test_overlay_has_the_same_sensor_layout():
    base = make_base()
    overlay = base.new_overlay()

    assert len(overlay.network.mapper.groups) == len(base.network.mapper.groups)
    assert set(overlay.network.mapper.groups) == set(base.network.mapper.groups)


def test_a_private_memory_can_be_recalled_from_its_sound():
    base = make_base()
    overlay = base.new_overlay()

    overlay.learn(event(500.0, d.solid(1, 0, 1)), "magenta")

    assert overlay.recall_accuracy() == 1.0


def test_base_network_is_still_usable_after_overlays_are_created():
    base = make_base()
    base.new_overlay()
    base.new_overlay()

    assert recall_accuracy(base.network) == 1.0
