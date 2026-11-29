from demo_concepts import WORLD, build, run, settle, tone
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.experience import Experience


def learn_world(competition):
    runtime, mapper, binder = build(competition)
    audio_enc = AudioEncoder(sample_rate=48000, frame_size=2048, bands=32)
    image_enc = ImageEncoder(bands=8, orientations=8)

    for _, freq, picture in WORLD:
        binder.bind(
            Experience(
                channels={
                    "audio": audio_enc.encode(tone(freq)),
                    "image": image_enc.encode(picture),
                }
            )
        )
        settle(runtime)

    return runtime, mapper, binder


def test_bind_creates_one_concept_per_experience():
    runtime, mapper, binder = learn_world(competition=True)

    assert len(binder.concepts) == len(WORLD)
    assert len(set(binder.concepts)) == len(WORLD)

    for concept_id in binder.concepts:
        assert runtime.neurons.contains(concept_id)
        assert len(runtime.synapses.incoming_for(concept_id)) >= 2
        assert len(runtime.synapses.outgoing_for(concept_id)) >= 2


def test_first_concept_stays_reachable_from_a_single_cue():
    runtime, mapper, binder = learn_world(competition=True)

    runtime.settle()

    first = binder.concepts[0]
    i = runtime.neurons.index_of(first)

    assert float(runtime.neurons.threshold[i]) < binder.weight


def test_all_memories_recalled_exactly_with_competition():
    results = run(competition=True)

    assert len(results) == len(WORLD)
    assert all(correct for _, _, correct in results)


def test_competition_does_better_than_no_competition():
    with_competition = sum(1 for _, _, ok in run(competition=True) if ok)
    without = sum(1 for _, _, ok in run(competition=False) if ok)

    assert with_competition > without


if __name__ == "__main__":
    test_bind_creates_one_concept_per_experience()
    test_first_concept_stays_reachable_from_a_single_cue()
    test_all_memories_recalled_exactly_with_competition()
    test_competition_does_better_than_no_competition()
    print("Concept tests passed")
