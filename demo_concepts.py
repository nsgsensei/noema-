import numpy as np

from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.experience import Experience
from noema.core.network import (
    build_network,
    jaccard,
    recall_image_bands,
    settle,
    top_band,
)

SAMPLE_RATE = 48000
FRAME = 2048


def tone(freq):
    t = np.arange(FRAME) / SAMPLE_RATE
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


def solid(r, g, b, size=32):
    img = np.zeros((size, size, 3), dtype=np.float32)
    img[..., 0], img[..., 1], img[..., 2] = r, g, b
    return img


def stripes(period, size=32):
    x = np.arange(size)
    row = ((x // (period // 2)) % 2).astype(np.float32)
    return np.repeat(row[None, :, None], size, axis=0).repeat(3, axis=2)


def build(competition):
    network = build_network(competition=competition)
    return network.runtime, network.mapper, network.binder


WORLD = [
    ("300 Hz + red", 300.0, solid(1, 0, 0)),
    ("800 Hz + blue", 800.0, solid(0, 0, 1)),
    ("1500 Hz + green", 1500.0, solid(0, 1, 0)),
    ("3000 Hz + fine stripes", 3000.0, stripes(4)),
    ("6000 Hz + wide stripes", 6000.0, stripes(16)),
    ("9000 Hz + yellow", 9000.0, solid(1, 1, 0)),
]


def learn(competition, world=WORLD):
    runtime, mapper, binder = build(competition)
    audio_enc = AudioEncoder(sample_rate=SAMPLE_RATE, frame_size=FRAME, bands=32)
    image_enc = ImageEncoder(bands=8, orientations=8)

    truth = []
    for name, freq, picture in world:
        a = audio_enc.encode(tone(freq))
        i = image_enc.encode(picture)

        binder.bind(Experience(channels={"audio": a, "image": i}))
        settle(runtime)

        truth.append(
            (name, top_band(a),
             {k for k, e in i.bands.items() if e >= binder.min_energy})
        )

    return runtime, mapper, binder, truth


def recall_all(runtime, mapper, truth):
    results = []
    for name, audio_key, image_keys in truth:
        recalled = recall_image_bands(runtime, mapper, audio_key)
        scores = [jaccard(recalled, keys) for _, _, keys in truth]
        own = jaccard(recalled, image_keys)
        correct = own == 1.0 and sorted(scores)[-2] < own
        results.append((name, own, correct))
        settle(runtime, steps=40)

    return results


def run(competition, world=WORLD, before_recall=None):
    runtime, mapper, binder, truth = learn(competition, world)

    if before_recall is not None:
        before_recall(runtime, mapper, binder)

    return recall_all(runtime, mapper, truth)


def main():
    for competition in (False, True):
        label = "WITH competition" if competition else "NO competition"
        results = run(competition)
        correct = sum(1 for _, _, ok in results if ok)
        print(label)
        for name, own, ok in results:
            print(f"  {name}: overlap {own:.2f}, exact and unique: {ok}")
        print(f"  correct: {correct}/{len(results)}")


if __name__ == "__main__":
    main()
