import numpy as np

from noema.core.store import NeuronStore, SynapseStore
from noema.core.regions import RegionManager
from noema.core.runtime import Runtime
from noema.core.wiring import Wiring
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.sensors import SensorMapper
from noema.core.experience import Experience, CrossModalBinder
from noema.core.replay import ReplayBuffer, Consolidator
from noema.core.sleep import SleepCycle

SAMPLE_RATE = 48000
FRAME = 2048


def tone(freq):
    t = np.arange(FRAME) / SAMPLE_RATE
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


def solid(r, g, b, size=32):
    img = np.zeros((size, size, 3), dtype=np.float32)
    img[..., 0], img[..., 1], img[..., 2] = r, g, b
    return img


def build():
    neurons = NeuronStore()
    synapses = SynapseStore()
    regions = RegionManager(neurons)
    sensory = regions.create_region("sensory", gate_threshold=0.5)
    runtime = Runtime(neurons, synapses, regions=regions)
    mapper = SensorMapper(runtime, regions, sensory, neurons_per_band=4)
    wiring = Wiring(neurons, synapses)
    binder = CrossModalBinder(mapper, wiring)
    return runtime, synapses, mapper, binder


def settle(runtime, steps=8):
    for _ in range(steps):
        runtime.tick()


def top_band(encoded):
    return max(encoded.bands, key=encoded.bands.get)


def recall_image_bands(runtime, mapper, audio_key, steps=2):
    first_ids = {g[0]: k for k, g in mapper.groups.items()}
    runtime.stimulate(mapper.groups[audio_key][0], 1.0)

    seen = set()
    for _ in range(steps):
        for nid in runtime.tick():
            key = first_ids.get(nid)
            if key is not None and key[0] != "audio":
                seen.add(key)
    return seen


def jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def main():
    runtime, synapses, mapper, binder = build()
    audio_enc = AudioEncoder(sample_rate=SAMPLE_RATE, frame_size=FRAME, bands=32)
    image_enc = ImageEncoder(bands=8, orientations=8)

    world = {
        "low tone + red": (tone(440.0), solid(1.0, 0.0, 0.0)),
        "high tone + blue": (tone(3520.0), solid(0.0, 0.0, 1.0)),
    }

    buffer = ReplayBuffer()
    truth = {}

    print("LEARNING")
    for name, (sound, picture) in world.items():
        a = audio_enc.encode(sound)
        i = image_enc.encode(picture)

        links = binder.bind(Experience(channels={"audio": a, "image": i}))

        active = set()
        for _ in range(5):
            active.update(runtime.tick())
        buffer.store(sorted(active))

        truth[name] = (
            top_band(a),
            {k for k, e in i.bands.items() if e >= binder.min_energy},
        )
        print(f"  {name}: {links} links created, {len(active)} neurons fired")

    settle(runtime)

    def test_recall(label):
        print(label)
        correct = 0
        for name, (audio_key, image_keys) in truth.items():
            recalled = recall_image_bands(runtime, mapper, audio_key)
            score = jaccard(recalled, image_keys)
            others = [
                jaccard(recalled, keys)
                for other, (_, keys) in truth.items()
                if other != name
            ]
            best = score > max(others)
            correct += int(best)
            print(f"  cue {name.split(' + ')[0]}: overlap {score:.2f}, best match: {best}")
            settle(runtime)
        return correct

    before = test_recall("RECALL BEFORE SLEEP")

    consolidator = Consolidator(runtime, buffer, steps=3)
    sleep = SleepCycle(runtime, buffer, consolidator)
    report = sleep.run(cycles=2)
    settle(runtime)
    print("SLEEP", report)

    after = test_recall("RECALL AFTER SLEEP")

    print(f"neurons: {runtime.neurons.size}, synapses: {synapses.size}")
    print(f"correct before sleep: {before}/2, after sleep: {after}/2")


if __name__ == "__main__":
    main()
