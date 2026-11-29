import demo_concepts as d
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.network import build_network, learn_experience, recall_accuracy
from noema.core.shared import SharedBase

AUDIO = AudioEncoder(d.SAMPLE_RATE, d.FRAME, 32)
IMAGE = ImageEncoder(8, 8)


def main():
    base_network = build_network(competition=True)
    for name, freq, picture in d.WORLD:
        learn_experience(
            base_network,
            {"audio": AUDIO.encode(d.tone(freq)), "image": IMAGE.encode(picture)},
            name,
        )

    base = SharedBase(base_network)

    alice = base.new_overlay()
    bob = base.new_overlay()

    alice.learn(
        {"audio": AUDIO.encode(d.tone(500.0)), "image": IMAGE.encode(d.solid(1, 0, 1))},
        "magenta",
    )

    print(f"base memories: {len(base.network.truth)}")
    print(f"alice: {alice.base_memory_count()} shared + {alice.private_memory_count()} private")
    print(f"bob:   {bob.base_memory_count()} shared + {bob.private_memory_count()} private")
    print(f"alice recall: {alice.recall_accuracy():.2f}")
    print(f"bob recall:   {bob.recall_accuracy():.2f}")
    print(f"base recall:  {recall_accuracy(base.network):.2f}")


if __name__ == "__main__":
    main()
