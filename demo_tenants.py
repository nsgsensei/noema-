import demo_concepts as d
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.network import build_network, learn_experience
from noema.core.shared import SharedBase
from noema.core.tenants import TenantRegistry

AUDIO = AudioEncoder(d.SAMPLE_RATE, d.FRAME, 32)
IMAGE = ImageEncoder(8, 8)


def main():
    network = build_network(competition=True)
    for name, freq, picture in d.WORLD:
        learn_experience(
            network,
            {"audio": AUDIO.encode(d.tone(freq)), "image": IMAGE.encode(picture)},
            name,
        )

    registry = TenantRegistry(SharedBase(network))

    registry.learn(
        "alice",
        {"audio": AUDIO.encode(d.tone(500.0)), "image": IMAGE.encode(d.solid(1, 0, 1))},
        "magenta",
    )

    registry.learn(
        "bob",
        {"audio": AUDIO.encode(d.tone(12000.0)), "image": IMAGE.encode(d.solid(0, 1, 1))},
        "cyan",
    )

    print(f"tenants: {registry.tenant_ids()}")
    print(f"alice private: {registry.private_memory_count('alice')}")
    print(f"bob private:   {registry.private_memory_count('bob')}")
    print(f"alice recall:  {registry.recall_accuracy('alice'):.2f}")
    print(f"bob recall:    {registry.recall_accuracy('bob'):.2f}")


if __name__ == "__main__":
    main()
