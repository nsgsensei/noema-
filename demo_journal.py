import demo_concepts as d
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.journal import TenantJournal
from noema.core.network import build_network, learn_experience
from noema.core.shared import SharedBase
from noema.core.tenants import TenantRegistry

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


def main():
    path = "tenant_journal.jsonl"
    journal = TenantJournal(path)
    journal.clear()

    registry = TenantRegistry(make_base(), journal=journal)
    registry.learn(
        "alice",
        {"audio": AUDIO.encode(d.tone(500.0)), "image": IMAGE.encode(d.solid(1, 0, 1))},
        "magenta",
    )

    print(f"before restart: {registry.private_memory_count('alice')} private memory")

    restored = TenantRegistry(make_base(), journal=TenantJournal(path))
    restored.journal.replay(restored)

    print(f"after restart:  {restored.private_memory_count('alice')} private memory")
    print(f"alice recall:   {restored.recall_accuracy('alice'):.2f}")


if __name__ == "__main__":
    main()
