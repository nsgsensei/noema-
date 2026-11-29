import copy

from demo_concepts import WORLD, FRAME, SAMPLE_RATE, solid, tone
from noema.core.encoders import AudioEncoder, EncodedSignal, ImageEncoder
from noema.core.network import build_network, learn_experience, recall_accuracy
from noema.core.nightly import EventQueue, ExperienceEvent, NightlyLoop

AUDIO = AudioEncoder(SAMPLE_RATE, FRAME, 32)
IMAGE = ImageEncoder(8, 8)


def event(tenant, label, freq, picture):
    return ExperienceEvent(
        tenant,
        {"audio": AUDIO.encode(tone(freq)), "image": IMAGE.encode(picture)},
        label,
    )


def make_base():
    network = build_network(competition=True)

    for name, freq, picture in WORLD:
        learn_experience(
            network,
            {"audio": AUDIO.encode(tone(freq)), "image": IMAGE.encode(picture)},
            name,
        )

    return network


def show(report):
    print(f"Tenant {report.tenant_id}: received {report.received}, "
          f"accepted {report.accepted}, quarantined {report.quarantined}, "
          f"rejected as malformed {len(report.rejected)}")

    for label, reason in report.rejected:
        print(f"  malformed: {label} ({reason})")

    for label, reasons in report.event_reasons:
        print(f"  held back: {label} -> {'; '.join(reasons)}")


def main():
    base = make_base()
    queue = EventQueue()
    loop = NightlyLoop(queue, factory=lambda: copy.deepcopy(base))

    queue.put(event("alice", "500 Hz + magenta", 500.0, solid(1, 0, 1)))
    queue.put(event("alice", "300 Hz + blue (conflicts with red)", 300.0, solid(0, 0, 1)))
    queue.put(event("alice", "12000 Hz + cyan", 12000.0, solid(0, 1, 1)))
    queue.put(ExperienceEvent("alice", {"audio": EncodedSignal(bands={})}, "empty audio"))
    queue.put(event("bob", "4500 Hz + purple", 4500.0, solid(0.5, 0, 1)))

    print("NIGHT 1")
    for report in loop.run_all().values():
        show(report)

    print()
    for tenant in ("alice", "bob"):
        network = loop.networks[tenant]
        print(f"{tenant}: {len(network.truth)} memories, "
              f"recall {recall_accuracy(network):.2f}")

    print()
    print(f"Held for review: "
          f"{[(t, e.label) for t, items in loop.quarantine.items() for e, _ in items]}")
    print(f"Alice never saw Bob's memory: "
          f"{'4500 Hz + purple' not in [m[0] for m in loop.networks['alice'].truth]}")


if __name__ == "__main__":
    main()
