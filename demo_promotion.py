from demo_concepts import learn, recall_all
from noema.core.maintenance import Maintenance
from noema.core.promotion import ShadowPromotion
from noema.core.replay import ReplayBuffer, Consolidator, concept_patterns
from noema.core.scorecard import Scorecard
from noema.core.sleep import SleepCycle


def accuracy(system):
    runtime, mapper, binder, truth = system
    results = recall_all(runtime, mapper, truth)
    return sum(1 for _, _, ok in results if ok) / len(results)


def make_scorecard(system):
    card = Scorecard()
    card.register("recall", lambda: accuracy(system), threshold=1.0)
    return card


def sleep_training(cycles):
    def train(system):
        runtime, mapper, binder, truth = system

        buffer = ReplayBuffer()
        for pattern in concept_patterns(runtime.synapses, binder.concepts):
            buffer.store(pattern)

        SleepCycle(
            runtime,
            buffer,
            Consolidator(runtime, buffer),
            maintenance=Maintenance(runtime),
        ).run(cycles)

    return train


def sabotage(system):
    runtime, mapper, binder, truth = system
    concept = binder.concepts[0]

    for si in list(runtime.synapses.outgoing_for(concept)):
        runtime.synapses.weight[si] = 0.05
    for si in list(runtime.synapses.incoming_for(concept)):
        runtime.synapses.weight[si] = 0.05


def first_concept_weight(system):
    runtime, mapper, binder, truth = system
    si = runtime.synapses.outgoing_for(binder.concepts[0])[0]
    return float(runtime.synapses.weight[si])


def report(label, result):
    verdict = "PROMOTED" if result.promoted else "REJECTED"
    after = result.candidate["results"]["recall"]["score"] if result.candidate else None
    print(f"{label}: {verdict}")
    print(f"  recall before: {result.baseline['results']['recall']['score']:.2f}")
    if after is not None:
        print(f"  recall in shadow: {after:.2f}")
    for reason in result.reasons:
        print(f"  reason: {reason}")


def main():
    live = learn(competition=True)
    print(f"live link weight at the start: {first_concept_weight(live):.3f}")
    print()

    for night in (1, 2, 3):
        result = ShadowPromotion(sleep_training(5), make_scorecard).run(live)
        report(f"Night {night} (sleep)", result)
        live = result.system
        print(f"  live link weight now: {first_concept_weight(live):.3f}")
        print()

    result = ShadowPromotion(sabotage, make_scorecard).run(live)
    report("Night 4 (sabotaged training)", result)
    print(f"  live link weight still: {first_concept_weight(live):.3f}")
    print(f"  live recall afterwards: {accuracy(live):.2f}")


if __name__ == "__main__":
    main()
