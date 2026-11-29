from noema.core.store import NeuronStore, SynapseStore
from noema.core.regions import RegionManager
from noema.core.runtime import Runtime


def make(max_winners, hold_ticks):
    neurons = NeuronStore()
    synapses = SynapseStore()
    for nid in (1, 2, 3):
        neurons.add(nid, bias=0.0, threshold=1.0)

    regions = RegionManager(neurons)
    rid = regions.create_region(
        "competitive",
        gate_threshold=0.5,
        max_winners=max_winners,
        hold_ticks=hold_ticks,
    )
    for nid in (1, 2, 3):
        regions.assign(nid, rid)
    regions.wake(rid, 1.0)

    runtime = Runtime(neurons, synapses, regions=regions)
    return runtime


def test_strongest_input_wins():
    runtime = make(max_winners=1, hold_ticks=0)

    runtime.stimulate(1, 1.2)
    runtime.stimulate(2, 2.0)
    runtime.stimulate(3, 1.5)

    assert runtime.tick() == [2]


def test_k_winners():
    runtime = make(max_winners=2, hold_ticks=0)

    runtime.stimulate(1, 1.2)
    runtime.stimulate(2, 2.0)
    runtime.stimulate(3, 1.5)

    assert sorted(runtime.tick()) == [2, 3]


def test_no_limit_means_everyone_fires():
    runtime = make(max_winners=0, hold_ticks=0)

    runtime.stimulate(1, 1.2)
    runtime.stimulate(2, 2.0)
    runtime.stimulate(3, 1.5)

    assert sorted(runtime.tick()) == [1, 2, 3]


def test_lock_blocks_losers_until_it_expires():
    runtime = make(max_winners=1, hold_ticks=3)

    runtime.stimulate(2, 2.0)
    assert runtime.tick() == [2]

    runtime.stimulate(1, 2.0)
    assert runtime.tick() == []

    runtime.tick()
    runtime.tick()

    runtime.stimulate(1, 2.0)
    assert runtime.tick() == [1]


if __name__ == "__main__":
    test_strongest_input_wins()
    test_k_winners()
    test_no_limit_means_everyone_fires()
    test_lock_blocks_losers_until_it_expires()
    print("Competition tests passed")
