from noema.core.maintenance import Maintenance
from noema.core.regions import RegionManager
from noema.core.replay import ReplayBuffer, Consolidator
from noema.core.runtime import Runtime
from noema.core.sleep import SleepCycle, SlowMemory
from noema.core.store import NeuronStore, SynapseStore
from noema.core.structure import StructuralPlasticity


def make_small():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1, bias=0.0, threshold=1.0)
    neurons.add(2, bias=0.0, threshold=1.0)
    neurons.add(3, bias=0.0, threshold=1.0)

    synapses.add(source=1, target=2, weight=0.5, direction=0)
    synapses.add(source=1, target=3, weight=0.001, direction=0)

    runtime = Runtime(neurons, synapses)
    fast_memory = ReplayBuffer()
    fast_memory.store([1, 2])

    return neurons, synapses, runtime, fast_memory


def test_sleep_cycle_replays_and_consolidates():
    neurons, synapses, runtime, fast_memory = make_small()

    consolidator = Consolidator(runtime, fast_memory, steps=2)
    slow_memory = SlowMemory()

    sleep = SleepCycle(
        runtime=runtime,
        fast_memory=fast_memory,
        consolidator=consolidator,
        slow_memory=slow_memory,
        prune_threshold=0.01,
    )

    before = float(synapses.weight[0])
    result = sleep.run(cycles=1)
    after = float(synapses.weight[0])

    assert result["replayed"] == 1
    assert result["consolidated"] == 1
    assert result["pruned"] == 1
    assert "maintenance" not in result

    assert after > before
    assert float(synapses.weight[1]) == 0.0
    assert len(slow_memory) == 1


def test_slow_memory_does_not_store_the_same_pattern_twice():
    neurons, synapses, runtime, fast_memory = make_small()

    sleep = SleepCycle(
        runtime,
        fast_memory,
        Consolidator(runtime, fast_memory, steps=2),
    )

    sleep.run()
    result = sleep.run()

    assert result["consolidated"] == 1

    memory = SlowMemory()
    assert memory.store([1, 2]) is True
    assert memory.store([1, 2]) is False
    assert len(memory) == 1


def test_sleep_runs_maintenance_when_given_one():
    neurons, synapses, runtime, fast_memory = make_small()

    sleep = SleepCycle(
        runtime,
        fast_memory,
        Consolidator(runtime, fast_memory, steps=2),
        maintenance=Maintenance(runtime),
    )

    result = sleep.run()

    assert set(result["maintenance"]) == {
        "graduated", "pruned", "merged",
        "neurons_removed", "synapses_removed",
    }


def test_sleep_prunes_idle_probationary_neurons():
    neurons, synapses, runtime, fast_memory = make_small()

    neurons.surprise[0] = 1.0
    neurons.energy[0] = 10.0

    runtime.structure = StructuralPlasticity(neurons, synapses)
    child = runtime.structure.maybe_reproduce(1, t=0)

    assert child is not None

    runtime.t = 50

    sleep = SleepCycle(
        runtime,
        fast_memory,
        Consolidator(runtime, fast_memory, steps=2),
        maintenance=Maintenance(runtime, probation_ticks=5, min_fires=3),
        cooldown_ticks=10,
    )

    result = sleep.run()

    assert result["maintenance"]["pruned"] == 1
    assert not neurons.contains(child)


def test_sleep_leaves_the_network_settled_and_quiet():
    neurons, synapses, runtime, fast_memory = make_small()

    sleep = SleepCycle(
        runtime,
        fast_memory,
        Consolidator(runtime, fast_memory, steps=2),
        cooldown_ticks=15,
    )

    start = runtime.t
    sleep.run()

    assert runtime.t >= start + 15
    assert all(int(neurons.settled[i]) == runtime.t for i in range(neurons.size))
    assert runtime.tick() == []


def test_cooldown_releases_the_competition_lock():
    neurons = NeuronStore()
    synapses = SynapseStore()
    regions = RegionManager(neurons)

    neurons.add(1, bias=0.0, threshold=1.0)
    neurons.add(2, bias=0.0, threshold=1.0)

    rid = regions.create_region("c", max_winners=1, hold_ticks=8)
    regions.assign(1, rid)
    regions.assign(2, rid)
    regions.wake(rid, 1.0)

    runtime = Runtime(neurons, synapses, regions=regions)
    buffer = ReplayBuffer()
    buffer.store([1])

    sleep = SleepCycle(
        runtime,
        buffer,
        Consolidator(runtime, buffer, steps=2),
        cooldown_ticks=20,
    )

    sleep.run()

    assert regions.regions[rid].locked_until <= runtime.t

    runtime.stimulate(2, 2.0)
    assert runtime.tick() == [2]


if __name__ == "__main__":
    test_sleep_cycle_replays_and_consolidates()
    test_slow_memory_does_not_store_the_same_pattern_twice()
    test_sleep_runs_maintenance_when_given_one()
    test_sleep_prunes_idle_probationary_neurons()
    test_sleep_leaves_the_network_settled_and_quiet()
    test_cooldown_releases_the_competition_lock()
    print("Sleep tests passed")
