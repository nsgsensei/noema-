import os
import tempfile

from noema.core.shard import Shard
from noema.core.checkpoint import Checkpoint


def test_checkpoint_round_trip():
    shard = Shard("shard-a", 1, 100)

    shard.neurons.add(1, bias=0.5, threshold=1.0)
    shard.neurons.add(2, bias=0.0, threshold=1.0)

    shard.synapses.add(
        source=1,
        target=2,
        weight=0.7,
        direction=0,
    )

    shard.runtime.t = 5

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "checkpoint.npz")

        Checkpoint.save(shard, path)

        restored = Shard("shard-a", 1, 100)
        Checkpoint.load(restored, path)

        assert restored.neurons.size == 2
        assert restored.synapses.size == 1
        assert restored.runtime.t == 5

        assert restored.neurons.contains(1)
        assert restored.neurons.contains(2)

        assert restored.synapses.outgoing_for(1) == [0]
        assert restored.synapses.incoming_for(2) == [0]

        assert abs(float(restored.synapses.weight[0]) - 0.7) < 1e-6


def test_checkpoint_settles_lazy_neuron_state_before_saving():
    shard = Shard("shard-a", 1, 100)

    shard.neurons.add(1, bias=0.0, threshold=1.0)
    shard.neurons.threshold[0] = 1.5
    shard.neurons.energy[0] = 4.0

    shard.runtime.t = 100

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "checkpoint.npz")

        Checkpoint.save(shard, path)

        restored = Shard("shard-a", 1, 100)
        Checkpoint.load(restored, path)

        assert float(restored.neurons.threshold[0]) < 1.1
        assert float(restored.neurons.energy[0]) < 4.0
        assert int(restored.neurons.settled[0]) == 100
        assert restored.runtime.t == 100


def test_checkpoint_settles_lazy_synapse_state_before_saving():
    shard = Shard("shard-a", 1, 100)

    shard.neurons.add(1)
    shard.neurons.add(2)
    shard.synapses.add(source=1, target=2, weight=0.5)

    shard.synapses.eligibility[0] = 1.0
    shard.runtime.t = 20

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "checkpoint.npz")

        Checkpoint.save(shard, path)

        restored = Shard("shard-a", 1, 100)
        Checkpoint.load(restored, path)

        assert abs(float(restored.synapses.eligibility[0]) - 0.95 ** 20) < 1e-5
        assert int(restored.synapses.settled[0]) == 20


def test_checkpoint_preserves_id_block_and_counter():
    shard = Shard("shard-a", 1000, 1010)

    created = [shard.neurons.new_id() for _ in range(3)]
    for nid in created:
        shard.neurons.add(nid)

    assert created == [1000, 1001, 1002]

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "checkpoint.npz")

        Checkpoint.save(shard, path)

        restored = Shard("shard-a", 1000, 1010)
        Checkpoint.load(restored, path)

        assert restored.neurons.id_start == 1000
        assert restored.neurons.id_end == 1010
        assert restored.neurons.new_id() == 1003

        for _ in range(6):
            restored.neurons.add(restored.neurons.new_id())

        try:
            restored.neurons.new_id()
            assert False
        except OverflowError:
            pass


def test_checkpoint_preserves_probation_and_tombstones():
    shard = Shard("shard-a", 1, 100)

    for nid in (1, 2, 3):
        shard.neurons.add(nid)

    shard.synapses.add(source=1, target=2, weight=0.5)
    dead = shard.synapses.add(source=1, target=3, weight=0.5)

    shard.neurons.mark_probation(2, t=7)
    shard.neurons.remove(3)
    shard.synapses.kill(dead)

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "checkpoint.npz")

        Checkpoint.save(shard, path)

        restored = Shard("shard-a", 1, 100)
        Checkpoint.load(restored, path)

        assert restored.neurons.contains(1)
        assert restored.neurons.contains(2)
        assert not restored.neurons.contains(3)

        assert restored.neurons.probation == {2}
        assert int(restored.neurons.born[restored.neurons.index_of(2)]) == 7

        assert len(restored.synapses.outgoing_for(1)) == 1
        assert restored.synapses.incoming_for(3) == []
        assert restored.neurons.new_id() == 4


if __name__ == "__main__":
    test_checkpoint_round_trip()
    test_checkpoint_settles_lazy_neuron_state_before_saving()
    test_checkpoint_settles_lazy_synapse_state_before_saving()
    test_checkpoint_preserves_id_block_and_counter()
    test_checkpoint_preserves_probation_and_tombstones()
    print("Checkpoint tests passed")
