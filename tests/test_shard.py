from noema.core.shard import Shard, ShardManager


def test_cross_shard_signal_reaches_target():
    manager = ShardManager()

    shard_a = Shard("shard-a", 1, 100)
    shard_b = Shard("shard-b", 101, 200)

    manager.register(shard_a)
    manager.register(shard_b)

    manager.add_neuron(1, bias=0.0, threshold=1.0)
    manager.add_neuron(101, bias=0.0, threshold=1.0)

    manager.connect(source=1, target=101, weight=1.0, direction=0)

    manager.stimulate(1, value=1.0)

    first = manager.tick()
    assert first["shard-a"] == [1]
    assert first["shard-b"] == []

    second = manager.tick()
    assert second["shard-a"] == []
    assert second["shard-b"] == [101]


def test_neuron_belongs_to_exactly_one_shard():
    manager = ShardManager()

    shard_a = Shard("shard-a", 1, 100)
    shard_b = Shard("shard-b", 101, 200)

    manager.register(shard_a)
    manager.register(shard_b)

    assert manager.shard_for(50).shard_id == "shard-a"
    assert manager.shard_for(150).shard_id == "shard-b"


def test_create_shard_reserves_disjoint_blocks():
    manager = ShardManager()

    a = manager.create_shard("shard-a", size=100)
    b = manager.create_shard("shard-b", size=50)

    assert a.id_start == 1
    assert a.id_end == 101
    assert b.id_start == 101
    assert b.id_end == 151

    assert manager.shard_for(100).shard_id == "shard-a"
    assert manager.shard_for(101).shard_id == "shard-b"


def test_create_shard_ids_stay_inside_the_block():
    manager = ShardManager()

    a = manager.create_shard("shard-a", size=10)
    b = manager.create_shard("shard-b", size=10)

    a_ids = [a.neurons.new_id() for _ in range(10)]
    b_ids = [b.neurons.new_id() for _ in range(10)]

    assert all(a.owns(nid) for nid in a_ids)
    assert all(b.owns(nid) for nid in b_ids)
    assert not set(a_ids) & set(b_ids)

    try:
        a.neurons.new_id()
        assert False
    except OverflowError:
        pass


def test_create_shard_rejects_duplicates_and_bad_sizes():
    manager = ShardManager()
    manager.create_shard("shard-a", size=10)

    for shard_id, size in (("shard-a", 10), ("shard-b", 0)):
        try:
            manager.create_shard(shard_id, size=size)
            assert False
        except ValueError:
            pass


def test_shard_rejects_neurons_it_does_not_own():
    manager = ShardManager()
    manager.create_shard("shard-a", size=10)

    shard = manager.shards["shard-a"]

    try:
        shard.neurons.add(500)
        assert False
    except ValueError:
        pass


if __name__ == "__main__":
    test_cross_shard_signal_reaches_target()
    test_neuron_belongs_to_exactly_one_shard()
    test_create_shard_reserves_disjoint_blocks()
    test_create_shard_ids_stay_inside_the_block()
    test_create_shard_rejects_duplicates_and_bad_sizes()
    test_shard_rejects_neurons_it_does_not_own()
    print("Shard tests passed")
