from noema.core.encoders import EncodedSignal
from noema.core.experience import Experience
from noema.core.concepts import ConceptBinder
from noema.core.regions import RegionManager
from noema.core.sensors import SensorMapper
from noema.core.shard import Shard
from noema.core.store import NeuronStore, SynapseStore
from noema.core.structure import StructuralPlasticity
from noema.core.wiring import Wiring


def test_new_id_starts_at_one_and_counts_up():
    store = NeuronStore()

    assert store.new_id() == 1
    assert store.new_id() == 2
    assert store.new_id() == 3


def test_new_id_continues_after_an_explicit_add():
    store = NeuronStore()
    store.add(500)

    assert store.new_id() == 501


def test_new_id_respects_block_start():
    store = NeuronStore(id_start=1000, id_end=2000)

    assert store.new_id() == 1000
    assert store.new_id() == 1001


def test_new_id_raises_when_block_is_exhausted():
    store = NeuronStore(id_start=10, id_end=13)

    assert [store.new_id() for _ in range(3)] == [10, 11, 12]

    try:
        store.new_id()
        assert False
    except OverflowError:
        pass


def test_new_id_skips_ids_already_in_use():
    store = NeuronStore()
    store.add(1)
    store._next_id = 1

    assert store.new_id() == 2


def test_new_id_does_not_scan_the_ids_array():
    store = NeuronStore()
    store.add(5)

    store.ids[0] = 2**63

    assert store.new_id() == 6


def test_add_outside_the_block_is_rejected():
    store = NeuronStore(id_start=100, id_end=200)

    for bad in (99, 200, 5000):
        try:
            store.add(bad)
            assert False
        except ValueError:
            pass

    store.add(150)
    assert store.contains(150)


def test_invalid_block_is_rejected():
    for start, end in ((5, 5), (10, 5), (-1, 10), (0, 2**64 + 1)):
        try:
            NeuronStore(id_start=start, id_end=end)
            assert False
        except ValueError:
            pass


def test_reproduction_uses_ids_from_the_block():
    neurons = NeuronStore(id_start=100, id_end=200)
    synapses = SynapseStore()

    parent = neurons.new_id()
    other = neurons.new_id()
    neurons.add(parent, bias=0.0, threshold=1.0)
    neurons.add(other, bias=0.0, threshold=1.0)
    synapses.add(source=parent, target=other, weight=0.5)

    neurons.surprise[0] = 1.0
    neurons.energy[0] = 10.0

    child = StructuralPlasticity(neurons, synapses).maybe_reproduce(parent)

    assert child is not None
    assert 100 <= child < 200
    assert child not in (parent, other)


def test_sensors_and_concepts_stay_inside_the_shard_block():
    shard = Shard("shard-a", 1000, 2000)
    regions = RegionManager(shard.neurons)
    sensory = regions.create_region("sensory")
    concept = regions.create_region("concept")

    mapper = SensorMapper(shard.runtime, regions, sensory, neurons_per_band=4)
    binder = ConceptBinder(
        shard.runtime, regions, mapper, Wiring(shard.neurons, shard.synapses), concept
    )

    audio = EncodedSignal(bands={("audio", 0, 0): 1.0, ("audio", 1, 0): 0.5})
    image = EncodedSignal(bands={("lum", 0, 0): 1.0})

    concept_id = binder.bind(Experience(channels={"audio": audio, "image": image}))

    all_ids = [int(i) for i in shard.neurons.ids[:shard.neurons.size]]

    assert len(all_ids) == len(set(all_ids))
    assert all(1000 <= nid < 2000 for nid in all_ids)
    assert concept_id in all_ids
    assert shard.neurons.size == 3 * 4 + 1


if __name__ == "__main__":
    test_new_id_starts_at_one_and_counts_up()
    test_new_id_continues_after_an_explicit_add()
    test_new_id_respects_block_start()
    test_new_id_raises_when_block_is_exhausted()
    test_new_id_skips_ids_already_in_use()
    test_new_id_does_not_scan_the_ids_array()
    test_add_outside_the_block_is_rejected()
    test_invalid_block_is_rejected()
    test_reproduction_uses_ids_from_the_block()
    test_sensors_and_concepts_stay_inside_the_shard_block()
    print("ID block tests passed")
