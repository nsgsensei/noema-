from noema.core.store import NeuronStore, SynapseStore


def test_neuron_store_adds_and_indexes():
    store = NeuronStore(capacity=2)

    i0 = store.add(1001, bias=0.5, threshold=1.0)
    i1 = store.add(1002, bias=0.0, threshold=1.0)

    assert i0 == 0
    assert i1 == 1
    assert store.size == 2
    assert store.index_of(1001) == 0
    assert store.contains(1002) is True


def test_neuron_store_grows():
    store = NeuronStore(capacity=1)
    store.add(1)
    store.add(2)

    assert store.size == 2
    assert store.capacity == 2
    assert store.ids[1] == 2


def test_neuron_store_growth_keeps_settled_and_last_spike():
    store = NeuronStore(capacity=1)
    store.add(1)

    store.settled[0] = 42
    store.last_spike[0] = 7

    store.add(2)

    assert int(store.settled[0]) == 42
    assert int(store.last_spike[0]) == 7
    assert int(store.settled[1]) == 0
    assert int(store.last_spike[1]) == -1


def test_neuron_store_rejects_duplicates_and_bad_ids():
    store = NeuronStore()
    store.add(5)

    for bad in (5, -1, 2**64):
        try:
            store.add(bad)
            assert False
        except ValueError:
            pass


def test_synapse_store_tracks_outgoing_and_incoming():
    synapses = SynapseStore(capacity=2)

    s0 = synapses.add(source=10, target=20, weight=0.7)
    s1 = synapses.add(source=10, target=30, weight=0.3)

    assert s0 == 0
    assert s1 == 1
    assert synapses.outgoing_for(10) == [0, 1]
    assert synapses.outgoing_for(99) == []
    assert synapses.incoming_for(20) == [0]
    assert synapses.incoming_for(30) == [1]


def test_synapse_store_grows():
    synapses = SynapseStore(capacity=1)
    synapses.add(1, 2, weight=0.25)
    synapses.add(2, 3, weight=0.75)

    assert synapses.size == 2
    assert synapses.capacity == 2
    assert abs(float(synapses.weight[1]) - 0.75) < 1e-6


def test_synapse_store_growth_keeps_eligibility_and_settled():
    synapses = SynapseStore(capacity=1)
    synapses.add(1, 2)

    synapses.eligibility[0] = 0.5
    synapses.settled[0] = 9

    synapses.add(2, 3)

    assert abs(float(synapses.eligibility[0]) - 0.5) < 1e-6
    assert int(synapses.settled[0]) == 9
    assert int(synapses.settled[1]) == 0


if __name__ == "__main__":
    test_neuron_store_adds_and_indexes()
    test_neuron_store_grows()
    test_neuron_store_growth_keeps_settled_and_last_spike()
    test_neuron_store_rejects_duplicates_and_bad_ids()
    test_synapse_store_tracks_outgoing_and_incoming()
    test_synapse_store_grows()
    test_synapse_store_growth_keeps_eligibility_and_settled()
    print("Store tests passed")
