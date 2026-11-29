from noema.core.shard import Shard, ShardManager
from noema.core.serving import Request, RequestQueue, ServingLayer


def make_manager():
    manager = ShardManager()

    shard = Shard("shard-a", 1, 100)
    manager.register(shard)

    manager.add_neuron(1, bias=2.0, threshold=1.0)

    return manager


def test_request_queue_orders_by_priority():
    queue = RequestQueue()

    low = Request(priority=10, neuron_id=1)
    high = Request(priority=1, neuron_id=2)

    queue.put(low)
    queue.put(high)

    assert queue.get().neuron_id == 2
    assert queue.get().neuron_id == 1


def test_worker_processes_request():
    manager = make_manager()
    serving = ServingLayer(manager, workers=1)

    serving.submit(Request(priority=1, neuron_id=1, value=1.0, steps=1))
    result = serving.process_next()

    assert result is not None
    assert result[0]["shard-a"] == [1]


def test_autoscale_adds_workers():
    manager = make_manager()
    serving = ServingLayer(manager, max_queue=100, workers=1)

    for i in range(20):
        serving.submit(Request(priority=1, neuron_id=1))

    added = serving.autoscale(target_queue_size=5)

    assert added > 0
    assert len(serving.workers) > 1


if __name__ == "__main__":
    test_request_queue_orders_by_priority()
    test_worker_processes_request()
    test_autoscale_adds_workers()
    print("Serving tests passed")
