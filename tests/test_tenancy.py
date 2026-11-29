from noema.core.tenancy import (
    TenantRegistry,
    LearningQueue,
    LearningEvent,
    LearningConsolidator,
)


def test_tenants_have_isolated_memory():
    registry = TenantRegistry()

    alice = registry.create("alice")
    bob = registry.create("bob")

    alice.memory.hold(1, strength=1.0)

    assert alice.memory.active() == [1]
    assert bob.memory.active() == []


def test_learning_queue_drains_in_batches():
    queue = LearningQueue(max_size=10)

    for i in range(5):
        queue.put(
            LearningEvent(
                tenant_id="alice",
                active_ids=[i],
            )
        )

    batch = queue.drain(batch_size=3)

    assert len(batch) == 3
    assert queue.qsize() == 2


def test_consolidator_writes_to_private_memory():
    registry = TenantRegistry()
    registry.create("alice")

    queue = LearningQueue()
    queue.put(
        LearningEvent(
            tenant_id="alice",
            active_ids=[1, 2],
        )
    )

    consolidator = LearningConsolidator(registry, queue)
    processed = consolidator.process()

    alice = registry.get("alice")

    assert processed == 1
    assert alice.memory.active() == [1, 2]
    assert len(alice.replay) == 1


if __name__ == "__main__":
    test_tenants_have_isolated_memory()
    test_learning_queue_drains_in_batches()
    test_consolidator_writes_to_private_memory()
    print("Tenancy tests passed")
