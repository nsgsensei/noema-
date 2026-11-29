from noema.core.shard import Shard
from noema.core.control import GoldenMemories, ShadowTrainer


def test_golden_memory_retention():
    golden = GoldenMemories()
    golden.add([1, 2])

    assert golden.retention([1, 2]) == 1.0
    assert golden.retention([1]) == 0.5
    assert golden.retention([3]) == 0.0


def test_shadow_training_promotes_improvement():
    shard = Shard("shard-a", 1, 100)
    shard.neurons.add(1, bias=2.0, threshold=1.0)

    def train(shadow):
        shadow.neurons.add(2, bias=0.0, threshold=1.0)

    def score(candidate):
        return float(candidate.neurons.size)

    trainer = ShadowTrainer(
        shard=shard,
        train_fn=train,
        score_fn=score,
        min_improvement=0.0,
    )

    result = trainer.run()

    assert result["baseline"] == 1.0
    assert result["candidate"] == 2.0
    assert result["promoted"] is True
    assert shard.neurons.size == 2


def test_shadow_training_rejects_regression():
    shard = Shard("shard-a", 1, 100)
    shard.neurons.add(1, bias=2.0, threshold=1.0)

    def train(shadow):
        pass

    def score(candidate):
        return 1.0 if candidate.neurons.size == 1 else 0.0

    trainer = ShadowTrainer(
        shard=shard,
        train_fn=train,
        score_fn=score,
        min_improvement=0.0,
    )

    result = trainer.run()

    assert result["promoted"] is True
    assert shard.neurons.size == 1


if __name__ == "__main__":
    test_golden_memory_retention()
    test_shadow_training_promotes_improvement()
    test_shadow_training_rejects_regression()
    print("Control tests passed")
