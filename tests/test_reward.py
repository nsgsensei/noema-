from noema.core.store import NeuronStore, SynapseStore
from noema.core.reward import ActionSelector, RewardLearner


def test_action_selector_picks_highest_score():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1)
    neurons.add(2)
    neurons.add(3)

    synapses.add(source=1, target=2, weight=1.0, direction=0)
    synapses.add(source=1, target=3, weight=0.2, direction=0)

    selector = ActionSelector(synapses, action_ids=[2, 3], epsilon=0.0)
    chosen = selector.select([1])

    assert chosen == 2


def test_positive_reward_strengthens_action_link():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1)
    neurons.add(2)

    synapses.add(source=1, target=2, weight=0.5, direction=0)

    learner = RewardLearner(synapses, rate=0.1)
    before = float(synapses.weight[0])

    updated = learner.reinforce([1], action_id=2, reward=1.0)
    after = float(synapses.weight[0])

    assert updated == 1
    assert after > before


def test_negative_reward_weakens_action_link():
    neurons = NeuronStore()
    synapses = SynapseStore()

    neurons.add(1)
    neurons.add(2)

    synapses.add(source=1, target=2, weight=0.5, direction=0)

    learner = RewardLearner(synapses, rate=0.1)
    before = float(synapses.weight[0])

    updated = learner.reinforce([1], action_id=2, reward=-1.0)
    after = float(synapses.weight[0])

    assert updated == 1
    assert after < before


if __name__ == "__main__":
    test_action_selector_picks_highest_score()
    test_positive_reward_strengthens_action_link()
    test_negative_reward_weakens_action_link()
    print("Reward tests passed")
