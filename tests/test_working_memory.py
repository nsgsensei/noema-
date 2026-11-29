from noema.core.working_memory import Goal, GoalStack, WorkingMemory


def test_goal_stack_push_pop_peek():
    stack = GoalStack(max_depth=3)

    first = Goal(1, "find food")
    second = Goal(2, "avoid danger")

    stack.push(first)
    stack.push(second)

    assert stack.depth() == 2
    assert stack.peek().goal_id == 2
    assert stack.contains(1) is True

    popped = stack.pop()
    assert popped.goal_id == 2
    assert stack.peek().goal_id == 1


def test_goal_stack_rejects_duplicate_and_overflow():
    stack = GoalStack(max_depth=1)
    stack.push(Goal(1, "first"))

    try:
        stack.push(Goal(1, "duplicate"))
        assert False
    except ValueError:
        pass

    try:
        stack.push(Goal(2, "overflow"))
        assert False
    except OverflowError:
        pass


def test_working_memory_holds_and_decays():
    memory = WorkingMemory(decay=0.5)

    memory.hold(10, strength=1.0)
    assert memory.active() == [10]

    memory.decay()
    assert memory.active(threshold=0.6) == []

    memory.release(10)
    assert memory.active() == []


if __name__ == "__main__":
    test_goal_stack_push_pop_peek()
    test_goal_stack_rejects_duplicate_and_overflow()
    test_working_memory_holds_and_decays()
    print("Working memory tests passed")
