from dataclasses import dataclass, field
from typing import Dict, List, Optional
import heapq
import itertools


@dataclass
class Request:
    priority: int
    neuron_id: int
    value: float = 1.0
    steps: int = 1


class RequestQueue:
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self._heap = []
        self._counter = itertools.count()

    def put(self, request: Request) -> None:
        if len(self._heap) >= self.max_size:
            raise OverflowError("request queue is full")

        heapq.heappush(
            self._heap,
            (request.priority, next(self._counter), request),
        )

    def get(self) -> Optional[Request]:
        if not self._heap:
            return None
        return heapq.heappop(self._heap)[2]

    def qsize(self) -> int:
        return len(self._heap)


class Worker:
    def __init__(self, worker_id: str, manager):
        self.worker_id = worker_id
        self.manager = manager

    def process(self, request: Request) -> List[Dict[str, list]]:
        self.manager.stimulate(request.neuron_id, request.value)

        results = []
        for _ in range(request.steps):
            results.append(self.manager.tick())

        return results


class ServingLayer:
    def __init__(
        self,
        manager,
        max_queue: int = 1000,
        workers: int = 1,
    ):
        self.manager = manager
        self.queue = RequestQueue(max_size=max_queue)
        self.workers = [
            Worker(f"worker-{i}", manager)
            for i in range(max(1, workers))
        ]
        self._next_worker = 0

    def submit(self, request: Request) -> None:
        self.queue.put(request)

    def process_next(self) -> Optional[List[Dict[str, list]]]:
        request = self.queue.get()
        if request is None:
            return None

        worker = self.workers[self._next_worker % len(self.workers)]
        self._next_worker += 1

        return worker.process(request)

    def autoscale(self, target_queue_size: int = 10) -> int:
        added = 0

        while self.queue.qsize() > target_queue_size:
            worker_id = f"worker-{len(self.workers)}"
            self.workers.append(Worker(worker_id, self.manager))
            added += 1

            if added >= 32:
                break

        return added
