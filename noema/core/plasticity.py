import numpy as np

from .store import SynapseStore

MIN_ELIGIBILITY = 1e-6


class Plasticity:
    """Local learning with lazily decayed eligibility traces.

    Each synapse stores its eligibility and the tick it was last settled.
    The current value is eligibility * decay ** (t - settled), computed
    only when the synapse is touched, so idle synapses cost nothing.
    """

    def __init__(
        self,
        synapses: SynapseStore,
        rate: float = 0.01,
        eligibility_decay: float = 0.95,
    ):
        if not (0.0 < eligibility_decay < 1.0):
            raise ValueError("eligibility_decay must be between 0 and 1")

        self.synapses = synapses
        self.rate = rate
        self.eligibility_decay = eligibility_decay

    def effective_eligibility(self, si: int, t: int) -> float:
        dt = max(0, t - int(self.synapses.settled[si]))
        return float(self.synapses.eligibility[si]) * (
            self.eligibility_decay ** dt
        )

    def on_source_spike(self, source_id: int, t: int) -> None:
        for si in self.synapses.outgoing_for(source_id):
            current = self.effective_eligibility(si, t)
            self.synapses.eligibility[si] = min(1.0, current + 1.0)
            self.synapses.settled[si] = t

    def on_target_spike(self, target_id: int, gate: float, t: int) -> None:
        for si in self.synapses.incoming_for(target_id):
            eligibility = self.effective_eligibility(si, t)
            if eligibility < MIN_ELIGIBILITY:
                continue

            consolidated = bool(int(self.synapses.flags[si]) & 1)
            local_rate = self.rate * (0.1 if consolidated else 1.0)

            delta = local_rate * gate * eligibility
            new_weight = float(self.synapses.weight[si]) + delta
            self.synapses.weight[si] = max(-2.0, min(2.0, new_weight))

            self.synapses.usage[si] += 1
            if self.synapses.usage[si] > 100:
                self.synapses.flags[si] = int(self.synapses.flags[si]) | 1

    def settle_all(self, t: int) -> None:
        n = self.synapses.size
        if n == 0:
            return

        dt = np.maximum(0, t - self.synapses.settled[:n]).astype(np.float64)
        factor = self.eligibility_decay ** dt

        self.synapses.eligibility[:n] = (
            self.synapses.eligibility[:n].astype(np.float64) * factor
        )
        self.synapses.settled[:n] = np.maximum(self.synapses.settled[:n], t)
