import numpy as np

from .store import NeuronStore


class Homeostasis:
    """Threshold relaxation and activity decay, applied lazily.

    A neuron is only brought up to date when it is touched. The closed-form
    catch-up gives the same result as running the per-tick update for every
    tick it was idle, so idle neurons cost nothing.
    """

    def __init__(
        self,
        neurons: NeuronStore,
        target_activity: float = 0.1,
        strength: float = 0.001,
        relax: float = 0.97,
        energy_decay: float = 0.99,
    ):
        if not (0.0 < relax < 1.0):
            raise ValueError("relax must be between 0 and 1")
        if abs(relax - energy_decay) < 1e-9:
            raise ValueError("relax and energy_decay must differ")

        self.neurons = neurons
        self.target_activity = target_activity
        self.strength = strength
        self.relax = relax
        self.energy_decay = energy_decay

    def _advance(self, sl: slice, t: int) -> None:
        n = self.neurons

        dt = np.maximum(0, t - n.settled[sl]).astype(np.float64)
        base = n.base_threshold[sl].astype(np.float64)
        energy = n.energy[sl].astype(np.float64)
        excess = n.threshold[sl].astype(np.float64) - base

        r = self.relax
        d = self.energy_decay

        r_dt = r ** dt
        d_dt = d ** dt

        s_energy = r * d * (r_dt - d_dt) / (r - d)
        s_target = r * (1.0 - r_dt) / (1.0 - r)

        new_excess = r_dt * excess + self.strength * (
            energy * s_energy - self.target_activity * s_target
        )

        n.threshold[sl] = np.clip(base + new_excess, base, base * 2.0)
        n.energy[sl] = energy * d_dt
        n.settled[sl] = np.maximum(n.settled[sl], t)

    def catch_up(self, index: int, t: int) -> None:
        self._advance(slice(index, index + 1), t)

    def settle_all(self, t: int) -> None:
        if self.neurons.size == 0:
            return
        self._advance(slice(0, self.neurons.size), t)

    def apply(self) -> None:
        """One eager full-scan step. Kept for reference and tests."""
        n = self.neurons.size
        if n == 0:
            return

        base = self.neurons.base_threshold[:n]
        energy = self.neurons.energy[:n]
        threshold = self.neurons.threshold[:n]

        adjusted = threshold + self.strength * (energy - self.target_activity)
        relaxed = base + (adjusted - base) * self.relax

        self.neurons.threshold[:n] = np.clip(relaxed, base, base * 2.0)
