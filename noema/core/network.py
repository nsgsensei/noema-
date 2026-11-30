from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .concepts import ConceptBinder
from .encoders import EncodedSignal
from .experience import Experience
from .regions import RegionManager
from .runtime import Runtime
from .sensors import SensorMapper
from .store import NeuronStore, SynapseStore
from .wiring import Wiring


def settle(runtime: Runtime, steps: int = 12) -> None:
    for _ in range(steps):
        runtime.tick()


def top_band(encoded: EncodedSignal) -> tuple:
    return max(encoded.bands, key=encoded.bands.get)


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def recall_image_bands(
    runtime: Runtime,
    mapper: SensorMapper,
    audio_key: tuple,
    steps: int = 8,
) -> Set[tuple]:
    first_ids = {g[0]: k for k, g in mapper.groups.items()}
    runtime.stimulate(mapper.groups[audio_key][0], 1.0)

    seen = set()
    for _ in range(steps):
        for nid in runtime.tick():
            key = first_ids.get(nid)
            if key is not None and key[0] != "audio":
                seen.add(key)
    return seen


@dataclass
class TenantNetwork:
    """One tenant's private network plus what each of its memories should recall.

    `truth` holds (label, audio band, expected image bands) per memory.
    `new_from` is the index where the current night's memories begin.
    """

    runtime: Runtime
    mapper: SensorMapper
    binder: ConceptBinder
    truth: List[Tuple[str, tuple, Set[tuple]]] = field(default_factory=list)
    truth_channels: List[Tuple[str, Dict[str, EncodedSignal]]] = field(default_factory=list)
    new_from: int = 0


def build_network(
    competition: bool = True,
    neurons_per_band: int = 4,
    hold_ticks: int = 8,
) -> TenantNetwork:
    neurons = NeuronStore()
    synapses = SynapseStore()
    regions = RegionManager(neurons)

    sensory = regions.create_region("sensory", gate_threshold=0.5)
    concept = regions.create_region(
        "concept",
        gate_threshold=0.5,
        max_winners=1 if competition else 0,
        hold_ticks=hold_ticks,
    )

    runtime = Runtime(neurons, synapses, regions=regions)
    mapper = SensorMapper(
        runtime, regions, sensory, neurons_per_band=neurons_per_band
    )
    wiring = Wiring(neurons, synapses)
    binder = ConceptBinder(runtime, regions, mapper, wiring, concept)

    return TenantNetwork(runtime, mapper, binder)


def learn_experience(
    network: TenantNetwork,
    channels: Dict[str, EncodedSignal],
    label: str = "",
) -> int:
    """Teach one sound-and-image pair. Returns the new concept neuron's id.

    A pair identical to an existing memory is still bound, so sleep can merge
    the duplicate, but it is not listed twice in `truth`.
    """
    audio = channels["audio"]
    image = channels["image"]

    concept = network.binder.bind(Experience(channels=dict(channels)))
    settle(network.runtime)

    audio_key = top_band(audio)
    image_keys = {
        key for key, energy in image.bands.items()
        if energy >= network.binder.min_energy
    }

    already_known = any(
        known_audio == audio_key and known_keys == image_keys
        for _, known_audio, known_keys in network.truth
    )

    if not already_known:
        network.truth.append((label, audio_key, image_keys))
        network.truth_channels.append((label, dict(channels)))

    return concept


def recall_accuracy(
    network: TenantNetwork,
    indices: Optional[Iterable[int]] = None,
) -> float:
    """Share of the chosen memories recalled exactly. Empty selection scores 1."""
    chosen = list(range(len(network.truth)) if indices is None else indices)

    if not chosen:
        return 1.0

    correct = 0

    for index in chosen:
        _, audio_key, image_keys = network.truth[index]
        recalled = recall_image_bands(network.runtime, network.mapper, audio_key)

        if recalled == image_keys:
            correct += 1

        settle(network.runtime, steps=40)

    return correct / len(chosen)
