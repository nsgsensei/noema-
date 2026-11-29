import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional

from .scorecard import Scorecard


@dataclass
class PromotionResult:
    promoted: bool
    system: Any
    baseline: Dict
    candidate: Optional[Dict]
    reasons: List[str] = field(default_factory=list)


class ShadowPromotion:
    """Try a change on a copy, and keep it only if the scorecard allows it.

    `train_fn(shadow)` changes a copy of the live system, for example by
    running a sleep cycle. `make_scorecard(system)` builds a Scorecard whose
    checks measure that system. Both the live system and the shadow are
    measured on throwaway copies, because measuring a learning network
    changes it.

    A change is promoted only if no monitored check scores lower than it did
    before and, by default, every check meets its own threshold afterwards.
    `regression_checks` names the monitored checks. By default all of them
    are monitored.
    """

    def __init__(
        self,
        train_fn: Callable[[Any], None],
        make_scorecard: Callable[[Any], Scorecard],
        copier: Callable[[Any], Any] = copy.deepcopy,
        require_all_pass: bool = True,
        tolerance: float = 0.0,
        regression_checks: Optional[Iterable[str]] = None,
    ):
        self.train_fn = train_fn
        self.make_scorecard = make_scorecard
        self.copier = copier
        self.require_all_pass = require_all_pass
        self.tolerance = tolerance
        self.regression_checks = (
            None if regression_checks is None else set(regression_checks)
        )

    def evaluate(self, system: Any) -> Dict:
        return self.make_scorecard(self.copier(system)).run()

    def _is_monitored(self, name: str) -> bool:
        return self.regression_checks is None or name in self.regression_checks

    def run(self, live: Any) -> PromotionResult:
        baseline = self.evaluate(live)
        shadow = self.copier(live)

        try:
            self.train_fn(shadow)
        except Exception as error:
            return PromotionResult(
                promoted=False,
                system=live,
                baseline=baseline,
                candidate=None,
                reasons=[f"training failed: {error!r}"],
            )

        candidate = self.evaluate(shadow)
        reasons: List[str] = []

        for name, before in baseline["results"].items():
            after = candidate["results"].get(name)

            if after is None:
                reasons.append(f"check missing after training: {name}")
                continue

            if not self._is_monitored(name):
                continue

            if after["score"] < before["score"] - self.tolerance:
                reasons.append(
                    f"{name} regressed from {before['score']:.2f} "
                    f"to {after['score']:.2f}"
                )

        if self.require_all_pass and not candidate["passed"]:
            failed = [
                name for name, r in candidate["results"].items()
                if not r["passed"]
            ]
            reasons.append("checks below threshold: " + ", ".join(failed))

        promoted = not reasons

        return PromotionResult(
            promoted=promoted,
            system=shadow if promoted else live,
            baseline=baseline,
            candidate=candidate,
            reasons=reasons,
        )
