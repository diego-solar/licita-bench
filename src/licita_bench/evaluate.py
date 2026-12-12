"""Score predictions against silver labels, field by field.

Field metrics are computed over rows with an `ok` prediction; `coverage` reports
how many rows that is, so failures can't hide behind good per-field numbers.
Every rate carries a 95% Wilson interval.
"""

import math
import random
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from licita_bench.extract import Prediction
from licita_bench.profile import BenchItem, TenderProfile

DURATION_TOLERANCE_MONTHS = 0.5


@dataclass(frozen=True)
class Rate:
    hits: int
    n: int

    @property
    def value(self) -> float | None:
        return self.hits / self.n if self.n else None

    def wilson(self, z: float = 1.96) -> tuple[float, float] | None:
        if not self.n:
            return None
        p, n = self.hits / self.n, self.n
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return max(0.0, centre - half), min(1.0, centre + half)

    def __str__(self) -> str:
        if not self.n:
            return "n/a (n=0)"
        lo, hi = self.wilson()  # type: ignore[misc]
        return f"{self.value:.3f} [{lo:.3f}, {hi:.3f}] ({self.hits}/{self.n})"


def score(items: list[BenchItem], predictions: dict[str, Prediction]) -> dict[str, Rate]:
    pairs: list[tuple[TenderProfile, TenderProfile]] = []
    outcomes: dict[str, int] = {"ok": 0, "refusal": 0, "invalid": 0, "api_error": 0, "missing": 0}
    for item in items:
        pred = predictions.get(item.code)
        if pred is None:
            outcomes["missing"] += 1
            continue
        outcomes[pred.outcome] += 1
        if pred.profile is not None:
            pairs.append((item.silver, pred.profile))

    works_tp = sum(s.is_works and p.is_works for s, p in pairs)
    rubro_tp = sum(len(set(s.rubros) & set(p.rubros)) for s, p in pairs)
    region_known = [(s, p) for s, p in pairs if s.region is not None]
    dur_known = [(s, p) for s, p in pairs if s.duration_months is not None]
    dur_unknown = [(s, p) for s, p in pairs if s.duration_months is None]

    metrics = {f"outcome.{k}": Rate(v, len(items)) for k, v in outcomes.items()}
    metrics |= {
        "is_works.accuracy": Rate(sum(s.is_works == p.is_works for s, p in pairs), len(pairs)),
        "is_works.precision": Rate(works_tp, sum(p.is_works for _, p in pairs)),
        "is_works.recall": Rate(works_tp, sum(s.is_works for s, _ in pairs)),
        "rubros.exact_set": Rate(sum(set(s.rubros) == set(p.rubros) for s, p in pairs), len(pairs)),
        "rubros.micro_precision": Rate(rubro_tp, sum(len(set(p.rubros)) for _, p in pairs)),
        "rubros.micro_recall": Rate(rubro_tp, sum(len(set(s.rubros)) for s, _ in pairs)),
        "region.accuracy": Rate(sum(s.region == p.region for s, p in region_known), len(region_known)),
        "region.abstained": Rate(sum(p.region is None for _, p in region_known), len(region_known)),
        "duration.within_tolerance": Rate(
            sum(
                p.duration_months is not None and abs(p.duration_months - s.duration_months) <= DURATION_TOLERANCE_MONTHS  # type: ignore[operator]
                for s, p in dur_known
            ),
            len(dur_known),
        ),
        "duration.abstained": Rate(sum(p.duration_months is None for _, p in dur_known), len(dur_known)),
        "duration.invented": Rate(sum(p.duration_months is not None for _, p in dur_unknown), len(dur_unknown)),
    }
    return metrics


def report(metrics: dict[str, Rate]) -> str:
    width = max(map(len, metrics))
    return "\n".join(f"{name:<{width}}  {rate}" for name, rate in metrics.items())


def overlap(silver: Iterable[str], predicted: Iterable[str]) -> tuple[int, int]:
    """One tender's counts for micro-F1: shared labels, and silver plus predicted labels."""
    s, p = set(silver), set(predicted)
    return len(s & p), len(s) + len(p)


def micro_f1(counts: Sequence[tuple[int, int]]) -> float:
    return 2 * sum(shared for shared, _ in counts) / sum(size for _, size in counts)


@dataclass(frozen=True)
class Difference:
    """Rubro micro-F1 of two arms on the same tenders, with a 95% interval for a minus b."""

    n: int
    a: float
    b: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.a:.3f} - {self.b:.3f} = {self.a - self.b:+.3f} [{self.low:+.3f}, {self.high:+.3f}] (n={self.n})"


def rubro_f1_difference(
    items: list[BenchItem], a: dict[str, Prediction], b: dict[str, Prediction], resamples: int = 10_000, seed: int = 0
) -> Difference:
    """A paired percentile bootstrap over tenders: each resample scores both arms on the same draw.

    A tender with no valid prediction counts as no rubros, so a failure costs recall instead of leaving the sample.
    """

    def counts(predictions: dict[str, Prediction]) -> list[tuple[int, int]]:
        profiles = [p.profile if (p := predictions.get(i.code)) else None for i in items]
        return [overlap(i.silver.rubros, p.rubros if p else []) for i, p in zip(items, profiles)]

    counts_a, counts_b = counts(a), counts(b)
    rng = random.Random(seed)
    draws = (rng.choices(range(len(items)), k=len(items)) for _ in range(resamples))
    cuts = statistics.quantiles((micro_f1([counts_a[i] for i in d]) - micro_f1([counts_b[i] for i in d]) for d in draws), n=40)
    return Difference(len(items), micro_f1(counts_a), micro_f1(counts_b), cuts[0], cuts[-1])
