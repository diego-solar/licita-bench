"""A supervised floor: TF-IDF plus logistic regression, trained on other months' silver labels.

It reads the same text an LLM reads (name and description) and writes the same
Prediction lines, so `licita eval` scores it like any model. It learns silver's
own coding habits, noise included, so its agreement with silver overstates its
accuracy. An LLM worth running should beat it anyway.

Needs the `baseline` extra (scikit-learn).
"""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import MultiLabelBinarizer, normalize
from sklearn.feature_extraction.text import TfidfVectorizer

from licita_bench import bulk
from licita_bench.contracts import assemble
from licita_bench.extract import Prediction
from licita_bench.profile import BenchItem, TenderProfile

MODEL = "baseline:tfidf-lr"
THRESHOLDS = tuple(round(t, 2) for t in np.arange(0.05, 0.95, 0.05))

NUMBER_WORDS = {"un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "seis": 6, "doce": 12, "dieciocho": 18, "veinticuatro": 24, "treinta y seis": 36}
MONTHS_PER = {"mes": 1.0, "meses": 1.0, "ano": 12.0, "anos": 12.0, "dia": 1 / 30, "dias": 1 / 30}
DURATION = re.compile(
    r"\b(\d{1,4}|" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")\s*(?:\(\d+\)\s*)?(meses|mes|anos|ano|dias|dia)\b"
)


def fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).casefold()


def text(item: BenchItem) -> str:
    return f"{item.name}\n{item.description}"


def duration_months(raw: str) -> float | None:
    """The first `N meses|dias|anos` in the text, in months, or None."""
    match = DURATION.search(fold(raw))
    if match is None:
        return None
    amount, unit = match.groups()
    value = int(amount) if amount.isdigit() else NUMBER_WORDS[amount]
    return round(value * MONTHS_PER[unit], 2) if value > 0 else None


def dedup_key(item: BenchItem) -> str:
    """Name and description with accents, case, digits and spacing folded away."""
    return " ".join(re.sub(r"\d+", " ", fold(text(item))).split())


def load_month(month: str, raw_dir: Path) -> list[BenchItem]:
    """Awarded tenders of a month, the population `licita build` samples the bench from."""
    rows, _ = bulk.iter_rows(bulk.fetch(bulk.Month.parse(month), raw_dir))
    return [BenchItem.of(t) for t in assemble(rows) if t.status == "Adjudicada"]


def exclude(train: list[BenchItem], bench: list[BenchItem]) -> list[BenchItem]:
    """Drop bench codes and repeat codes, keeping each code's first row."""
    seen = {b.code for b in bench}
    kept = []
    for item in train:
        if item.code not in seen:
            seen.add(item.code)
            kept.append(item)
    return kept


@dataclass
class Baseline:
    vectorizer: FeatureUnion
    labels: MultiLabelBinarizer
    rubros: OneVsRestClassifier
    works: LogisticRegression
    region: OneVsRestClassifier
    threshold: float = 0.5

    def rubro_sets(self, scores: np.ndarray, threshold: float) -> list[list[str]]:
        """Every rubro at or over the threshold, and always the top one: every silver row has one."""
        picked = scores >= threshold
        picked[np.arange(len(scores)), scores.argmax(axis=1)] = True
        return [list(self.labels.classes_[row]) for row in picked]

    def rubro_scores(self, items: list[BenchItem]) -> np.ndarray:
        return self.rubros.predict_proba(self.vectorizer.transform([text(i) for i in items]))

    def predict(self, items: list[BenchItem]) -> list[Prediction]:
        x = self.vectorizer.transform([text(i) for i in items])
        rubros = self.rubro_sets(self.rubros.predict_proba(x), self.threshold)
        works, regions = self.works.predict(x), self.region.predict(x)
        return [
            Prediction(
                code=item.code,
                model=MODEL,
                outcome="ok",
                profile=TenderProfile(
                    is_works=bool(works[k]),
                    rubros=rubros[k],
                    region=str(regions[k]),
                    duration_months=duration_months(text(item)),
                ),
            )
            for k, item in enumerate(items)
        ]


def fit(items: list[BenchItem], min_df: int = 2) -> Baseline:
    vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), min_df=min_df, sublinear_tf=True)),
        ("char", TfidfVectorizer(strip_accents="unicode", analyzer="char_wb", ngram_range=(3, 5), min_df=min_df, sublinear_tf=True, max_features=300_000)),
    ])
    x = vectorizer.fit_transform([text(i) for i in items]).tocsr()
    # Parallel workers get x as a read-only memmap and can't sort its indices in place.
    x.sort_indices()
    labels = MultiLabelBinarizer()
    y = labels.fit_transform([i.silver.rubros for i in items])
    rubros = OneVsRestClassifier(LogisticRegression(C=10, solver="liblinear"), n_jobs=-1).fit(x, y)
    works = LogisticRegression(C=10, solver="liblinear").fit(x, [i.silver.is_works for i in items])
    known = [k for k, i in enumerate(items) if i.silver.region is not None]
    # One-vs-rest liblinear: about 15x faster than multinomial lbfgs on this data, same accuracy.
    region = OneVsRestClassifier(LogisticRegression(C=10, solver="liblinear"), n_jobs=-1).fit(x[known], [items[k].silver.region for k in known])
    return Baseline(vectorizer, labels, rubros, works, region)


def tune_threshold(model: Baseline, holdout: list[BenchItem]) -> tuple[float, float]:
    """The rubro threshold with the best micro-F1 on held-out rows, and that F1."""
    scores = model.rubro_scores(holdout)
    gold = [set(i.silver.rubros) for i in holdout]

    def f1(threshold: float) -> float:
        pred = [set(r) for r in model.rubro_sets(scores, threshold)]
        tp = sum(len(g & p) for g, p in zip(gold, pred))
        return 2 * tp / (sum(map(len, gold)) + sum(map(len, pred)))

    best = max(THRESHOLDS, key=f1)
    return best, f1(best)


def nearest_similarity(model: Baseline, train: list[BenchItem], bench: list[BenchItem]) -> np.ndarray:
    """Cosine similarity of each bench row to its nearest training row, in the model's TF-IDF space."""
    a = normalize(csr_matrix(model.vectorizer.transform([text(i) for i in bench])))
    b = normalize(csr_matrix(model.vectorizer.transform([text(i) for i in train])))
    return (a @ b.T).max(axis=1).toarray().ravel()
