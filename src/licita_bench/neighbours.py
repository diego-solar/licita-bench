"""Retrieval: each tender's most similar earlier tenders, with the rubros the portal recorded for them.

`licita neighbours` writes the top `RETRIEVAL.k` per bench tender to a committed file, so
`licita extract --neighbours` and any rerun need neither the training months nor
scikit-learn. A neighbour carries only its text and rubros: no region, works flag or
duration ever reaches a prompt. Its rubros are silver labels, coding mistakes included.

`vote` is the arm with no LLM. It picks rubros from the neighbours' own labels, so it
shows how much of an LLM's score the retrieved labels already explain.

Only `search` needs the `baseline` extra (scikit-learn).
"""

from collections import defaultdict

from licita_bench.evaluate import micro_f1, overlap
from licita_bench.extract import RETRIEVAL, Neighbour, Retrieved, RetrievalSettings
from licita_bench.profile import BenchItem

VOTE_MODEL = "neighbours:vote"
VOTE_THRESHOLDS = tuple(round(0.05 * n, 2) for n in range(1, 19))


def search(train: list[BenchItem], queries: list[BenchItem], settings: RetrievalSettings = RETRIEVAL) -> list[Retrieved]:
    """The top k training tenders per query by TF-IDF cosine over name and description. Ties go to the lower code."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    from licita_bench.baseline import text

    train = sorted(train, key=lambda i: i.code)
    vectorizer = TfidfVectorizer(**settings.model_dump(exclude={"k", "description_chars"}))
    a = vectorizer.fit_transform([text(i) for i in train]).T.tocsr()
    b = vectorizer.transform([text(i) for i in queries])
    found = []
    for start in range(0, len(queries), 200):
        # Rounding first makes the stored similarity the ranking key, so a rerun writes the same file.
        block = np.round((b[start : start + 200] @ a).toarray(), 4)
        for query, row in zip(queries[start : start + 200], block):
            top = [int(j) for j in np.argsort(-row, kind="stable")[: settings.k] if row[j] > 0]
            neighbours = [
                Neighbour(
                    code=train[j].code,
                    similarity=float(row[j]),
                    name=train[j].name,
                    description=train[j].description[: settings.description_chars],
                    rubros=train[j].silver.rubros,
                )
                for j in top
            ]
            found.append(Retrieved(code=query.code, neighbours=neighbours))
    return found


def vote(neighbours: list[Neighbour], k: int, threshold: float) -> list[str]:
    """Rubros holding at least `threshold` of the top k's total similarity, and always the heaviest."""
    weights: defaultdict[str, float] = defaultdict(float)
    for n in neighbours[:k]:
        for rubro in n.rubros:
            weights[rubro] += n.similarity
    total = sum(n.similarity for n in neighbours[:k])
    heaviest = max(weights.values(), default=0.0)
    return sorted(r for r, w in weights.items() if w >= threshold * total or w == heaviest)


def tune_vote(holdout: list[BenchItem], found: list[Retrieved], k_max: int = RETRIEVAL.k) -> tuple[int, float, float]:
    """The k and threshold with the best rubro micro-F1 on held-out rows, and that F1."""

    def f1(k: int, threshold: float) -> float:
        return micro_f1([overlap(i.silver.rubros, vote(r.neighbours, k, threshold)) for i, r in zip(holdout, found)])

    best = max(((k, t) for k in range(1, k_max + 1) for t in VOTE_THRESHOLDS), key=lambda kt: f1(*kt))
    return *best, f1(*best)
