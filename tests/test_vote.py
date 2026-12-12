import pytest

from licita_bench.extract import Neighbour
from licita_bench.neighbours import vote

PAPER, FOOD, FUEL = "PRODUCTOS DE PAPEL", "ALIMENTOS, BEBIDAS Y TABACO", "COMBUSTIBLES, LUBRICANTES Y ANTICORROSIVOS"


def neighbour(similarity, *rubros):
    return Neighbour(code="c", similarity=similarity, name="n", description="d", rubros=list(rubros))


FOUND = [neighbour(0.6, PAPER), neighbour(0.3, FOOD), neighbour(0.1, FOOD, FUEL)]


@pytest.mark.parametrize(
    "k, threshold, expected",
    [
        (3, 0.35, {PAPER, FOOD}),  # shares are paper 0.6, food 0.4, fuel 0.1
        (3, 0.05, {PAPER, FOOD, FUEL}),
        (3, 0.9, {PAPER}),  # nothing reaches the threshold, so the heaviest stands
        (1, 0.05, {PAPER}),
    ],
)
def test_vote_weighs_rubros_by_similarity(k, threshold, expected):
    assert set(vote(FOUND, k, threshold)) == expected


def test_no_neighbours_means_no_rubros():
    assert vote([], 10, 0.2) == []
