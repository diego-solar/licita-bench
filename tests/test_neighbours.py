import json

import pytest

pytest.importorskip("sklearn")

from licita_bench import baseline, cli, extract
from licita_bench.profile import BenchItem, TenderProfile

PAPER = TenderProfile(is_works=False, rubros=["PRODUCTOS DE PAPEL"], region="Maule", duration_months=None)
ROAD = TenderProfile(is_works=True, rubros=["SERVICIOS DE CONSTRUCCIÓN Y MANTENIMIENTO"], region="Biobío", duration_months=6.0)


def paper(code: str) -> BenchItem:
    return BenchItem(code=code, name="Resmas de papel carta", description="Compra de papel para oficina " * 30, silver=PAPER)


def road(code: str) -> BenchItem:
    return BenchItem(code=code, name="Pavimentación calle", description="Reparación calzada", silver=ROAD)


BENCH = [paper("b1"), road("b2")]
MONTHS = {
    # b1 reappears in a training month, where it would be its own perfect neighbour.
    "fit": [paper("p3"), BENCH[0], paper("p1"), road("r1"), paper("p2"), road("r2")],
    "tune": [paper("t1"), road("t2"), road("r1")],
}


@pytest.fixture
def built(tmp_path, monkeypatch):
    """`licita neighbours` run over two small months."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(baseline, "load_month", lambda month, _: MONTHS[month])
    extract.dump(BENCH, tmp_path / "inputs-x.jsonl")
    cli.main(["neighbours", "inputs-x.jsonl", "--fit", "fit", "--tune", "tune"])
    return tmp_path / "bench"


def test_neighbours_are_similar_past_tenders_and_never_bench_rows(built):
    rows = {r["code"]: r["neighbours"] for r in map(json.loads, (built / "neighbours-x.jsonl").read_text("utf-8").splitlines())}
    assert [n["code"] for n in rows["b1"]] == ["p1", "p2", "p3", "t1"]  # equal similarity, so by code
    assert [n["code"] for n in rows["b2"]] == ["r1", "r2", "t2"]
    assert set(rows["b1"][0]) == {"code", "similarity", "name", "description", "rubros"}
    assert rows["b1"][0]["similarity"] == 1.0 and len(rows["b1"][0]["description"]) == 500


def test_vote_is_scored_like_any_model(built, capsys):
    capsys.readouterr()
    cli.main(["eval", "inputs-x.jsonl"])
    printed = capsys.readouterr().out
    assert "neighbours-vote" in printed
    assert "(2/2)" in next(line for line in printed.splitlines() if line.startswith("rubros.exact_set"))
