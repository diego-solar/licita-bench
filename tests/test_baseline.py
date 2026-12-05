import pytest

pytest.importorskip("sklearn")

from licita_bench import baseline
from licita_bench.evaluate import score
from licita_bench.extract import Prediction
from licita_bench.profile import BenchItem, TenderProfile

PAPER = TenderProfile(is_works=False, rubros=["PRODUCTOS DE PAPEL"], region="Maule", duration_months=None)
ROAD = TenderProfile(is_works=True, rubros=["SERVICIOS DE CONSTRUCCIÓN Y MANTENIMIENTO"], region="Biobío", duration_months=6.0)


def items(n: int) -> list[BenchItem]:
    rows = []
    for k in range(n):
        rows.append(BenchItem(code=f"p{k}", name=f"Resmas de papel {k}", description="Compra de papel carta para oficina", silver=PAPER))
        rows.append(BenchItem(code=f"r{k}", name=f"Pavimentación calle {k}", description="Obra de pavimentación y reparación de calzada", silver=ROAD))
    return rows


def test_predictions_are_scored_like_any_model():
    train, bench = items(10), [
        BenchItem(code="b1", name="Papel carta", description="Compra de resmas de papel", silver=PAPER),
        BenchItem(code="b2", name="Reparación de calzada", description="Obra de pavimentación por 6 meses", silver=ROAD),
    ]
    model = baseline.fit(train, min_df=1)
    lines = [p.model_dump_json() for p in model.predict(bench)]

    preds = {p.code: p for p in map(Prediction.model_validate_json, lines)}
    metrics = score(bench, preds)
    assert metrics["outcome.ok"].hits == 2
    assert metrics["rubros.exact_set"].hits == 2
    assert metrics["is_works.accuracy"].hits == 2
    assert metrics["region.accuracy"].hits == 2
    assert metrics["duration.within_tolerance"].hits == 1


def test_training_rows_exclude_bench_codes_and_repeats():
    train = items(3)
    kept = baseline.exclude(train + train[:2], bench=[train[0]])
    assert [i.code for i in kept] == [i.code for i in train[1:]]


@pytest.mark.parametrize(
    ("text", "months"),
    [
        ("Servicio de aseo por 24 meses", 24.0),
        ("plazo de doce (12) meses", 12.0),
        ("Arriendo por un año", 12.0),
        ("Servicio por 90 días corridos", 3.0),
        ("Compra de 3 sillas para el año 2025", None),
    ],
)
def test_duration_reads_a_stated_period_or_abstains(text, months):
    assert baseline.duration_months(text) == months
