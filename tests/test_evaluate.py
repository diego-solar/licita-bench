from licita_bench.evaluate import Rate, rubro_f1_difference, score
from licita_bench.extract import Prediction, load_predictions
from licita_bench.profile import BenchItem, TenderProfile

WORKS = "SERVICIOS DE CONSTRUCCIÓN Y MANTENIMIENTO"
MEDS = "MEDICAMENTOS Y PRODUCTOS FARMACÉUTICOS"


def item(code, **silver):
    profile = TenderProfile(**({"is_works": False, "rubros": [MEDS], "region": "Maule", "duration_months": None} | silver))
    return BenchItem(code=code, name="n", description="d", silver=profile)


def ok(code, **profile):
    base = {"is_works": False, "rubros": [MEDS], "region": "Maule", "duration_months": None}
    return Prediction(code=code, model="m", outcome="ok", profile=TenderProfile(**(base | profile)))


def test_field_metrics_count_what_they_claim():
    items = [
        item("a", is_works=True, rubros=[WORKS], duration_months=12.0),
        item("b", rubros=[MEDS, WORKS]),
        item("c"),
        item("d"),
    ]
    preds = {
        "a": ok("a", is_works=True, rubros=[WORKS], duration_months=12.2),
        "b": ok("b", is_works=True, region=None, duration_months=6.0),
        "c": Prediction(code="c", model="m", outcome="refusal"),
    }
    m = score(items, preds)

    assert (m["outcome.ok"].hits, m["outcome.refusal"].hits, m["outcome.missing"].hits) == (2, 1, 1)
    assert (m["is_works.precision"].hits, m["is_works.precision"].n) == (1, 2)
    assert (m["is_works.recall"].hits, m["is_works.recall"].n) == (1, 1)
    assert (m["rubros.micro_recall"].hits, m["rubros.micro_recall"].n) == (2, 3)
    assert (m["rubros.exact_set"].hits, m["rubros.exact_set"].n) == (1, 2)
    assert (m["region.abstained"].hits, m["region.accuracy"].hits) == (1, 1)
    assert (m["duration.within_tolerance"].hits, m["duration.within_tolerance"].n) == (1, 1)
    assert (m["duration.invented"].hits, m["duration.invented"].n) == (1, 1)


def test_wilson_interval_brackets_the_rate():
    lo, hi = Rate(45, 100).wilson()
    assert lo < 0.45 < hi
    assert Rate(0, 0).wilson() is None


def test_later_cached_line_wins(tmp_path):
    path = tmp_path / "m.jsonl"
    path.write_text(
        Prediction(code="a", model="m", outcome="invalid").model_dump_json() + "\n" + ok("a").model_dump_json() + "\n",
        "utf-8",
    )
    assert load_predictions(path)["a"].outcome == "ok"


def test_f1_difference_pools_labels_and_charges_a_failure_as_no_rubros():
    items = [item("a"), item("b", rubros=[MEDS, WORKS])]
    right = {"a": ok("a"), "b": ok("b", rubros=[MEDS, WORKS])}
    failed = {"a": ok("a"), "b": Prediction(code="b", model="m", outcome="invalid")}
    d = rubro_f1_difference(items, right, failed)
    # failed shares 1 label of 3 silver plus 1 predicted: 2 * 1 / 4
    assert (d.n, d.a, d.b) == (2, 1.0, 0.5)
    # a resample is a twice (no gap), b twice (1 against 0), or one of each
    assert (d.low, d.high) == (0.0, 1.0)


def test_f1_difference_is_paired():
    items = [item(str(n), rubros=[MEDS] if n % 2 else [MEDS, WORKS]) for n in range(20)]
    arm = {i.code: ok(i.code) for i in items}
    d = rubro_f1_difference(items, arm, arm)
    assert d.a == d.b < 1
    assert (d.low, d.high) == (0.0, 0.0)  # unpaired draws would spread around 0
