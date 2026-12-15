"""licita: fetch -> build -> extract -> eval."""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

from licita_bench import bulk, extract
from licita_bench.contracts import assemble
from licita_bench.evaluate import report, score
from licita_bench.profile import BenchItem

RAW = Path("data/raw")
BENCH = Path("bench")


def _items(path: Path) -> list[BenchItem]:
    return [BenchItem.model_validate_json(line) for line in path.read_text("utf-8").splitlines() if line]


def cmd_build(args: argparse.Namespace) -> None:
    month = bulk.Month.parse(args.month)
    zip_path = bulk.fetch(month, RAW)
    rows, bad_bytes = bulk.iter_rows(zip_path)
    tenders = list(assemble(rows))
    # Awarded tenders only: their line items and categories are final.
    pool = sorted((t for t in tenders if t.status == "Adjudicada"), key=lambda t: t.code)
    sample = random.Random(args.seed).sample(pool, min(args.n, len(pool)))
    out = BENCH / f"inputs-{month}.jsonl"
    extract.dump((BenchItem.of(t) for t in sorted(sample, key=lambda t: t.code)), out)
    manifest = {
        "month": str(month),
        "source_sha256": bulk.sha256(zip_path),
        "undecodable_bytes": bad_bytes,
        "tenders": len(tenders),
        "awarded": len(pool),
        "sampled": len(sample),
        "seed": args.seed,
    }
    (BENCH / f"inputs-{month}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    print(json.dumps(manifest, indent=2))


def cmd_extract(args: argparse.Namespace) -> None:
    # The file is sorted by code, which starts with the buyer's id, so its first rows are not a random sample.
    # Hash order makes any prefix a random sample, whether --limit or a spent quota cuts it.
    items = sorted(_items(Path(args.inputs)), key=lambda i: hashlib.sha256(i.code.encode()).digest())
    items = items[: args.limit] if args.limit else items
    predict = extract.backend(args.model)
    out = BENCH / "predictions" / extract.filename(args.model, extract.request_hash(args.model))
    try:
        print(f"{extract.run(items, predict, out)} model calls -> {out}")
    except extract.QuotaExhausted as e:
        sys.exit(f"stopped early; finished rows are in {out}, and a rerun resumes. A daily quota resets at midnight Pacific.\n{e}")


def cmd_eval(args: argparse.Namespace) -> None:
    items = _items(Path(args.inputs))
    for path in sorted((BENCH / "predictions").glob("*.jsonl")):
        print(f"\n## {path.stem}\n")
        print(report(score(items, extract.load_predictions(path))))


def cmd_baseline(args: argparse.Namespace) -> None:
    from licita_bench import baseline

    bench = _items(Path(args.inputs))
    start = time.perf_counter()
    loaded = {m: baseline.load_month(m, RAW) for m in [*args.fit, args.tune]}
    fit_rows = baseline.exclude([i for m in args.fit for i in loaded[m]], bench)
    tune_rows = baseline.exclude(loaded[args.tune], bench + fit_rows)
    loaded_at = time.perf_counter()

    model = baseline.fit(fit_rows)
    model.threshold, holdout_f1 = baseline.tune_threshold(model, tune_rows)
    holdout = score(tune_rows, {p.code: p for p in model.predict(tune_rows)})
    print(f"## holdout {args.tune}, fit on {' '.join(args.fit)}\n\n{report(holdout)}\n")
    threshold = model.threshold
    tuned_at = time.perf_counter()
    model = baseline.fit(fit_rows + tune_rows)
    model.threshold = threshold
    trained_at = time.perf_counter()

    predictions = model.predict(bench)
    predicted_at = time.perf_counter()
    out = BENCH / "predictions" / extract.filename(baseline.MODEL)
    extract.dump(predictions, out)

    bench_codes = {b.code for b in bench}
    train = fit_rows + tune_rows
    keys = {baseline.dedup_key(i) for i in train}
    similarity = baseline.nearest_similarity(model, train, bench)
    manifest = {
        "model": baseline.MODEL,
        "fit_months": args.fit,
        "tune_month": args.tune,
        "awarded_per_month": {m: len(v) for m, v in loaded.items()},
        "bench_codes_in_training_months": sum(i.code in bench_codes for v in loaded.values() for i in v),
        "train_rows": len(train),
        "rubro_threshold": threshold,
        "holdout_rubro_micro_f1": round(holdout_f1, 4),
        "seconds": {
            "load": round(loaded_at - start, 1),
            "fit_and_tune": round(tuned_at - loaded_at, 1),
            "final_fit": round(trained_at - tuned_at, 1),
            "predict_bench": round(predicted_at - trained_at, 2),
        },
        "bench_exact_text_duplicates": sum(baseline.dedup_key(b) in keys for b in bench),
        "bench_near_duplicates_at_0.9": int((similarity >= 0.9).sum()),
        "nearest_similarity": {b.code: round(float(s), 4) for b, s in zip(bench, similarity)},
    }
    (BENCH / f"baseline-{Path(args.inputs).stem.removeprefix('inputs-')}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "nearest_similarity"}, indent=2))
    print(f"{len(predictions)} predictions -> {out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="licita")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("build", help="download a month and sample bench inputs from it")
    p.add_argument("month", help="YYYY-M, e.g. 2025-3")
    p.add_argument("-n", type=int, default=300)
    p.add_argument("--seed", type=int, default=20251203)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("extract", help="run a model over bench inputs")
    p.add_argument("inputs")
    p.add_argument(
        "--model",
        default=os.environ.get("LICITA_MODEL", "anthropic:claude-opus-5-5"),
        help="<provider>:<model>, e.g. anthropic:claude-opus-5-5 or ollama:qwen2.5:3b (env LICITA_MODEL)",
    )
    p.add_argument("--limit", type=int, default=0, help="run a fixed random sample of this many rows; a larger limit extends a smaller one")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("eval", help="score every cached prediction file against silver labels")
    p.add_argument("inputs")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("baseline", help="train TF-IDF + logistic regression on other months and predict the bench (extra: baseline)")
    p.add_argument("inputs")
    p.add_argument("--fit", nargs="+", default=["2024-10", "2024-11", "2024-12", "2025-1"], help="months to train on")
    p.add_argument("--tune", default="2025-2", help="month held out to tune the rubro threshold, then trained on")
    p.set_defaults(func=cmd_baseline)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
