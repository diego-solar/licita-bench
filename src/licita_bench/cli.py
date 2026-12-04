"""licita: fetch -> build -> extract -> eval."""

import argparse
import json
import os
import random
import sys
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
    items = _items(Path(args.inputs))
    items = items[: args.limit] if args.limit else items
    out = BENCH / "predictions" / extract.filename(args.model)
    print(f"{extract.run(items, extract.backend(args.model), out)} model calls -> {out}")


def cmd_eval(args: argparse.Namespace) -> None:
    items = _items(Path(args.inputs))
    for path in sorted((BENCH / "predictions").glob("*.jsonl")):
        print(f"\n## {path.stem}\n")
        print(report(score(items, extract.load_predictions(path))))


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
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("eval", help="score every cached prediction file against silver labels")
    p.add_argument("inputs")
    p.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
