"""Run a Claude model over the bench inputs and cache each outcome as one JSONL line.

Outcomes are cached per (model, code), so a rerun only calls the API for missing
rows, and `licita eval` works from committed predictions with no API key.
No refusal fallback is configured: a fallback would silently swap the model
under test, so a refusal is recorded as its own outcome instead.
"""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import anthropic
from pydantic import BaseModel, ValidationError

from licita_bench.profile import BenchItem, TenderProfile

SYSTEM = """You classify Chilean public procurement tenders from Mercado Público.
Read the tender's name and description and fill in the profile.
Use only what the text states or clearly implies. When the text does not give a
region or a contract duration, return null for it rather than guessing."""


class Prediction(BaseModel):
    code: str
    model: str
    outcome: Literal["ok", "refusal", "invalid", "api_error"]
    profile: TenderProfile | None = None
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


def _prompt(item: BenchItem) -> str:
    return f"<name>{item.name}</name>\n<description>{item.description}</description>"


def predict(client: anthropic.Anthropic, model: str, item: BenchItem) -> Prediction:
    try:
        response = client.messages.parse(
            model=model,
            max_tokens=16000,
            system=SYSTEM,
            messages=[{"role": "user", "content": _prompt(item)}],
            output_format=TenderProfile,
        )
    except ValidationError as e:
        return Prediction(code=item.code, model=model, outcome="invalid", error=str(e)[:500])
    except anthropic.APIStatusError as e:
        return Prediction(code=item.code, model=model, outcome="api_error", error=f"{e.status_code}: {e.message}"[:500])
    usage = {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
    if response.stop_reason == "refusal":
        return Prediction(code=item.code, model=model, outcome="refusal", **usage)
    if response.stop_reason != "end_turn" or response.parsed_output is None:
        error = f"stop_reason={response.stop_reason}, parsed={response.parsed_output is not None}"
        return Prediction(code=item.code, model=model, outcome="invalid", error=error, **usage)
    return Prediction(code=item.code, model=model, outcome="ok", profile=response.parsed_output, **usage)


def load_predictions(path: Path) -> dict[str, Prediction]:
    if not path.exists():
        return {}
    lines = path.read_text("utf-8").splitlines()
    return {p.code: p for p in (Prediction.model_validate_json(line) for line in lines if line)}


def run(items: Iterable[BenchItem], model: str, out: Path) -> int:
    """Predict every item without a cached ok/refusal outcome. Returns the number of API calls."""
    done = {c for c, p in load_predictions(out).items() if p.outcome in ("ok", "refusal")}
    client = anthropic.Anthropic()
    out.parent.mkdir(parents=True, exist_ok=True)
    calls = 0
    with out.open("a", encoding="utf-8") as f:
        for item in items:
            if item.code in done:
                continue
            f.write(predict(client, model, item).model_dump_json() + "\n")
            f.flush()
            calls += 1
    return calls


def dump(items: Iterable[BaseModel], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(i.model_dump(mode="json"), ensure_ascii=False) + "\n" for i in items), "utf-8")
