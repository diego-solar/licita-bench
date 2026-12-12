"""Run a model over the bench inputs and cache each outcome as one JSONL line.

The model is a backing service named by a spec, `<provider>:<model>`, such as
`anthropic:claude-opus-5-5` or `ollama:qwen2.5:3b`. Credentials and endpoints come
from the environment: the Anthropic SDK reads ANTHROPIC_API_KEY, and each
OpenAI-compatible provider reads `<PROVIDER>_BASE_URL` and `<PROVIDER>_API_KEY`.
The anthropic package is imported only for an anthropic spec, so a local run needs
neither the package nor a key.

Outcomes are cached per (model, request, code), so a rerun only calls the model for
missing rows, and `licita eval` works from committed predictions with no API key.
A hash of the request is part of the predictions file name, so a changed prompt,
schema or option starts a new file instead of mixing with older answers. With
neighbours, the hash also covers the retrieval settings, the template and the
neighbours themselves.
No fallback is configured: a fallback would silently swap the model under test, so
every failure is recorded as its own outcome instead.

How each provider's response maps to an outcome:

| outcome   | anthropic                          | OpenAI-compatible (OpenAI, Ollama, llama.cpp, vLLM)       |
| --------- | ---------------------------------- | --------------------------------------------------------- |
| ok        | end_turn and a parsed profile      | finish_reason=stop and content validates as TenderProfile |
| refusal   | stop_reason=refusal                | message.refusal set, or finish_reason=content_filter      |
| invalid   | truncated, unparsed or invalid     | any other finish_reason (length), or content fails Pydantic |
| api_error | HTTP error status                  | HTTP error status                                         |

Local servers (Ollama, llama.cpp, vLLM) never refuse, so their refusal rate is 0 by
construction. They enforce the schema as a decoding grammar without showing it
to the model, so the OpenAI-compatible prompt carries the schema as text: the
model must read the 58 rubro names before it can pick one. Connection errors,
timeouts and a spent daily quota are not outcomes; they stop the run, and a rerun
resumes it. A 429 or 503 from an OpenAI-compatible provider is retried first, and
becomes api_error only when the retries run out.
"""

import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ValidationError

from licita_bench.contracts import Rubro
from licita_bench.profile import BenchItem, TenderProfile

if TYPE_CHECKING:
    import anthropic

SYSTEM = """You classify Chilean public procurement tenders from Mercado Público.
Read the tender's name and description and fill in the profile.
Use only what the text states or clearly implies. When the text does not give a
region or a contract duration, return null for it rather than guessing."""

MAX_TOKENS = 16000
SCHEMA = {**TenderProfile.model_json_schema(), "additionalProperties": False}
SYSTEM_WITH_SCHEMA = f"{SYSTEM}\n\nReply with one JSON object matching this JSON schema:\n{json.dumps(SCHEMA, ensure_ascii=False)}"

# The retrieval arm changes the user message only, and that message ends with the plain arm's prompt.
PAST_TENDER = """<past_tender>
<name>{name}</name>
<description>{description}</description>
<rubros>{rubros}</rubros>
</past_tender>"""
WITH_NEIGHBOURS = """These past tenders have the wording most similar to the tender you must classify, most similar first.
Each one shows the rubros the portal recorded for it. They are examples, not answers:
the portal's rubros can be wrong, and similar wording can describe a different purchase.

{past_tenders}

Now classify the tender below. Judge it by its own name and description, and take
is_works, region and duration_months from its own text only.

{tender}"""

# provider -> (default base URL, request options as that server spells them).
# OpenAI's reasoning models reject max_tokens; Ollama ignores max_completion_tokens.
# A small model can repeat rubros without end, so the local cap stays near the
# longest valid profile (all 58 rubros, about 1240 tokens): on CPU it bounds a
# runaway to minutes instead of tens of minutes, and it ends as `invalid`.
# Local rows pin temperature 0: a server's default samples, so a rerun of a cached
# row could disagree with itself.
LOCAL = {"max_tokens": 2048, "temperature": 0}
OPENAI_COMPATIBLE = {
    "openai": ("https://api.openai.com/v1", {"max_completion_tokens": MAX_TOKENS}),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", {"max_tokens": MAX_TOKENS}),
    "ollama": ("http://localhost:11434/v1", LOCAL),
    "llamacpp": ("http://localhost:8080/v1", LOCAL),
}

RETRIES = 6
MAX_WAIT_SECONDS = 120.0


class QuotaExhausted(RuntimeError):
    """The provider's daily quota is spent, so retrying before the reset can't help."""


class HTTPFailure(RuntimeError):
    """An HTTP error status that retries did not clear."""


class Prediction(BaseModel):
    code: str
    model: str
    outcome: Literal["ok", "refusal", "invalid", "api_error"]
    profile: TenderProfile | None = None
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


class RetrievalSettings(BaseModel, frozen=True):
    """How `licita neighbours` finds and stores past tenders. The other fields are TfidfVectorizer options."""

    k: int = 10
    description_chars: int = 500  # a longer neighbour description is cut here
    strip_accents: str = "unicode"
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2
    sublinear_tf: bool = True


RETRIEVAL = RetrievalSettings()


class Neighbour(BaseModel):
    """A past tender as the prompt may show it: its text and its silver rubros, and no other silver field."""

    code: str
    similarity: float
    name: str
    description: str
    rubros: list[Rubro]  # type: ignore[valid-type]


class Retrieved(BaseModel):
    """One line of the neighbours file: a bench code and its neighbours, most similar first."""

    code: str
    neighbours: list[Neighbour]


Predict = Callable[[BenchItem], Prediction]


def load_neighbours(path: Path) -> dict[str, list[Neighbour]]:
    rows = (Retrieved.model_validate_json(line) for line in path.read_text("utf-8").splitlines() if line)
    return {r.code: r.neighbours for r in rows}


def _prompt(item: BenchItem, neighbours: list[Neighbour] | None = None) -> str:
    tender = f"<name>{item.name}</name>\n<description>{item.description}</description>"
    if neighbours is None:
        return tender
    past = [
        PAST_TENDER.format(name=n.name, description=n.description, rubros=json.dumps(n.rubros, ensure_ascii=False))
        for n in neighbours[: RETRIEVAL.k]
    ]
    return WITH_NEIGHBOURS.format(past_tenders="\n".join(past), tender=tender)


def _anthropic_request(model: str, prompt: str) -> dict[str, Any]:
    return {"model": model, "max_tokens": MAX_TOKENS, "system": SYSTEM, "messages": [{"role": "user", "content": prompt}]}


def _chat_request(options: dict[str, int], model: str, prompt: str) -> dict[str, Any]:
    return {
        "model": model,
        **options,
        "messages": [{"role": "system", "content": SYSTEM_WITH_SCHEMA}, {"role": "user", "content": prompt}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "TenderProfile", "strict": True, "schema": SCHEMA}},
    }


def request_hash(spec: str, neighbours: dict[str, list[Neighbour]] | None = None) -> str:
    """Identifies everything a spec sends except the tender: prompt, schema, options, model and any neighbours.

    It reads the parsed neighbours, not the file's bytes, because git rewrites line endings on Windows.
    """
    provider, _, model = spec.partition(":")
    request = _anthropic_request(model, "") if provider == "anthropic" else _chat_request(OPENAI_COMPATIBLE[provider][1], model, "")
    identity: list[Any] = [request, SCHEMA]
    if neighbours is not None:
        rows = {code: [n.model_dump() for n in found] for code, found in neighbours.items()}
        identity += [RETRIEVAL.model_dump(), PAST_TENDER, WITH_NEIGHBOURS, rows]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:8]


def predict_anthropic(
    client: "anthropic.Anthropic", model: str, item: BenchItem, neighbours: list[Neighbour] | None = None
) -> Prediction:
    import anthropic

    try:
        response = client.messages.parse(**_anthropic_request(model, _prompt(item, neighbours)), output_format=TenderProfile)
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


def _post(request: urllib.request.Request) -> dict[str, Any]:
    """The JSON reply. Waits out 429 and 503 for as long as the server asks, else 5 s doubling."""
    for attempt in range(RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=900) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if e.code == 429 and "PerDay" in body:  # Gemini names the quota in the error body
                raise QuotaExhausted(body[:500]) from None
            if e.code not in (429, 503) or attempt == RETRIES:
                raise HTTPFailure(f"{e.code}: {body}"[:500]) from None
            in_body = re.search(r'"retryDelay":\s*"([\d.]+)s"', body)
            asked = e.headers.get("Retry-After") or (in_body and in_body[1])
            wait = min(float(asked) if asked else 5.0 * 2**attempt, MAX_WAIT_SECONDS)
            print(f"HTTP {e.code}, retry {attempt + 1}/{RETRIES} in {wait:.0f} s", file=sys.stderr, flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def predict_chat(
    base_url: str, api_key: str | None, options: dict[str, int], model: str, item: BenchItem, neighbours: list[Neighbour] | None = None
) -> Prediction:
    """One OpenAI-compatible chat completion, constrained to TenderProfile's JSON schema."""
    body = _chat_request(options, model, _prompt(item, neighbours))
    headers = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {api_key}"} if api_key else {})
    request = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", json.dumps(body).encode(), headers)
    try:
        response = _post(request)
    except HTTPFailure as e:
        return Prediction(code=item.code, model=model, outcome="api_error", error=str(e))
    usage = response.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens", 0)
    # Gemini bills thinking tokens as output but reports them only in total_tokens.
    output_tokens = max(usage.get("completion_tokens", 0), usage.get("total_tokens", 0) - prompt_tokens)
    tokens = {"input_tokens": prompt_tokens, "output_tokens": output_tokens}
    choice = response["choices"][0]
    if choice["message"].get("refusal") or choice["finish_reason"] == "content_filter":
        return Prediction(code=item.code, model=model, outcome="refusal", error=choice["message"].get("refusal"), **tokens)
    if choice["finish_reason"] != "stop":
        return Prediction(code=item.code, model=model, outcome="invalid", error=f"finish_reason={choice['finish_reason']}", **tokens)
    try:
        profile = TenderProfile.model_validate_json(choice["message"]["content"] or "")
    except ValidationError as e:
        return Prediction(code=item.code, model=model, outcome="invalid", error=str(e)[:500], **tokens)
    return Prediction(code=item.code, model=model, outcome="ok", profile=profile, **tokens)


def backend(spec: str, neighbours: dict[str, list[Neighbour]] | None = None) -> Predict:
    """Resolve `<provider>:<model>` to a predict function. Splits on the first colon only."""

    def past(item: BenchItem) -> list[Neighbour] | None:
        return None if neighbours is None else neighbours[item.code]

    provider, _, model = spec.partition(":")
    if provider == "anthropic" and model:
        import anthropic

        client = anthropic.Anthropic()
        return lambda item: predict_anthropic(client, model, item, past(item))
    if provider in OPENAI_COMPATIBLE and model:
        default_url, options = OPENAI_COMPATIBLE[provider]
        base_url = os.environ.get(f"{provider.upper()}_BASE_URL", default_url)
        api_key = os.environ.get(f"{provider.upper()}_API_KEY")
        return lambda item: predict_chat(base_url, api_key, options, model, item, past(item))
    providers = ", ".join(["anthropic", *OPENAI_COMPATIBLE])
    raise ValueError(f"model spec must be <provider>:<model> with provider one of {providers}; got {spec!r}")


def filename(spec: str, request: str = "") -> str:
    """A predictions file name for a spec and request hash. Colons and slashes are not portable in file names."""
    return re.sub(r"[^\w.-]+", "-", spec) + (f".{request}" if request else "") + ".jsonl"


def load_predictions(path: Path) -> dict[str, Prediction]:
    if not path.exists():
        return {}
    lines = path.read_text("utf-8").splitlines()
    return {p.code: p for p in (Prediction.model_validate_json(line) for line in lines if line)}


def run(items: Iterable[BenchItem], predict: Predict, out: Path) -> int:
    """Predict every item without a cached ok/refusal outcome. Returns the number of model calls."""
    done = {c for c, p in load_predictions(out).items() if p.outcome in ("ok", "refusal")}
    out.parent.mkdir(parents=True, exist_ok=True)
    calls = 0
    with out.open("a", encoding="utf-8") as f:
        for item in items:
            if item.code in done:
                continue
            f.write(predict(item).model_dump_json() + "\n")
            f.flush()
            calls += 1
    return calls


def dump(items: Iterable[BaseModel], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(i.model_dump(mode="json"), ensure_ascii=False) + "\n" for i in items), "utf-8")
