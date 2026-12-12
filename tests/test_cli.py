import json
import os
import shutil
from pathlib import Path

import pytest

from licita_bench import cli, extract
from licita_bench.profile import BenchItem, TenderProfile

REPO = Path(__file__).parents[1]
PROFILE = TenderProfile(is_works=False, rubros=["PRODUCTOS DE PAPEL"], region="Maule", duration_months=None)


@pytest.fixture
def bench(tmp_path, monkeypatch, server):
    """40 tenders from 4 buyers in a fresh working directory, sorted by code as `licita build` writes them."""
    monkeypatch.chdir(tmp_path)
    items = [BenchItem(code=f"{buyer}-{n}-LE25", name=f"tender {buyer}-{n}", description="d", silver=PROFILE) for buyer in range(1, 5) for n in range(10, 20)]
    extract.dump(items, tmp_path / "inputs.jsonl")
    message = {"role": "assistant", "content": PROFILE.model_dump_json()}
    server.reply = (200, {"choices": [{"message": message, "finish_reason": "stop"}]})
    return tmp_path


def run_extract(*args):
    cli.main(["extract", "inputs.jsonl", "--model", "ollama:m", *args])


def asked(server):
    """The tenders the model was sent, in order. Clears the record."""
    names = [r.body["messages"][1]["content"].split("</name>")[0].removeprefix("<name>tender ") for r in server.requests]
    server.requests.clear()
    return names


def test_limit_samples_across_buyers(bench, server):
    run_extract("--limit", "10")
    codes = asked(server)
    assert len(codes) == 10
    assert len({c.split("-")[0] for c in codes}) > 1  # the first 10 rows of the file are all buyer 1


def test_a_larger_limit_only_asks_for_the_rows_it_adds(bench, server):
    run_extract("--limit", "5")
    first = asked(server)
    run_extract("--limit", "12")
    added = asked(server)
    assert len(first) == 5 and len(added) == 7 and not set(first) & set(added)


@pytest.mark.parametrize(
    "attribute, value",
    [("SYSTEM_WITH_SCHEMA", "a new prompt"), ("OPENAI_COMPATIBLE", {"ollama": ("", {"max_tokens": 9, "temperature": 1})})],
    ids=["prompt", "options"],
)
def test_changed_request_does_not_reuse_or_touch_cached_rows(bench, server, monkeypatch, attribute, value):
    run_extract("--limit", "3")
    before = asked(server)
    [old] = (bench / "bench/predictions").iterdir()
    saved = old.read_text("utf-8")

    run_extract("--limit", "3")
    assert asked(server) == []  # same request: all three rows are cached

    monkeypatch.setattr(extract, attribute, value)
    run_extract("--limit", "3")
    assert asked(server) == before
    assert old.read_text("utf-8") == saved
    [new] = set((bench / "bench/predictions").iterdir()) - {old}
    assert [json.loads(line)["code"].rsplit("-", 1)[0] for line in new.read_text("utf-8").splitlines()] == before


def rate_limited(quota_id):
    """A 429 shaped like Gemini's, asking for no wait."""
    return 429, [{"error": {"code": 429, "details": [{"violations": [{"quotaId": quota_id}]}, {"retryDelay": "0s"}]}}]


def outcomes(bench):
    [path] = (bench / "bench/predictions").iterdir()
    return [json.loads(line)["outcome"] for line in path.read_text("utf-8").splitlines()]


def test_per_minute_limit_is_retried_not_recorded(bench, server):
    server.queue = [rate_limited("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"), (503, {"error": "overloaded"}, {"Retry-After": "0"})]
    run_extract("--limit", "2")
    sent = asked(server)
    assert len(sent) == 4 and len(set(sent)) == 2
    assert outcomes(bench) == ["ok", "ok"]


def test_spent_daily_quota_stops_the_run_and_a_rerun_resumes(bench, server):
    server.queue = [server.reply, rate_limited("GenerateRequestsPerDayPerProjectPerModel-FreeTier")]
    with pytest.raises(SystemExit) as stop:
        run_extract("--limit", "3")
    assert stop.value.code  # a non-zero exit
    first, second = asked(server)
    assert outcomes(bench) == ["ok"]

    run_extract("--limit", "3")
    resumed = asked(server)
    assert resumed[0] == second and first not in resumed
    assert outcomes(bench) == ["ok", "ok", "ok"]


PAST = extract.Neighbour(code="9-9-LE24", similarity=0.8, name="past {name}", description="past text", rubros=["COMBUSTIBLES, LUBRICANTES Y ANTICORROSIVOS"])
OTHER = PAST.model_copy(update={"code": "8-8-LE24", "name": "another past tender"})


@pytest.fixture
def past(bench):
    """The same two neighbours for every bench tender, in a file as `licita neighbours` writes it."""
    path = bench / "neighbours.jsonl"
    items = cli._items(bench / "inputs.jsonl")
    extract.dump([extract.Retrieved(code=i.code, neighbours=[PAST, OTHER]) for i in items], path)
    return path


def run_with_neighbours(server):
    """The bodies sent for two tenders."""
    run_extract("--limit", "2", "--neighbours", "neighbours.jsonl")
    bodies = [r.body for r in server.requests]
    server.requests.clear()
    return bodies


def test_neighbours_reach_the_prompt_with_their_rubros(past, server):
    for body in run_with_neighbours(server):
        user = body["messages"][1]["content"]
        assert PAST.name in user and PAST.description in user and PAST.rubros[0] in user
        assert user.index(PAST.name) < user.index(OTHER.name)
        assert user.endswith("<description>d</description>")  # the tender to classify comes last


def test_silver_values_never_change_what_is_sent(bench, past, server):
    sent = run_with_neighbours(server)
    other = TenderProfile(is_works=True, rubros=["ALIMENTOS, BEBIDAS Y TABACO"], region="Tarapacá", duration_months=17.25)
    extract.dump([i.model_copy(update={"silver": other}) for i in cli._items(bench / "inputs.jsonl")], bench / "inputs.jsonl")
    shutil.rmtree(bench / "bench")
    assert len(sent) == 2 and run_with_neighbours(server) == sent


def test_changed_retrieval_starts_a_new_file(bench, past, server, monkeypatch):
    run_extract("--limit", "2")  # the plain arm keeps its own file
    assert len(asked(server)) == 2
    assert len(run_with_neighbours(server)) == 2
    assert run_with_neighbours(server) == []

    text = past.read_text("utf-8")
    for newline in ("\n", "\r\n"):  # git may check the file out with either
        past.write_bytes(text.replace("\n", newline).encode())
        assert run_with_neighbours(server) == []

    past.write_text(text.replace("past text", "new text"), "utf-8")
    assert len(run_with_neighbours(server)) == 2
    monkeypatch.setattr(extract, "WITH_NEIGHBOURS", "a new template {past_tenders} {tender}")
    assert len(run_with_neighbours(server)) == 2
    monkeypatch.setattr(extract, "RETRIEVAL", extract.RetrievalSettings(k=1))
    bodies = run_with_neighbours(server)
    assert len(bodies) == 2 and not any(OTHER.name in b["messages"][1]["content"] for b in bodies)
    assert len(list((bench / "bench/predictions").iterdir())) == 5


def test_a_tender_without_neighbours_stops_the_run(past, server):
    past.write_text(past.read_text("utf-8").split("\n", 1)[1], "utf-8")
    with pytest.raises(SystemExit) as stop:
        run_extract("--neighbours", "neighbours.jsonl")
    assert stop.value.code and server.requests == []


@pytest.mark.parametrize(
    "name, options",
    [
        ("gemini-gemini-3.5-flash-lite.0a834e50.jsonl", []),
        ("gemini-gemini-3.5-flash-lite.neighbours.47873378.jsonl", ["--neighbours", str(REPO / "bench/neighbours-2025-3.jsonl")]),
    ],
    ids=["plain", "neighbours"],
)
def test_published_run_resolves_from_its_cache(tmp_path, monkeypatch, server, name, options):
    published = REPO / "bench/predictions" / name
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_BASE_URL", os.environ["OPENAI_BASE_URL"])  # a miss must never reach the real API
    (tmp_path / "bench/predictions").mkdir(parents=True)
    shutil.copy(published, tmp_path / "bench/predictions")
    cli.main(["extract", str(REPO / "bench/inputs-2025-3.jsonl"), "--model", "gemini:gemini-3.5-flash-lite", *options])
    assert server.requests == []
    assert [p.name for p in (tmp_path / "bench/predictions").iterdir()] == [published.name]


def test_compare_repeats_without_near_duplicates(bench, past, capsys):
    first, rest = past.read_text("utf-8").split("\n", 1)
    past.write_text(first.replace("0.8", "0.9", 1) + "\n" + rest, "utf-8")
    items = cli._items(bench / "inputs.jsonl")
    right = [extract.Prediction(code=i.code, model="m", outcome="ok", profile=PROFILE) for i in items]
    extract.dump(right, bench / "right.jsonl")
    extract.dump([p.model_copy(update={"outcome": "invalid", "profile": None}) for p in right], bench / "failed.jsonl")
    cli.main(["compare", "inputs.jsonl", "right.jsonl", "failed.jsonl", "right.jsonl", "--neighbours", "neighbours.jsonl"])
    results = [line.split("  ")[-1] for line in capsys.readouterr().out.splitlines() if "(n=" in line]
    assert [r.split("(n=")[1] for r in results] == ["40)", "40)", "39)", "39)"]
    assert ["+1.000 [+1.000, +1.000]" in r for r in results] == [True, False, True, False]
