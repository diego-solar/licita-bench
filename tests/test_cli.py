import json

import pytest

from licita_bench import cli, extract
from licita_bench.profile import BenchItem, TenderProfile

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
