"""Spacing, backoff and the request cap, on a fake clock. No test here waits or makes a request."""

import io
import json
import urllib.error
from email.message import Message

import pytest

from licita_bench import cli, extract
from licita_bench.extract import QuotaExhausted, backend, load_predictions, run
from licita_bench.profile import BenchItem, TenderProfile

PROFILE = TenderProfile(is_works=False, rubros=["PRODUCTOS DE PAPEL"], region="Maule", duration_months=None)
REPLY = {"choices": [{"message": {"content": PROFILE.model_dump_json()}, "finish_reason": "stop"}]}
FLASH_LITE = "gemini:gemini-3.5-flash-lite"
PER_MINUTE = '{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}'


def tenders(n):
    return [BenchItem(code=str(i), name=f"tender {i}", description="d", silver=PROFILE) for i in range(n)]


def http_error(status, body="", retry_after=None):
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError("http://test", status, "error", headers, io.BytesIO(body.encode()))


class Api:
    """Stands in for both the model server and `time`: `errors` are raised first, then every request succeeds after
    `latency` seconds. `sent` holds the clock time of each request, and sleeping only moves the clock."""

    def __init__(self):
        self.now, self.latency = 1000.0, 0.0
        self.errors, self.sent, self.sleeps = [], [], []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def urlopen(self, request, timeout):
        self.sent.append(self.now)
        if self.errors:
            raise self.errors.pop(0)
        self.now += self.latency
        return io.BytesIO(json.dumps(REPLY).encode())


@pytest.fixture
def api(monkeypatch):
    api = Api()
    monkeypatch.setattr(extract, "time", api)
    monkeypatch.setattr(extract.urllib.request, "urlopen", api.urlopen)
    monkeypatch.setattr(extract.random, "uniform", lambda low, high: low)  # no jitter
    return api


@pytest.mark.parametrize("spec, rpm", [(FLASH_LITE, 15), ("gemini:gemini-3.8-flash", 5), ("gemini:unlisted", 5)])
def test_a_gemini_run_stays_under_the_requests_per_minute_even_with_retries(api, tmp_path, spec, rpm):
    api.errors = [http_error(503, retry_after="0") for _ in range(3)]
    assert run(tenders(16), backend(spec), tmp_path / "p.jsonl") == 16
    assert len(api.sent) == 19
    assert max(sum(t <= s <= t + 60 for s in api.sent) for t in api.sent) <= rpm


def test_slow_replies_are_not_delayed_further(api, tmp_path):
    api.latency = 5.0
    run(tenders(5), backend(FLASH_LITE), tmp_path / "p.jsonl")
    assert api.sleeps == []


def test_a_full_flash_lite_run_takes_about_21_minutes(api, tmp_path):
    api.latency = 2.0
    run(tenders(300), backend(FLASH_LITE), tmp_path / "p.jsonl")
    assert 21 * 60 < api.now - 1000 < 22 * 60


@pytest.mark.parametrize(
    "error, wait",
    [
        (lambda: http_error(429, '[{"error": {"details": [{"retryDelay": "37.5s"}]}}]'), 37.5),
        (lambda: http_error(503, retry_after="20"), 20.0),
        (lambda: http_error(503, retry_after="Wed, 21 Oct 2026 07:28:00 GMT"), 5.0),
        (lambda: http_error(503), 5.0),
    ],
    ids=["retryDelay", "Retry-After", "Retry-After-date", "no-hint"],
)
def test_backoff_waits_as_long_as_the_server_asks_and_jitter_only_adds(api, monkeypatch, error, wait):
    for jitter in (1, 1.25):
        monkeypatch.setattr(extract.random, "uniform", lambda low, high: {1: low, 1.25: high}[jitter])
        api.errors, api.sleeps = [error()], []
        assert backend("openai:m")(tenders(1)[0]).outcome == "ok"
        assert api.sleeps == [wait * jitter]


def test_a_503_that_does_not_clear_is_recorded_after_three_retries_and_the_run_goes_on(api, tmp_path):
    api.errors = [http_error(503, "overloaded") for _ in range(4)]
    out = tmp_path / "p.jsonl"
    run(tenders(2), backend("openai:m"), out)
    assert api.sleeps == [5.0, 10.0, 20.0]
    assert [(p.outcome, p.error) for p in load_predictions(out).values()] == [("api_error", "503: overloaded"), ("ok", None)]


@pytest.mark.parametrize("retry_after, requests", [(None, 4), ("3600", 1)], ids=["retries-run-out", "wait-too-long"])
def test_a_429_that_does_not_clear_stops_the_run_instead_of_trying_the_next_tender(api, tmp_path, retry_after, requests):
    api.errors = [http_error(429, PER_MINUTE, retry_after) for _ in range(requests)]
    out = tmp_path / "p.jsonl"
    with pytest.raises(QuotaExhausted, match=f"HTTP 429 after {requests - 1} retries"):
        run(tenders(2), backend(FLASH_LITE), out)
    assert len(api.sent) == requests and load_predictions(out) == {}


def test_a_run_sends_at_most_the_daily_limit_and_a_rerun_resumes(api, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    extract.dump(tenders(22), tmp_path / "inputs.jsonl")
    api.errors = [http_error(503)]  # counts against the quota, so 19 tenders fit in 20 requests
    command = ["extract", "inputs.jsonl", "--model", "gemini:gemini-3.8-flash"]
    with pytest.raises(SystemExit, match="cap of 20 requests"):
        cli.main(command)
    assert len(api.sent) == 20
    cli.main(command)
    assert capsys.readouterr().out.startswith("3 model calls")


@pytest.mark.parametrize("spec", ["ollama:m", "llamacpp:m", "openai:m"])
def test_other_providers_are_not_spaced_or_capped(api, tmp_path, spec):
    assert run(tenders(600), backend(spec), tmp_path / "p.jsonl") == 600
    assert api.sleeps == []
