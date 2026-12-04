import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import licita_bench
from licita_bench.contracts import RUBROS
from licita_bench.extract import backend, filename, predict_anthropic
from licita_bench.profile import BenchItem, TenderProfile

PROFILE = TenderProfile(is_works=False, rubros=["PRODUCTOS DE PAPEL"], region="Maule", duration_months=None)
ITEM = BenchItem(code="a", name="Resmas de papel", description="Compra de papel carta", silver=PROFILE)


def client_returning(stop_reason, parsed):
    response = SimpleNamespace(
        stop_reason=stop_reason,
        parsed_output=parsed,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )
    return SimpleNamespace(messages=SimpleNamespace(parse=lambda **_: response))


def test_complete_response_is_ok():
    pred = predict_anthropic(client_returning("end_turn", PROFILE), "m", ITEM)
    assert pred.outcome == "ok" and pred.profile == PROFILE


def test_truncated_response_is_invalid_not_ok():
    pred = predict_anthropic(client_returning("max_tokens", None), "m", ITEM)
    assert pred.outcome == "invalid" and pred.profile is None
    assert "max_tokens" in pred.error


def test_refusal_is_its_own_outcome():
    assert predict_anthropic(client_returning("refusal", None), "m", ITEM).outcome == "refusal"


@pytest.fixture
def server(monkeypatch):
    """A loopback OpenAI-compatible endpoint that records requests and returns `stub.reply`."""
    stub = SimpleNamespace(requests=[], reply=(200, {}))

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            stub.requests.append(SimpleNamespace(path=self.path, headers=dict(self.headers), body=body))
            status, payload = stub.reply
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_port}/v1"
    monkeypatch.setenv("OLLAMA_BASE_URL", url)
    monkeypatch.setenv("LLAMACPP_BASE_URL", url)
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    yield stub
    httpd.shutdown()
    httpd.server_close()


def completion(content, finish_reason="stop", refusal=None):
    message = {"role": "assistant", "content": content, "refusal": refusal}
    return {"choices": [{"message": message, "finish_reason": finish_reason}], "usage": {"prompt_tokens": 900, "completion_tokens": 40}}


def test_ollama_request_carries_model_schema_and_rubro_names(server):
    server.reply = (200, completion(PROFILE.model_dump_json()))
    pred = backend("ollama:qwen2.5:3b")(ITEM)
    assert pred.outcome == "ok" and pred.profile == PROFILE
    assert (pred.input_tokens, pred.output_tokens) == (900, 40)
    [req] = server.requests
    assert req.path == "/v1/chat/completions"
    assert req.body["model"] == "qwen2.5:3b"
    assert 1240 < req.body["max_tokens"] <= 4096  # room for all 58 rubros, but a runaway stays short on CPU
    assert req.body["temperature"] == 0  # a cached row must be reproducible
    assert "Authorization" not in req.headers
    schema = req.body["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["rubros"]["items"]["enum"] == list(RUBROS)
    system, user = req.body["messages"]
    assert all(rubro in system["content"] for rubro in RUBROS)
    assert ITEM.name in user["content"] and ITEM.description in user["content"]


def test_openai_sends_key_and_completion_token_cap(server):
    server.reply = (200, completion(PROFILE.model_dump_json()))
    backend("openai:gpt-test")(ITEM)
    [req] = server.requests
    assert req.headers["Authorization"] == "Bearer sk-test"
    assert "max_completion_tokens" in req.body and "max_tokens" not in req.body
    assert "temperature" not in req.body  # some OpenAI reasoning models reject it


def test_llamacpp_sends_local_options_and_optional_key(server, monkeypatch):
    monkeypatch.setenv("LLAMACPP_API_KEY", "lk-test")  # llama-server --api-key
    server.reply = (200, completion(PROFILE.model_dump_json()))
    pred = backend("llamacpp:qwen2.5-3b")(ITEM)
    assert pred.outcome == "ok" and pred.model == "qwen2.5-3b"
    [req] = server.requests
    assert req.path == "/v1/chat/completions"
    assert req.headers["Authorization"] == "Bearer lk-test"
    assert 1240 < req.body["max_tokens"] <= 4096 and req.body["temperature"] == 0
    assert req.body["response_format"]["json_schema"]["schema"]["properties"]["rubros"]["items"]["enum"] == list(RUBROS)


OUT_OF_ENUM = json.dumps({"is_works": False, "rubros": ["NOT A RUBRO"], "region": None, "duration_months": None})


@pytest.mark.parametrize(
    "reply, outcome",
    [
        ((200, completion('{"is_works": false, "rub', finish_reason="length")), "invalid"),
        ((200, completion(OUT_OF_ENUM)), "invalid"),
        ((200, completion("Sure, here is the profile.")), "invalid"),
        ((200, completion(None, refusal="I can't help with that.")), "refusal"),
        ((200, completion(None, finish_reason="content_filter")), "refusal"),
        ((500, {"error": "model crashed"}), "api_error"),
    ],
    ids=["truncated", "out-of-enum", "not-json", "refusal", "content-filter", "http-500"],
)
def test_chat_outcomes(server, reply, outcome):
    server.reply = reply
    pred = backend("ollama:qwen2.5:3b")(ITEM)
    assert pred.outcome == outcome and pred.profile is None


@pytest.mark.parametrize("spec", ["qwen2.5:3b", "ollama:", "anthropic", "gemini:gemini-pro"])
def test_bad_spec_is_rejected(spec):
    with pytest.raises(ValueError):
        backend(spec)


def test_prediction_filenames_are_portable():
    assert filename("ollama:qwen2.5:3b") == "ollama-qwen2.5-3b.jsonl"
    assert filename("anthropic:claude-opus-5-5") == "anthropic-claude-opus-5-5.jsonl"
    assert not set(filename("openai:Qwen/Qwen2.5-7B-Instruct")) & set(':/\\')


def test_local_run_needs_no_anthropic_package():
    code = "import sys; sys.modules['anthropic'] = None\nfrom licita_bench import cli, evaluate, extract\nextract.backend('ollama:qwen2.5:3b')"
    env = {**os.environ, "PYTHONPATH": str(Path(licita_bench.__file__).parents[1])}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
