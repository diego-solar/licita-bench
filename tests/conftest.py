import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest


@pytest.fixture
def server(monkeypatch):
    """A loopback OpenAI-compatible endpoint that records requests. It returns `stub.queue` in order, then `stub.reply`."""
    stub = SimpleNamespace(requests=[], queue=[], reply=(200, {}))

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            stub.requests.append(SimpleNamespace(path=self.path, headers=dict(self.headers), body=body))
            status, payload, *headers = stub.queue.pop(0) if stub.queue else stub.reply
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for name, value in (headers[0] if headers else {}).items():
                self.send_header(name, value)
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
