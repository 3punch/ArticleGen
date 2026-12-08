"""Respan Gateway provider coverage.

The gateway itself is covered by a loopback OpenAI-compatible provider: the
gateway config points at a local HTTP server, ``--provider gateway`` routes a
completion to it, an upstream HTTP 500 becomes a ``ProviderError``, and a
gateway without a provider is reported as unavailable.
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

respan_gateway = pytest.importorskip("respan_gateway")

from articlegen.llm import OfflineClient, ProviderError, _build_fallback, _split_fallback, resolve_client

PROVIDER_ENV_KEYS = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "DAHL_API_KEY",
    "GEMINI_API_KEY",
    "RESPAN_CONFIG",
    "ARTICLEGEN_GATEWAY_MODEL",
)


@pytest.fixture
def clean_env(monkeypatch):
    for key in PROVIDER_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


class _Loopback:
    """A loopback OpenAI-compatible chat-completions server."""

    def __init__(self):
        self.requests = []
        self.fail_model = None
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self))
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def base_url(self):
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def stop(self):
        self._server.shutdown()
        self._server.server_close()


def _make_handler(loopback):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("content-length", 0) or 0)
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8") or "{}")
            loopback.requests.append(body)
            if loopback.fail_model is not None and body.get("model") == loopback.fail_model:
                self.send_response(500)
                self.send_header("content-type", "application/json")
                payload = json.dumps({"error": "upstream boom"}).encode("utf-8")
            else:
                completion = {
                    "id": "chatcmpl-loopback",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": f"Loopback {body.get('model')}"},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                }
                payload = json.dumps(completion).encode("utf-8")
                self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    return Handler


@pytest.fixture
def loopback():
    server = _Loopback()
    try:
        yield server
    finally:
        server.stop()


def _write_gateway_toml(directory, base_url, name="loopback"):
    path = directory / "gateway.toml"
    path.write_text(
        f"[providers.{name}]\n"
        f'formats = ["openai-chat"]\n'
        f'base_url = "{base_url}"\n'
    )
    return path


def test_gateway_provider_routes_a_completion_to_the_loopback(clean_env, loopback, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_gateway_toml(tmp_path, loopback.base_url())

    client = resolve_client("gateway", model="loopback-model")
    assert client.available is True
    assert client.engine_name == "gateway"
    assert client.model == "loopback-model"

    response = client.complete("You are helpful.", "Hello!", max_output_tokens=64)

    assert response.text == "Loopback loopback-model"
    assert response.engine == "gateway:loopback-model"
    assert response.tokens_in == 3
    assert response.tokens_out == 2
    assert len(loopback.requests) == 1
    body = loopback.requests[0]
    assert body["model"] == "loopback-model"
    assert body["max_tokens"] == 64
    assert body["messages"] == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello!"},
    ]


def test_gateway_upstream_http_500_becomes_provider_error(clean_env, loopback, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_gateway_toml(tmp_path, loopback.base_url())
    loopback.fail_model = "loopback-model"

    client = resolve_client("gateway", model="loopback-model")
    assert client.available is True

    with pytest.raises(ProviderError) as excinfo:
        client.complete("You are helpful.", "Hello!", max_output_tokens=64)
    assert "gateway HTTP 500" in str(excinfo.value)


def test_gateway_without_a_provider_is_unavailable(clean_env, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = resolve_client("gateway")
    assert client.available is False
    assert isinstance(client, OfflineClient)


def test_gateway_without_respan_gateway_installed_is_unavailable(clean_env, monkeypatch):
    monkeypatch.setitem(sys.modules, "respan_gateway", None)
    client = resolve_client("gateway")
    assert client.available is False
    assert isinstance(client, OfflineClient)


def test_gateway_model_defaults_to_gpt_4o_mini_and_env_overrides(clean_env, loopback, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_gateway_toml(tmp_path, loopback.base_url())

    client = resolve_client("gateway")
    assert client.model == "gpt-4o-mini"

    monkeypatch.setenv("ARTICLEGEN_GATEWAY_MODEL", "env-model")
    client = resolve_client("gateway")
    assert client.model == "env-model"

    client = resolve_client("gateway", model="explicit-model")
    assert client.model == "explicit-model"
    response = client.complete("s", "u")
    assert loopback.requests[0]["model"] == "explicit-model"


def test_gateway_fallback_model_specs_stay_in_the_gateway_family(clean_env, loopback, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_gateway_toml(tmp_path, loopback.base_url())

    fam, mdl = _split_fallback("loopback-model2", "gateway")
    assert (fam, mdl) == ("gateway", "loopback-model2")
    fallback = _build_fallback(fam, mdl, "gateway", None, None, None, None, None)
    assert fallback.model == "loopback-model2"
    response = fallback.complete("s", "u")
    assert response.text == "Loopback loopback-model2"
    assert loopback.requests[-1]["model"] == "loopback-model2"

    fam, mdl = _split_fallback("anthropic:claude-opus-4-1", "gateway")
    assert (fam, mdl) == ("anthropic", "claude-opus-4-1")


def test_gateway_config_from_respan_config_env(clean_env, loopback, tmp_path, monkeypatch):
    config_path = tmp_path / "custom.toml"
    config_path.write_text(
        '[providers.loopback]\n'
        'formats = ["openai-chat"]\n'
        f'base_url = "{loopback.base_url()}"\n'
    )
    monkeypatch.setenv("RESPAN_CONFIG", str(config_path))
    monkeypatch.chdir(tmp_path)

    client = resolve_client("gateway", model="loopback-model")
    assert client.available is True
    response = client.complete("s", "u")
    assert response.text == "Loopback loopback-model"
    assert len(loopback.requests) == 1
