from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
import json
import socket
from socketserver import TCPServer
from threading import Thread

from datapilot import ollama_local
from datapilot.providers import OllamaProvider


def test_local_provider_uses_numeric_loopback_despite_proxy_environment(monkeypatch):
    model = ollama_local.DEFAULT_MODEL
    assistant = {"role": "assistant", "content": "Local reply"}
    responses = {
        "/api/tags": {"models": [{"name": model}]},
        "/api/show": {"capabilities": ["tools"]},
        "/api/chat": {"done": True, "message": assistant},
    }
    requests = []
    lookups = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            requests.append((self.command, self.path, json.loads(raw) if raw else None))
            body = json.dumps(responses[self.path]).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _reply

        def log_message(self, format, *args):
            pass

    getaddrinfo = socket.getaddrinfo
    connect = socket.socket.connect
    with TCPServer(("127.0.0.1", 0), Handler) as server:
        port = server.server_address[1]

        def test_connection(host, requested_port, *, timeout):
            assert (host, requested_port) == ("127.0.0.1", 11434)
            return HTTPConnection(host, port, timeout=timeout)

        def loopback_only(host, service, family=0, type=0, proto=0, flags=0):
            assert (host, service) == ("127.0.0.1", port)
            lookups.append((host, service))
            return getaddrinfo(host, service, family, type, proto, flags | socket.AI_NUMERICHOST)

        def connect_locally(sock, address):
            assert address == ("127.0.0.1", port)
            return connect(sock, address)

        monkeypatch.setenv("HTTP_PROXY", "http://offline-check.invalid:8080")
        monkeypatch.setenv("NO_PROXY", "")
        monkeypatch.setattr(ollama_local.http.client, "HTTPConnection", test_connection)
        monkeypatch.setattr(socket, "getaddrinfo", loopback_only)
        monkeypatch.setattr(socket.socket, "connect", connect_locally)
        serving = Thread(target=server.serve_forever, daemon=True)
        serving.start()
        try:
            reply = OllamaProvider().chat([{"role": "user", "content": "Use local data"}], [], timeout=5)
        finally:
            server.shutdown()
            serving.join()

    assert reply == assistant
    assert set(lookups) == {("127.0.0.1", port)}
    assert [(method, path) for method, path, _ in requests] == [
        ("GET", "/api/tags"), ("POST", "/api/show"), ("POST", "/api/chat"),
    ]
    assert requests[1][2] == {"model": model}
    assert requests[2][2]["model"] == model
