#!/usr/bin/env python3
"""front.py - one endpoint in front of N single-GPU maya-ik2 replicas. Standard library only, loopback only.

  python3 front.py --port 18050 --backend 127.0.0.1:18051 --backend 127.0.0.1:18052

POST .../completions | /messages | /responses: a conversation that already has history (messages after its first user
message) goes back to the replica that served it before - that replica holds its KV cache (key: sha1 of the messages
up to and including the first user message). Any other request goes to the replica with the fewest requests in flight;
ties go to the one chosen least recently, so one-at-a-time clients alternate between the cards. A replica that refuses
the connection is skipped. Everything else (GET /v1/models, /health ...) goes to backend 0.
Bodies stream through unbuffered; the reply is delimited by closing the connection.
"""
import argparse
import hashlib
import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BACKENDS, INFLIGHT, LAST = [], [], []
STICKY, LOCK, TICK = {}, threading.Lock(), [0]
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "host", "content-length"}
ROUTED = ("/completions", "/messages", "/responses")


def pick(body: bytes, skip=()) -> int:
    key, history = None, False
    try:
        req = json.loads(body)
        msgs = req.get("messages") if isinstance(req.get("messages"), list) else req.get("input")
        if isinstance(msgs, list) and msgs:
            first_user = next((n for n, m in enumerate(msgs) if isinstance(m, dict) and m.get("role") == "user"), 0)
            head = msgs[:first_user + 1]
            key = hashlib.sha1(json.dumps([req.get("system"), head], sort_keys=True, default=str).encode()).hexdigest()
            history = len(msgs) > len(head)
    except Exception:
        pass
    with LOCK:
        i = STICKY.get(key) if history else None
        if i is None or i in skip:
            i = min((j for j in range(len(BACKENDS)) if j not in skip), key=lambda j: (INFLIGHT[j], LAST[j]))
        if key:
            if len(STICKY) > 4096:
                STICKY.clear()
            STICKY[key] = i
        TICK[0] += 1
        LAST[i] = TICK[0]
        INFLIGHT[i] += 1
    return i


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def proxy(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        routed = self.command == "POST" and self.path.split("?")[0].rstrip("/").endswith(ROUTED)
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        self.close_connection = True
        tried, i, conn, resp = [], None, None, None
        try:
            while resp is None:
                i = pick(body, tried) if routed else None
                host, port = BACKENDS[i or 0]
                conn = http.client.HTTPConnection(host, port, timeout=7200)
                try:
                    conn.request(self.command, self.path, body=body if body else None, headers=headers)
                    resp = conn.getresponse()
                except ConnectionRefusedError:       # this replica is down: the next one, if any is left
                    conn.close()
                    if i is None:
                        raise
                    with LOCK:
                        INFLIGHT[i] -= 1
                    tried.append(i)
                    i = None
                    if len(tried) == len(BACKENDS):
                        raise
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.send_header("X-Maya-Replica", str(i or 0))
            self.end_headers()
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass                      # the client went away: closing the backend connection cancels the request
        except Exception as e:        # no backend answered, or one broke off
            try:
                self.send_error(502, f"front.py: {e!r}")
            except Exception:
                pass
        finally:
            if conn is not None:
                conn.close()
            if i is not None:
                with LOCK:
                    INFLIGHT[i] -= 1

    do_GET = do_POST = do_DELETE = do_OPTIONS = proxy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=18050)
    ap.add_argument("--backend", action="append", required=True, help="host:port, once per replica")
    a = ap.parse_args()
    for b in a.backend:
        host, port = b.rsplit(":", 1)
        BACKENDS.append((host, int(port)))
        INFLIGHT.append(0)
        LAST.append(0)
    ThreadingHTTPServer.request_queue_size = 128
    print(f"front.py: 127.0.0.1:{a.port} -> {BACKENDS}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
