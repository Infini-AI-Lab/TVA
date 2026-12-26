#!/usr/bin/env python3
"""The credit meter: a proxy between the agents and an Anthropic-compatible endpoint that records the
tokens and the cost of every request, stops at a budget, and keeps the endpoint's key on the host.

  meter.py serve --upstream URL (--key-file FILE | --oauth-credentials FILE) --price IN,CACHED,OUT[,WRITE]
                 --ledger FILE [--budget USD] [--price-long IN,CACHED,OUT[,WRITE] --long-above N]
                 [--port N] [--bind ADDR] [--model ID] [--cost-from-usage] [--log-params] [--keep-tools]
  meter.py report LEDGER [--since ISO]

`serve` listens on ADDR:N (default 0.0.0.0:18800). The agents use `http://<host>:N/<label>` as
ANTHROPIC_BASE_URL (the label, such as `prover` or `reviewer`, tags their requests in the ledger) and
the meter's own client key as ANTHROPIC_AUTH_TOKEN or ANTHROPIC_API_KEY: a random key the meter writes
to LEDGER.client-key (mode 600) at its first start and keeps across restarts. A request without it, or
from an address outside the private ranges, is refused. The meter forwards each request to URL with the
endpoint's key from FILE, which never leaves the host.

With `--oauth-credentials FILE` (a Claude Code login, `~/.claude/.credentials.json`) the meter forwards to
Anthropic with the login's current access token instead: it reads `claudeAiOauth.accessToken` from FILE at
every request (the host's Claude Code refreshes it there), sends it as `Authorization: Bearer` and adds the
`oauth-2025-04-20` beta. The token never leaves the host either.

The cost of a request is IN, CACHED, OUT (and WRITE, default IN) dollars per million uncached input, cached
input, output (and cache-write input) tokens, read from the response's `usage` (in a stream, from its last `message_delta`, the one with the
final counts). With `--price-long`, a request whose input (uncached + cached + written) exceeds
`--long-above` tokens is priced at those rates instead. Each request is a line of LEDGER (JSON): time, label,
model, status, tokens (`in`, `cached`, `cw`, `out`), cost, duration `ms` and, for a stream, `ttft_ms` (time
to the first event); a response that consulted the server-side advisor tool also has `adv` (its calls `n`,
model, tokens and cost at `--advisor-price`, included in `cost`; `ms` then includes the advisor's time); the ledger is appended to, never rewritten, and a restarted meter counts what it holds. Once
the total reaches the budget, the meter answers every request with HTTP 402 (`billing_error`), so the
agents stop.

The endpoint caches prompts per replica, so the meter routes each label's requests to one replica: it adds
`x-session-affinity: <label>-<id>` (the id is fixed per ledger) unless the request carries one.

With `--model ID` the meter sets every request's `model` to ID, whatever the client asked for (Claude Code's
aliases and small/fast model included), so no request reaches another model. With `--cost-from-usage` (OpenRouter)
a request's cost is the `usage.cost` the endpoint reports, when it reports one (the prices then only cover a
response without it); the ledger row also has `provider`, the endpoint's `provider` field (which upstream served it).
With `--log-params` each row also has `req`: the request's `max_tokens`, `thinking`, `output_config`, `temperature`
and `context_management` (not its messages), to see what the client asks of the model.

With `--keep-tools` a Responses request that offers no tools (`tools: []`) is sent with the tools of the last request
of the same thread (label, `prompt_cache_key` and the first 8 input items: Codex's subagents share the prover's key but
not its tools) that offered some. Codex sends its compaction request without tools; on OpenRouter the tools are part
of the prompt's prefix, so that request missed the cache (~200k tokens uncached per compaction). With the tools
kept (and `tool_choice` left alone: `"none"` drops them from the prompt too) it hits the cache, and the model
still answers in text. The row's `req` then has `tools_restored`.

With `--provider P1,P2` (OpenRouter) each request carries `provider: {order: [P1, P2], allow_fallbacks: false}`:
only those endpoints serve it (OpenRouter's routing otherwise spreads requests over providers whose prices, and
cache, differ).

With `--agent-text` the messages Codex passes between agents (the brief of `spawn_agent`, `followup_task`,
`send_message`: an input item `agent_message`) are sent as text. Codex puts their payload, in plain text, in a content
part of type `encrypted_content` (decrypted by OpenAI's servers); OpenRouter drops that part, so a subagent saw only
"Message Type: NEW_TASK / Task name: ... / Payload:" and never its brief. The part becomes `input_text`.

With `--session-header NAME` a request without the header NAME gets it, valued `<label>-<id>` (the id fixed per ledger):
OpenCode Go refuses requests without `x-opencode-session`. A Go response's own account (`usage.opencode`: the share of
the plan's allowance the request drew, its list cost, the billing source) is the row's `oc`.

`report` sums a ledger by label and by model, with the output rate: output tokens per second of generation
(each stream's duration after its first event).

Standard library only.
"""
import argparse
import datetime
import hashlib
import http.server
import ipaddress
import json
import os
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request

PRIVATE = [ipaddress.ip_network(n) for n in ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
HOP = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "authorization", "x-api-key",
       "accept-encoding", "proxy-authorization", "te", "upgrade"}


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_ledger(path):
    rows = []
    if os.path.exists(path):
        for line in open(path):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def advisor_of(raw, stream):
    """The advisor's usage in a response (the server-side advisor tool): the `advisor_message` entries of
    `usage.iterations`, which the top-level counts leave out. Returns {} when the advisor was not consulted."""
    its = []
    if stream:
        for line in raw.decode("utf-8", "replace").splitlines():
            if line.startswith("data:") and '"iterations"' in line:
                try:
                    ev = json.loads(line[5:].strip())
                except ValueError:
                    continue
                u = ev.get("usage") or (ev.get("message") or {}).get("usage") or {}
                its = u.get("iterations") or its
    else:
        try:
            its = (json.loads(raw).get("usage") or {}).get("iterations") or []
        except (ValueError, AttributeError):
            its = []
    adv = [x for x in its if isinstance(x, dict) and x.get("type") == "advisor_message"]
    if not adv:
        return {}
    n = lambda k: sum(int(x.get(k) or 0) for x in adv)
    return {"n": len(adv), "model": adv[0].get("model"), "in": n("input_tokens"), "cached": n("cache_read_input_tokens"),
            "cw": n("cache_creation_input_tokens"), "out": n("output_tokens")}


def opencode_of(raw, stream):
    """OpenCode's own account of a request (Go: `usage.opencode`, in the last chunk of a stream): the share of the
    plan's allowance it drew (`allow`), its list cost and the billing source; {} when the response has none."""
    oc = None
    if stream:
        for line in raw.decode("utf-8", "replace").splitlines():
            if line.startswith("data:") and '"opencode"' in line:
                try:
                    u = json.loads(line[5:].strip()).get("usage") or {}
                except (ValueError, AttributeError):
                    continue
                oc = u.get("opencode") or oc
    else:
        try:
            oc = (json.loads(raw).get("usage") or {}).get("opencode")
        except (ValueError, AttributeError):
            oc = None
    if not isinstance(oc, dict):
        return {}
    return {"allow": oc.get("allowance"), "list": oc.get("list_cost"), "src": oc.get("billing_source")}


def openai_usage(u):
    """An OpenAI-style usage (Responses: input_tokens with input_tokens_details.cached_tokens; Chat Completions:
    prompt_tokens with prompt_tokens_details.cached_tokens), whose input counts include the cached tokens, as the
    Anthropic-style fields usage_of reads (input_tokens = uncached only)."""
    if "input_tokens_details" not in u and "prompt_tokens" not in u:
        return u
    inp = int(u.get("input_tokens", u.get("prompt_tokens")) or 0)
    cached = int((u.get("input_tokens_details") or u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return {"input_tokens": inp - cached, "cache_read_input_tokens": cached,
            "output_tokens": u.get("output_tokens", u.get("completion_tokens")), "cost": u.get("cost")}


def usage_of(raw, stream):
    """The usage a response reports: (uncached input, cached input, output) tokens, the model, cache-write tokens,
    the endpoint's own cost (OpenRouter) and the serving provider. Anthropic Messages, OpenAI Responses and Chat
    Completions responses, streamed or not."""
    u, model, prov = {}, None, None
    if stream:
        for line in raw.decode("utf-8", "replace").splitlines():
            if not line.startswith("data:"):
                continue
            try:
                ev = json.loads(line[5:].strip())
            except ValueError:
                continue
            if ev.get("type") == "message_start":
                model = (ev.get("message") or {}).get("model", model)
                prov = (ev.get("message") or {}).get("provider", prov)
                for k, v in ((ev.get("message") or {}).get("usage") or {}).items():
                    u.setdefault(k, v)
            elif ev.get("type") == "message_delta" and ev.get("usage"):
                u.update(ev["usage"])
            elif ev.get("type") in ("response.completed", "response.incomplete", "response.failed") and isinstance(
                    ev.get("response"), dict):  # OpenAI Responses
                r = ev["response"]
                u, model, prov = openai_usage(r.get("usage") or {}), r.get("model", model), r.get("provider", prov)
            elif ev.get("object") == "chat.completion.chunk":  # OpenAI Chat Completions
                model, prov = ev.get("model", model), ev.get("provider", prov)
                if ev.get("usage"):
                    u = openai_usage(ev["usage"])
    else:
        try:
            body = json.loads(raw)
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {}
        u, model, prov = openai_usage(body.get("usage") or {}), body.get("model"), body.get("provider")
    n = lambda k: int(u.get(k) or 0)
    cost = u.get("cost") if isinstance(u.get("cost"), (int, float)) else None
    return (n("input_tokens"), n("cache_read_input_tokens"), n("output_tokens"), model, n("cache_creation_input_tokens"),
            cost, prov)


class Meter:
    def __init__(self, a):
        self.upstream = a.upstream.rstrip("/")
        self.oauth = a.oauth_credentials
        self.key = open(a.key_file).read().strip() if a.key_file else None
        self.price = self.prices(a.price)
        self.price_long = self.prices(a.price_long) if a.price_long else None
        self.price_advisor = self.prices(a.advisor_price)
        self.long_above = a.long_above
        self.model = a.model
        self.cost_from_usage = a.cost_from_usage
        self.log_params = a.log_params
        self.keep_tools, self.tools = a.keep_tools, {}
        self.agent_text = a.agent_text
        self.session_header = a.session_header
        self.provider = [p for p in (a.provider or "").split(",") if p]
        self.budget = a.budget
        self.ledger = a.ledger
        kp = a.ledger + ".client-key"
        if not os.path.exists(kp):
            fd = os.open(kp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.write(fd, ("meter-" + secrets.token_urlsafe(24)).encode())
            os.close(fd)
        self.client_key = open(kp).read().strip()
        # the endpoint caches per replica: one routing key per ledger keeps an agent's prompts on one replica
        self.affinity = hashlib.sha256(os.path.abspath(a.ledger).encode()).hexdigest()[:16]
        self.lock = threading.Lock()
        self.spent = sum(r.get("cost", 0) for r in read_ledger(a.ledger))

    @staticmethod
    def prices(text):
        p = [float(x) / 1e6 for x in text.split(",")]
        return p if len(p) == 4 else p[:3] + [p[0]]

    def token(self):
        if self.oauth:
            return json.load(open(self.oauth))["claudeAiOauth"]["accessToken"]
        return self.key

    def cost(self, i, c, o, w):
        p = self.price_long if self.price_long and i + c + w > self.long_above else self.price
        return round(i * p[0] + c * p[1] + o * p[2] + w * p[3], 8)

    def record(self, row):
        with self.lock:
            self.spent += row["cost"]
            row["total"] = round(self.spent, 6)
            with open(self.ledger, "a") as f:
                f.write(json.dumps(row) + "\n")


def handler(M):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, typ, msg):
            data = json.dumps({"type": "error", "error": {"type": typ, "message": msg}}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.forward(None)

        def do_POST(self):
            self.forward(self.rfile.read(int(self.headers.get("Content-Length") or 0)))

        def forward(self, body):
            if not any(ipaddress.ip_address(self.client_address[0]) in n for n in PRIVATE):
                return self.reply(403, "permission_error", "meter: not from a private address")
            given = self.headers.get("x-api-key") or (self.headers.get("authorization") or "").removeprefix("Bearer ").strip()
            if not secrets.compare_digest(given, M.client_key):
                return self.reply(401, "authentication_error", "meter: unknown client key")
            parts = self.path.lstrip("/").split("/", 1)
            label, path = (parts[0], "/" + (parts[1] if len(parts) > 1 else "")) if parts[0] != "v1" else ("-", self.path)
            if M.spent >= M.budget:
                return self.reply(402, "billing_error", f"meter: the budget of ${M.budget:.2f} is spent")
            stream, params = False, None
            if body:
                try:
                    jb = json.loads(body)
                    stream = bool(jb.get("stream"))
                    if M.log_params and isinstance(jb, dict):
                        params = {k: jb[k] for k in ("max_tokens", "thinking", "output_config", "temperature",
                                                     "context_management", "reasoning", "max_output_tokens",
                                                     "parallel_tool_calls", "prompt_cache_key") if k in jb}
                        if isinstance(jb.get("tools"), list):  # the tool names the client offers
                            params["tools"] = [t.get("name") or (t.get("function") or {}).get("name") or t.get("type")
                                               for t in jb["tools"] if isinstance(t, dict)]
                    changed = False
                    if M.model and isinstance(jb, dict) and "model" in jb and jb["model"] != M.model:
                        jb["model"] = M.model
                        changed = True
                    if M.provider and isinstance(jb, dict) and "model" in jb:
                        jb["provider"] = {"order": M.provider, "allow_fallbacks": False}
                        changed = True
                    if M.agent_text and isinstance(jb, dict) and isinstance(jb.get("input"), list):
                        for it in jb["input"]:  # Codex's messages between agents: the payload as text
                            if isinstance(it, dict) and it.get("type") == "agent_message" \
                                    and isinstance(it.get("content"), list):
                                for part in it["content"]:
                                    if isinstance(part, dict) and part.get("type") == "encrypted_content" \
                                            and isinstance(part.get("encrypted_content"), str):
                                        part["type"], part["text"] = "input_text", part.pop("encrypted_content")
                                        changed = True
                    if M.keep_tools and isinstance(jb, dict) and isinstance(jb.get("tools"), list):
                        # A thread is known by the start of its history: Codex's subagents share the prover's
                        # prompt_cache_key but have other tools (no `collaboration`) and their own first messages.
                        head = jb.get("input")[:8] if isinstance(jb.get("input"), list) else None
                        thread = (label, jb.get("prompt_cache_key"),
                                  hashlib.sha1(json.dumps(head, sort_keys=True).encode()).hexdigest())
                        if jb["tools"]:
                            M.tools[thread] = jb["tools"]
                        elif thread in M.tools and path.split("?")[0].endswith("/responses"):
                            jb["tools"] = M.tools[thread]  # the prompt prefix the cache holds
                            changed = True
                            if params is not None:
                                params["tools_restored"] = True
                    if changed:
                        body = json.dumps(jb).encode()
                except (ValueError, AttributeError):
                    pass
            req = urllib.request.Request(M.upstream + path, data=body, method=self.command)
            for k, v in self.headers.items():
                if k.lower() not in HOP and not (M.oauth and k.lower() == "anthropic-beta"):
                    req.add_header(k, v)
            try:
                req.add_header("Authorization", f"Bearer {M.token()}")
            except (OSError, ValueError, KeyError) as e:
                return self.reply(500, "api_error", f"meter: cannot read the credentials ({type(e).__name__})")
            if M.oauth:
                beta = [b.strip() for b in (self.headers.get("anthropic-beta") or "").split(",") if b.strip()]
                if "oauth-2025-04-20" not in beta:
                    beta.append("oauth-2025-04-20")
                req.add_header("anthropic-beta", ",".join(beta))
            elif not self.headers.get("x-session-affinity"):
                req.add_header("x-session-affinity", f"{label}-{M.affinity}")
            if M.session_header and not self.headers.get(M.session_header):
                req.add_header(M.session_header, f"{label}-{M.affinity}")
            req.add_header("Accept-Encoding", "identity")
            t0, raw, status, ttft = time.time(), b"", 0, None
            try:
                resp = urllib.request.urlopen(req, timeout=900)
            except urllib.error.HTTPError as e:
                resp = e
            except (urllib.error.URLError, OSError) as e:
                M.record({"t": now(), "label": label, "path": path, "status": 0, "error": str(e)[:200],
                          "in": 0, "cached": 0, "cw": 0, "out": 0, "cost": 0.0, "ms": int(1000 * (time.time() - t0))})
                return self.reply(502, "api_error", f"meter: upstream unreachable ({str(e)[:100]})")
            status = resp.status if hasattr(resp, "status") else resp.code
            self.send_response(status)
            for k, v in resp.headers.items():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            ok_stream = stream and status == 200
            if ok_stream:
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    for line in resp:
                        if ttft is None:
                            ttft = int(1000 * (time.time() - t0))
                        raw += line
                        self.wfile.write(line)
                        self.wfile.flush()
                except OSError:
                    pass
            else:
                raw = resp.read()
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except OSError:
                    pass
            i, c, o, model, w, uc, prov = usage_of(raw, ok_stream) if status == 200 else (0, 0, 0, None, 0, None, None)
            row = {"t": now(), "label": label, "path": path, "model": model, "status": status, "stream": ok_stream,
                   "in": i, "cached": c, "cw": w, "out": o,
                   "cost": round(uc, 8) if M.cost_from_usage and uc is not None else M.cost(i, c, o, w),
                   "ms": int(1000 * (time.time() - t0))}
            if prov:
                row["provider"] = prov
            if params is not None:
                row["req"] = params
            adv = advisor_of(raw, ok_stream) if status == 200 else {}
            if adv:  # the advisor's tokens, at its own prices; `ms` then includes the advisor's time
                pa = M.price_advisor
                adv["cost"] = round(adv["in"] * pa[0] + adv["cached"] * pa[1] + adv["out"] * pa[2] + adv["cw"] * pa[3], 8)
                row["adv"] = adv
                row["cost"] = round(row["cost"] + adv["cost"], 8)
            oc = opencode_of(raw, ok_stream) if status == 200 else {}
            if oc:  # OpenCode Go: what the request drew from the plan's allowance, and its list price
                row["oc"] = oc
            if ttft is not None:
                row["ttft_ms"] = ttft
            if status != 200:
                row["error"] = raw[:200].decode("utf-8", "replace")
            M.record(row)
    return H


def report(path, since=None):
    rows = [r for r in read_ledger(path) if not since or r.get("t", "") >= since]
    if not rows:
        print("no requests")
        return
    def table(key):
        agg = {}
        for r in rows:
            a = agg.setdefault(r.get(key) or "-", [0, 0, 0, 0, 0.0, 0, 0, 0, 0])
            a[0] += 1
            a[1] += r.get("in", 0)
            a[2] += r.get("cached", 0)
            a[3] += r.get("out", 0)
            a[4] += r.get("cost", 0)
            a[5] += r.get("status") != 200
            a[6] += r.get("cw", 0)
            if r.get("ttft_ms") is not None and r.get("out"):
                a[7] += r["out"]
                a[8] += max(r["ms"] - r["ttft_ms"], 1)
        print(f"{'by ' + key:<40} {'requests':>8} {'errors':>6} {'input':>11} {'cached':>13} {'written':>11} "
              f"{'output':>11} {'out tok/s':>9} {'cost $':>9}")
        for k, a in sorted(agg.items()):
            rate = f"{1000 * a[7] / a[8]:.1f}" if a[8] else "-"
            print(f"{k[-40:]:<40} {a[0]:>8} {a[5]:>6} {a[1]:>11,} {a[2]:>13,} {a[6]:>11,} {a[3]:>11,} {rate:>9} {a[4]:>9.4f}")
    table("label")
    table("model")
    if any(r.get("provider") for r in rows):
        table("provider")
    print(f"{len(rows)} requests from {rows[0]['t']} to {rows[-1]['t']}: ${sum(r.get('cost', 0) for r in rows):.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--upstream", required=True)
    k = s.add_mutually_exclusive_group(required=True)
    k.add_argument("--key-file")
    k.add_argument("--oauth-credentials", help="a Claude Code login file; its current access token is used")
    s.add_argument("--price", required=True,
                   help="dollars per million uncached input, cached input, output (and cache-write) tokens")
    s.add_argument("--price-long", help="the same, for requests with more input than --long-above")
    s.add_argument("--long-above", type=int, default=100000)
    s.add_argument("--advisor-price", default="2,0.20,10,2.50",
                   help="the advisor tool's model, as --price (default Claude Sonnet 5.5: 2,0.20,10,2.50)")
    s.add_argument("--ledger", required=True)
    s.add_argument("--budget", type=float, default=10.0)
    s.add_argument("--port", type=int, default=18800)
    s.add_argument("--bind", default="0.0.0.0")
    s.add_argument("--model", help="the model every request is sent to (the client's choice is replaced)")
    s.add_argument("--log-params", action="store_true", help="log each request's generation parameters (`req`)")
    s.add_argument("--provider", help="OpenRouter: the providers to use, in order, comma-separated (e.g. "
                   "near-ai/fp8,fireworks/flex); no others (allow_fallbacks false)")
    s.add_argument("--session-header", help="a header to give every request that lacks it, with a stable id per label "
                   "(OpenCode Go: x-opencode-session, which it requires to route and cache)")
    s.add_argument("--agent-text", action="store_true",
                   help="send Codex's messages between agents (spawn_agent, followup_task, send_message) as text")
    s.add_argument("--keep-tools", action="store_true",
                   help="a Responses request with no tools gets the label's last tools back (Codex compaction)")
    s.add_argument("--cost-from-usage", action="store_true",
                   help="a request's cost is the endpoint's usage.cost when it reports one (OpenRouter)")
    r = sub.add_parser("report")
    r.add_argument("ledger")
    r.add_argument("--since")
    a = ap.parse_args()
    if a.cmd == "report":
        return report(a.ledger, a.since)
    M = Meter(a)
    srv = http.server.ThreadingHTTPServer((a.bind, a.port), handler(M))
    print(f"meter on {a.bind}:{a.port} -> {M.upstream}; spent ${M.spent:.4f} of ${M.budget:.2f}; "
          f"client key in {a.ledger}.client-key", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
