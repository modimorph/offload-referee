import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.request

PROMPT_TOKENS = 512
GEN_TOKENS = 128
SHORT_PROMPT_TOKENS = 16


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(port, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(port, proc, limit_s):
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            if call(port, "/health", timeout=5).get("status") == "ok":
                return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"server not ready after {limit_s} s")


def token_ids(port, count):
    ids = call(port, "/tokenize", {"content": "the quick brown fox jumps over the lazy dog " * (count // 4 + 8)})["tokens"]
    return ids[:count]


def run_once(port, prompt, n_predict, field):
    body = {"prompt": prompt, "n_predict": n_predict, "cache_prompt": False, "ignore_eos": True, "temperature": 0, "stream": False}
    t = call(port, "/completion", body)["timings"]
    return t, float(t[field])


def counted(port, prompt, n_predict, field, count_key, want):
    t, rate = run_once(port, prompt, n_predict, field)
    if t.get(count_key) != want:
        raise RuntimeError(f"server reported {count_key}={t.get(count_key)}, expected {want}")
    return rate


def measure(port, reps):
    long_prompt = token_ids(port, PROMPT_TOKENS)
    short_prompt = token_ids(port, SHORT_PROMPT_TOKENS)
    if len(long_prompt) != PROMPT_TOKENS:
        raise RuntimeError(f"tokenizer gave {len(long_prompt)} prompt tokens, expected {PROMPT_TOKENS}")
    run_once(port, short_prompt, 8, "predicted_per_second")
    pp = [counted(port, long_prompt, 1, "prompt_per_second", "prompt_n", PROMPT_TOKENS) for _ in range(reps)]
    tg = [counted(port, short_prompt, GEN_TOKENS, "predicted_per_second", "predicted_n", GEN_TOKENS) for _ in range(reps)]
    return [
        {"n_prompt": PROMPT_TOKENS, "n_gen": 0, "samples_ts": pp, "avg_ts": sum(pp) / len(pp)},
        {"n_prompt": 0, "n_gen": GEN_TOKENS, "samples_ts": tg, "avg_ts": sum(tg) / len(tg)},
    ]


def stop(proc):
    if proc.poll() is None:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        else:
            proc.kill()
    proc.wait(timeout=30)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ready-timeout", type=int, default=900)
    ap.add_argument("server", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.server[1:] if a.server and a.server[0] == "--" else a.server
    if not cmd:
        print("server_bench: no server command after --", file=sys.stderr)
        return 2
    port = free_port()
    proc = subprocess.Popen(cmd + ["--host", "127.0.0.1", "--port", str(port)], stdout=sys.stderr, stderr=sys.stderr)
    try:
        wait_ready(port, proc, a.ready_timeout)
        print(json.dumps(measure(port, a.reps)))
        return 0
    except Exception as e:
        print(f"server_bench: {e}", file=sys.stderr)
        return 1
    finally:
        stop(proc)


if __name__ == "__main__":
    sys.exit(main())
