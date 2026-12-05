import json
import subprocess
import sys
from pathlib import Path

FAKE = r'''
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self.reply({"status": "ok"})
    def do_POST(self):
        n = int(self.headers["Content-Length"]); body = json.loads(self.rfile.read(n))
        if self.path == "/tokenize":
            return self.reply({"tokens": list(range(2000))})
        assert body["cache_prompt"] is False
        short = int(sys.argv[sys.argv.index("--short-gen") + 1]) if "--short-gen" in sys.argv else 0
        self.reply({"timings": {"prompt_n": len(body["prompt"]), "predicted_n": body["n_predict"] - short,
                                "prompt_per_second": 1000.0 + len(body["prompt"]), "predicted_per_second": 50.0 + body["n_predict"] / 128}})
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def test_wrapper_prints_bench_json(tmp_path):
    fake = tmp_path / "fake_server.py"
    fake.write_text(FAKE)
    exe = Path(__file__).resolve().parent.parent / "oref_py" / "server_bench.py"
    r = subprocess.run([sys.executable, str(exe), "--reps", "3", "--ready-timeout", "30", "--", sys.executable, str(fake)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    pp = next(e for e in out if e["n_prompt"] == 512 and e["n_gen"] == 0)
    tg = next(e for e in out if e["n_prompt"] == 0 and e["n_gen"] == 128)
    assert pp["samples_ts"] == [1512.0] * 3
    assert tg["samples_ts"] == [51.0] * 3


def test_wrapper_fails_when_server_dies(tmp_path):
    exe = Path(__file__).resolve().parent.parent / "oref_py" / "server_bench.py"
    r = subprocess.run([sys.executable, str(exe), "--ready-timeout", "10", "--", sys.executable, "-c", "import sys; sys.exit(3)"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 1
    assert "exited early" in r.stderr


def test_wrapper_fails_when_the_server_generates_fewer_tokens_than_asked(tmp_path):
    fake = tmp_path / "fake_server.py"
    fake.write_text(FAKE)
    exe = Path(__file__).resolve().parent.parent / "oref_py" / "server_bench.py"
    r = subprocess.run([sys.executable, str(exe), "--reps", "3", "--ready-timeout", "30", "--", sys.executable, str(fake), "--short-gen", "121"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 1, r.stdout
    assert "predicted_n" in r.stderr
    assert r.stdout == ""
