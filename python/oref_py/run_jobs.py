import argparse
import datetime
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

SMI_FIELDS = "name,memory.used,utilization.gpu"


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def smi_query(smi):
    out = subprocess.run([smi, f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    name, used, util = [x.strip() for x in out.stdout.splitlines()[0].split(",")]
    return name, float(used), float(util)


def smi_report(smi, dest):
    out = subprocess.run([smi, "-q", "-d", "PERFORMANCE,CLOCK,POWER,TEMPERATURE"], capture_output=True, text=True, check=True)
    dest.write_text(out.stdout)


def load_jobs(queue_dir):
    jobs = [json.loads(p.read_text()) for p in sorted(Path(queue_dir).glob("*.job.json"))]
    return sorted(jobs, key=lambda j: j["seq"])


def run_one(job, results_dir, smi):
    out_dir = Path(results_dir) / job["result_dir"]
    if (out_dir / "result.json").exists():
        return "skipped"
    out_dir.mkdir(parents=True, exist_ok=True)
    name, used, util = smi_query(smi)
    smi_report(smi, out_dir / "smi-before.txt")
    start, t0 = utc_now(), time.monotonic()
    try:
        proc = subprocess.run(job["argv"], capture_output=True, text=True, timeout=job.get("timeout_s", 1800))
        code, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        code, stdout, stderr = 124, e.stdout or "", f"timeout after {job.get('timeout_s')} s"
    except FileNotFoundError as e:
        code, stdout, stderr = 127, "", str(e)
    wall = round(time.monotonic() - t0, 3)
    end = utc_now()
    smi_report(smi, out_dir / "smi-after.txt")
    result = {
        "schema": "oref.queue_result/v1", "job_id": job["job_id"], "row_id": job["row_id"], "freeze_id": job["freeze_id"],
        "freeze_sha": job["freeze_sha"], "start_utc": start, "end_utc": end, "wall_s": wall, "exit_code": code,
        "command": " ".join(job["argv"]), "stderr_tail": stderr[-2000:], "gpu_name": name,
        "gate": {"pre_gpu_util": util, "pre_mem_used_mib": used},
        "vram": {"shared_before_mib": 0.0, "shared_after_mib": 0.0, "spill": False},
    }
    try:
        json.loads(stdout)
        engine = stdout.encode()
        (out_dir / "engine.json").write_bytes(engine)
        result["engine_sha256"] = hashlib.sha256(engine).hexdigest()
        result["raw_path"] = f"{job['result_dir']}/engine.json"
    except ValueError:
        pass
    (out_dir / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return f"exit {code} in {wall} s"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m oref_py.run_jobs")
    ap.add_argument("--queue-dir", required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--nvidia-smi", default="nvidia-smi")
    ap.add_argument("--allow-non-linux", action="store_true")
    a = ap.parse_args(argv)
    if not sys.platform.startswith("linux") and not a.allow_non_linux:
        print("run_jobs: shared-memory spill is only ruled out on Linux; pass --allow-non-linux to run anyway", file=sys.stderr)
        return 2
    for job in load_jobs(a.queue_dir):
        print(f"{job['job_id']}: {run_one(job, a.results_dir, a.nvidia_smi)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
