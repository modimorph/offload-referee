import json
import struct

import pytest

from oref_py import moe_cache_replay as R

MIB = 1 << 20


def write_trace(path, seq, n_layer=1, n_expert=4):
    head = b"MCT1" + struct.pack("<3I", n_layer, 1, 1)
    head += struct.pack("<3I", 0, n_expert, 1) + struct.pack("<I", 0)
    head += struct.pack("<2d", 1.0, 1.0) + struct.pack("<3Q", 100 * MIB, 100 * MIB, 1)
    head += struct.pack("<I", 1) + struct.pack("<Q", MIB)
    body = b"".join(struct.pack("<3i", 0, 1, 1) + struct.pack("<i", e) for e in seq)
    path.write_bytes(head + body)
    return path


def test_two_slot_lru_by_hand(tmp_path):
    t = R.read_trace(write_trace(tmp_path / "t.mct1", [0, 1, 0, 2, 0, 1]))
    r = R.replay(t, 3, 0.0, requests=2, n_predict=3, skip_requests=1)
    assert r["n_slots"] == [2]
    assert r["whole_trace"] == {"hits": 2, "misses": 4, "cpu": 0, "uploaded_mib": 4.0}
    assert r["tokens_counted"] == 3
    assert r["up_bytes_per_token"] == pytest.approx(2 * MIB / 3)
    assert r["hit_rate"] == pytest.approx(1 / 3)


def test_cache_holding_all_experts_hits_after_warmup(tmp_path):
    t = R.read_trace(write_trace(tmp_path / "t.mct1", [0, 1, 2, 3] * 2))
    r = R.replay(t, 5, 0.0, requests=2, n_predict=4, skip_requests=1)
    assert r["n_slots"] == [4]
    assert r["up_bytes_per_token"] == 0.0
    assert r["hit_rate"] == 1.0


def test_rows_mode_matches_trace_by_model_and_depth(tmp_path):
    p = write_trace(tmp_path / "t.mct1", [0, 1, 0, 2, 0, 1])
    sha = R.read_trace(p).sha256
    index = {"traces": [{"model": "m", "prompt_tokens": 512, "n_predict": 3, "requests": 2, "file": "t.mct1", "sha256": sha}]}
    rows = [{"row_id": "A", "model": "m", "regime": "moe_cache", "flags": {"moe_cache_mib": 3, "n_cpu_moe": 1, "extra": []}},
            {"row_id": "B", "model": "m", "regime": "moe_cache", "flags": {"moe_cache_mib": 3, "n_cpu_moe": 1, "extra": ["-d", "16384"]}},
            {"row_id": "C", "model": "m", "regime": "dense", "flags": {"extra": []}}]
    out, missing = R.replay_rows(rows, index, str(tmp_path))
    assert [o["row_id"] for o in out] == ["A"] and missing == ["B"]
    assert json.loads(json.dumps(out[0]))["trace_sha256"] == sha


def test_sha_mismatch_is_refused(tmp_path):
    write_trace(tmp_path / "t.mct1", [0, 1])
    index = {"traces": [{"model": "m", "prompt_tokens": 512, "n_predict": 1, "requests": 2, "file": "t.mct1", "sha256": "0" * 64}]}
    rows = [{"row_id": "A", "model": "m", "regime": "moe_cache", "flags": {"moe_cache_mib": 3, "n_cpu_moe": 1, "extra": []}}]
    with pytest.raises(ValueError):
        R.replay_rows(rows, index, str(tmp_path))


def test_rows_mode_reads_the_cpu_share_flag(tmp_path):
    p = write_trace(tmp_path / "t.mct1", [0, 1, 0, 2, 0, 1])
    index = {"traces": [{"model": "m", "prompt_tokens": 512, "n_predict": 3, "requests": 2, "file": "t.mct1", "sha256": R.read_trace(p).sha256}]}
    rows = [{"row_id": "A", "model": "m", "regime": "moe_cache", "flags": {"moe_cache_mib": 3, "n_cpu_moe": 1, "extra": ["--moe-cache-cpu-share", "0.50"]}}]
    out, _ = R.replay_rows(rows, index, str(tmp_path))
    assert out[0]["share"] == 0.5


def write_batches(path, batches, n_expert=4):
    head = b"MCT1" + struct.pack("<3I", 1, 1, 1)
    head += struct.pack("<3I", 0, n_expert, 1) + struct.pack("<I", 0)
    head += struct.pack("<2d", 1.0, 1.0) + struct.pack("<3Q", 100 * MIB, 100 * MIB, 1)
    head += struct.pack("<I", 1) + struct.pack("<Q", MIB)
    body = b"".join(struct.pack("<3i", 0, 1, len(b)) + struct.pack(f"<{len(b)}i", *b) for b in batches)
    path.write_bytes(head + body)
    return path


def test_prompt_tail_batches_split_requests_and_are_not_counted(tmp_path):
    batches = [[3, 3], [0, 1, 2, 3], [0], [1], [3, 3, 3, 3], [0], [2]]
    t = R.read_trace(write_batches(tmp_path / "t.mct1", batches))
    r = R.replay(t, 3, 0.0, requests=2, n_predict=3, skip_requests=1)
    assert r["decode_run_lengths"] == [2, 2]
    assert r["tokens_counted"] == 2
    assert r["up_bytes_per_token"] == pytest.approx(MIB / 2)


def test_row_with_traced_layers_on_gpu_is_refused(tmp_path):
    p = write_trace(tmp_path / "t.mct1", [0, 1, 0, 2, 0, 1])
    index = {"traces": [{"model": "m", "prompt_tokens": 512, "n_predict": 3, "requests": 2, "file": "t.mct1", "sha256": R.read_trace(p).sha256}]}
    rows = [{"row_id": "A", "model": "m", "regime": "moe_cache", "flags": {"moe_cache_mib": 3, "n_cpu_moe": 0, "extra": []}}]
    with pytest.raises(ValueError):
        R.replay_rows(rows, index, str(tmp_path))
