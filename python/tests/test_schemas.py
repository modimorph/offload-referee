import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parents[2]
SCHEMAS = ROOT / "schemas"
FX = ROOT / "fixtures" / "demo"


def load(p):
    return json.loads(p.read_text())


@pytest.fixture(scope="module")
def registry():
    docs = {p.name: load(p) for p in SCHEMAS.glob("*.schema.json")}
    reg = Registry().with_resources((d["$id"], Resource.from_contents(d)) for d in docs.values())
    return docs, reg


def validator(registry, name):
    docs, reg = registry
    schema = docs[name]
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, registry=reg)


def jsonl(name):
    return [json.loads(x) for x in (FX / name).read_text().splitlines() if x.strip()]


def assert_valid(v, doc):
    errs = sorted(v.iter_errors(doc), key=str)
    assert not errs, [e.message for e in errs[:5]]


def test_manifest(registry):
    assert_valid(validator(registry, "manifest.schema.json"), load(FX / "manifest.json"))


@pytest.mark.parametrize(
    "schema,fixture",
    [
        ("measurement.schema.json", "measurements.jsonl"),
        ("result.schema.json", "expected-results.jsonl"),
        ("recommend.schema.json", "expected-recommend.jsonl"),
    ],
)
def test_jsonl(registry, schema, fixture):
    v = validator(registry, schema)
    for doc in jsonl(fixture):
        assert_valid(v, doc)


def test_score(registry):
    assert_valid(validator(registry, "score.schema.json"), load(FX / "expected-score.json"))


def test_static_offload_row_needs_n_cpu_moe(registry):
    v = validator(registry, "row.schema.json")
    row = dict(load(FX / "manifest.json")["rows"][2])
    row["flags"] = {**row["flags"], "n_cpu_moe": None}
    assert list(v.iter_errors(row))


def test_manifest_defs_equal_standalone_schemas():
    m = load(SCHEMAS / "manifest.schema.json")
    for name in ("row", "prediction"):
        alone = load(SCHEMAS / f"{name}.schema.json")
        for k in ("$schema", "$id", "title"):
            alone.pop(k)
        assert m["$defs"][name] == alone


def test_registered_predictor_files(registry):
    assert_valid(validator(registry, "card.schema.json"), load(ROOT / "cards/rtx4090.json"))
    assert_valid(validator(registry, "candidates.schema.json"), load(FX / "expected-candidates.json"))
    for row in jsonl("expected-predict-budget.jsonl"):
        assert_valid(validator(registry, "prediction.schema.json"), row)


def test_card_accepts_the_optional_cpu_thread_scale(registry):
    card = load(ROOT / "cards/rtx4090.json")
    card["card"]["cpu_thread_scale"] = {"t16P": 1.1, "t8": 1.05}
    card["provenance"]["cpu_thread_scale"] = {"kind": "measured", "source": "own llama-bench thread sweep", "date": "2026-12-06"}
    assert_valid(validator(registry, "card.schema.json"), card)
    card["card"]["cpu_thread_scale"] = {"sixteen": 1.1}
    assert list(validator(registry, "card.schema.json").iter_errors(card))
