use super::{Fail, read_json};
use oref_core::{canon, offload, types::*};
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path};

pub const DEFAULT: &str = "offload_budget@1";
pub const NO_REPLAY: &str = "no --cache-replay line for this moe_cache row: uniform hit-rate fallback, not the frozen replayed cache term";
pub const CARD: &[u8] = include_bytes!("../../../cards/rtx4090.json");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CardFile {
    pub schema: String,
    pub card: offload::Card,
    provenance: BTreeMap<String, Origin>,
    pub observations: Vec<Observation>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Origin {
    kind: String,
    source: String,
    date: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    pub header_sha256: String,
    pub flags: Flags,
    pub tg128: f64,
    pub pp512: f64,
    pub source: String,
}

pub fn card(path: Option<&Path>) -> Result<CardFile, Fail> {
    let doc: CardFile = match path {
        Some(p) => read_json(p)?.0,
        None => serde_json::from_slice(CARD).map_err(|e| Fail::Invalid(e.to_string()))?,
    };
    if doc.schema != "oref.card/v1"
        || doc.card.vram_capacity_bytes <= doc.card.vram_reserved_bytes
        || doc.card.vram_reserved_bytes < 0.0
    {
        return Err(Fail::Invalid(
            "invalid card schema or VRAM capacity/reserve".into(),
        ));
    }
    let tiers = serde_json::json!(&doc.card);
    let fields = tiers.as_object().expect("card serializes as an object");
    if doc.provenance.len() != fields.len() - 1
        || fields.keys().filter(|k| *k != "source").any(|k| {
            doc.provenance.get(k).is_none_or(|origin| {
                origin.source.is_empty()
                    || origin.date.is_empty()
                    || !matches!(
                        origin.kind.as_str(),
                        "measured" | "specification" | "reported" | "prior"
                    )
            })
        })
    {
        return Err(Fail::Invalid(
            "card tiers need provenance with kind, source and date".into(),
        ));
    }
    if doc.observations.iter().any(|o| {
        o.header_sha256.len() != 64
            || !o
                .header_sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || o.source.is_empty()
            || o.tg128 <= 0.0
            || o.pp512 <= 0.0
    }) {
        return Err(Fail::Invalid("invalid measured observation in card".into()));
    }
    Ok(doc)
}

pub struct Evaluation {
    pub features: offload::Features,
    pub tg128: Option<f64>,
    pub pp512: Option<f64>,
}

pub struct CacheInputs<'a> {
    pub replay: Option<&'a offload::CacheReplay>,
    pub overlap: bool,
}

pub struct Entry {
    pub key: &'static str,
    pub defaults: &'static [u8],
    pub uses_cache_replay: bool,
    pub evaluate: fn(&Row, &offload::Geometry, &offload::Params, &CacheInputs) -> Result<Evaluation, String>,
}

pub const REGISTRY: &[Entry] = &[
    Entry {
        key: DEFAULT,
        defaults: include_bytes!("../../../predictors/offload_budget-v1.json"),
        uses_cache_replay: false,
        evaluate: budget_v1,
    },
    Entry {
        key: "offload_budget@2",
        defaults: include_bytes!("../../../predictors/offload_budget-v2.json"),
        uses_cache_replay: true,
        evaluate: budget_v2,
    },
    Entry {
        key: "offload_budget@3",
        defaults: include_bytes!("../../../predictors/offload_budget-v3.json"),
        uses_cache_replay: true,
        evaluate: budget_v2,
    },
];

fn budget_v1(
    row: &Row,
    geometry: &offload::Geometry,
    params: &offload::Params,
    _cache: &CacheInputs,
) -> Result<Evaluation, String> {
    let features = offload::features(row, geometry, params, None)?;
    Ok(Evaluation {
        tg128: offload::tok_s(&features, params, Metric::Tg128),
        pp512: offload::tok_s(&features, params, Metric::Pp512),
        features,
    })
}

fn budget_v2(
    row: &Row,
    geometry: &offload::Geometry,
    params: &offload::Params,
    cache: &CacheInputs,
) -> Result<Evaluation, String> {
    let features = offload::features(row, geometry, params, cache.replay)?;
    Ok(Evaluation {
        tg128: offload::tok_s_mode(&features, params, Metric::Tg128, cache.overlap),
        pp512: offload::tok_s_mode(&features, params, Metric::Pp512, cache.overlap),
        features,
    })
}

pub struct Predictor<'a> {
    pub entry: &'a Entry,
    pub params: offload::Params,
    pub sha: String,
    replays: Vec<offload::CacheReplay>,
    overlap: bool,
}

impl<'a> Predictor<'a> {
    pub fn load(
        registry: &'a [Entry],
        key: &str,
        params_path: Option<&Path>,
        card: Option<&offload::Card>,
    ) -> Result<Self, Fail> {
        let entry = registry
            .iter()
            .find(|e| e.key == key)
            .ok_or_else(|| Fail::Invalid(format!("unknown predictor {key}")))?;
        let (mut params, raw): (offload::Params, _) = match params_path {
            Some(p) => read_json(p)?,
            None => (
                serde_json::from_slice(entry.defaults).map_err(|e| Fail::Invalid(e.to_string()))?,
                entry.defaults.to_vec(),
            ),
        };
        let mut sha = canon::sha256_hex(&raw);
        let card = card.map(|c| offload::Card { cpu_expert_gb_s: c.cpu_expert_gb_s.or(params.card.cpu_expert_gb_s), ..c.clone() });
        if let Some(c) = card
            && params.card != c
        {
            params.card = c;
            sha = canon::sha256_hex(canon::to_string(&serde_json::json!(params)).as_bytes());
        }
        offload::validate_params(&params).map_err(Fail::Invalid)?;
        Ok(Self { entry, params, sha, replays: Vec::new(), overlap: false })
    }

    pub fn with_cache(mut self, replays: Vec<offload::CacheReplay>, mode: Option<&str>) -> Result<Self, Fail> {
        if !replays.is_empty() && !self.entry.uses_cache_replay {
            return Err(Fail::Invalid(format!("predictor {} takes no --cache-replay", self.entry.key)));
        }
        self.overlap = match mode.unwrap_or("roofline") {
            "roofline" => false,
            "roofline_overlap" if self.entry.uses_cache_replay => true,
            m => return Err(Fail::Invalid(format!("predictor {} has no mode {m:?}", self.entry.key))),
        };
        self.replays = replays;
        Ok(self)
    }

    pub fn falls_back(&self, e: &Evaluation) -> bool {
        self.entry.uses_cache_replay && e.features.breakdown.cache_source.as_deref() == Some("uniform")
    }

    pub fn evaluate(&self, row: &Row, geometry: &offload::Geometry) -> Result<Evaluation, Fail> {
        let cache = CacheInputs { replay: self.replays.iter().find(|x| x.row_id == row.row_id), overlap: self.overlap };
        (self.entry.evaluate)(row, geometry, &self.params, &cache).map_err(Fail::Invalid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cli, run};
    use clap::Parser;
    use std::{fs, path::PathBuf};

    #[test]
    fn v2_keeps_its_cpu_expert_tier_under_the_default_card() {
        let card = card(None).unwrap();
        let p = Predictor::load(REGISTRY, "offload_budget@2", None, Some(&card.card)).unwrap();
        assert_eq!(p.params.card.cpu_expert_gb_s, Some(35.0));
        assert_eq!(p.sha, canon::sha256_hex(REGISTRY[1].defaults));
        let v1 = Predictor::load(REGISTRY, DEFAULT, None, Some(&card.card)).unwrap();
        assert_eq!(v1.params.card.cpu_expert_gb_s, None);
        assert_eq!(v1.sha, canon::sha256_hex(REGISTRY[0].defaults));
    }

    #[test]
    fn both_commands_dispatch_a_second_entry() {
        let registry = [
            Entry { ..REGISTRY[0] },
            Entry {
                key: "dummy@2",
                defaults: REGISTRY[0].defaults,
                uses_cache_replay: false,
                evaluate: |row, g, p, _| {
                    Ok(Evaluation {
                        features: offload::features(row, g, p, None)?,
                        tg128: Some(17.0),
                        pp512: Some(23.0),
                    })
                },
            },
        ];
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let fx = root.join("fixtures/demo");
        let out = std::env::temp_dir().join(format!("oref-dummy-{}.json", std::process::id()));
        let invoke = |args: &[&str]| {
            let cmd =
                Cli::try_parse_from(["oref"].into_iter().chain(args.iter().copied()).chain([
                    "--predictor",
                    "dummy@2",
                    "--out",
                    out.to_str().unwrap(),
                ]))
                .unwrap()
                .cmd;
            run(cmd, &registry).unwrap();
            fs::read_to_string(&out).unwrap()
        };
        let pred = invoke(&[
            "predict",
            "--rows",
            fx.join("row.jsonl").to_str().unwrap(),
            "--geometry",
            fx.join("geometry").to_str().unwrap(),
            "--command",
            "test",
        ]);
        assert_eq!(
            serde_json::from_str::<Prediction>(pred.lines().next().unwrap())
                .unwrap()
                .value_tok_s,
            Some(17.0)
        );
        let rec = invoke(&[
            "recommend",
            "--model",
            fx.join("Fix-8B.gguf").to_str().unwrap(),
            "--card",
            root.join("cards/rtx4090.json").to_str().unwrap(),
            "--format",
            "json",
        ]);
        let doc: serde_json::Value = serde_json::from_str(&rec).unwrap();
        assert_eq!(doc["predictor"], "dummy@2");
        assert_eq!(doc["candidates"][0]["predicted"]["pp512"], 23.0);
        fs::remove_file(out).unwrap();
    }
}
