use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub const ROW_SCHEMA: &str = "oref.row/v1";
pub const PREDICTION_SCHEMA: &str = "oref.prediction/v1";
pub const MANIFEST_SCHEMA: &str = "oref.manifest/v1";
pub const MEASUREMENT_SCHEMA: &str = "oref.measurement/v1";
pub const RESULT_SCHEMA: &str = "oref.result/v1";
pub const SCORE_SCHEMA: &str = "oref.score/v1";
pub const JOB_SCHEMA: &str = "oref.job/v1";
pub const RECOMMEND_SCHEMA: &str = "oref.recommend/v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Regime {
    Dense,
    StaticOffload,
    MoeCache,
}

impl Regime {
    pub fn as_str(self) -> &'static str {
        match self {
            Regime::Dense => "dense",
            Regime::StaticOffload => "static_offload",
            Regime::MoeCache => "moe_cache",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Calibration,
    HeldOut,
}

impl Split {
    pub fn as_str(self) -> &'static str {
        match self {
            Split::Calibration => "calibration",
            Split::HeldOut => "held_out",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Metric {
    #[serde(rename = "tg128")]
    Tg128,
    #[serde(rename = "pp512")]
    Pp512,
}

impl Metric {
    pub fn as_str(self) -> &'static str {
        match self {
            Metric::Tg128 => "tg128",
            Metric::Pp512 => "pp512",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Label {
    MeasuredLocal,
    Estimated,
    Calibrated,
    MeasuredCommunity,
    Unsupported,
}

impl Label {
    pub fn as_str(self) -> &'static str {
        match self {
            Label::MeasuredLocal => "measured_local",
            Label::Estimated => "estimated",
            Label::Calibrated => "calibrated",
            Label::MeasuredCommunity => "measured_community",
            Label::Unsupported => "unsupported",
        }
    }

    pub fn is_measured(self) -> bool {
        matches!(self, Label::MeasuredLocal | Label::MeasuredCommunity)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Engine {
    pub name: String,
    pub version: String,
    #[serde(default)]
    pub commit: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Flags {
    pub n_gpu_layers: i64,
    #[serde(default)]
    pub n_cpu_moe: Option<i64>,
    #[serde(default)]
    pub moe_cache_mib: Option<i64>,
    pub ctx: i64,
    #[serde(default)]
    pub batch: Option<i64>,
    #[serde(default)]
    pub ubatch: Option<i64>,
    #[serde(default)]
    pub flash_attn: Option<bool>,
    #[serde(default)]
    pub threads: Option<i64>,
    #[serde(default)]
    pub extra: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    pub schema: String,
    pub row_id: String,
    pub family: String,
    pub provider: String,
    pub model: String,
    #[serde(default)]
    pub hf_repo: Option<String>,
    pub gguf_file: String,
    #[serde(default)]
    pub gguf_sha256: Option<String>,
    pub file_bytes: u64,
    pub quant: String,
    pub params_b: f64,
    #[serde(default)]
    pub active_params_b: Option<f64>,
    pub is_moe: bool,
    pub regime: Regime,
    pub engine: Engine,
    pub flags: Flags,
    pub metrics: Vec<Metric>,
    pub split: Split,
    #[serde(default)]
    pub llmfit_name: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PredictorId {
    pub name: String,
    pub version: String,
    pub mode: String,
}

impl PredictorId {
    pub fn key(&self) -> String {
        format!("{}@{}:{}", self.name, self.version, self.mode)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prediction {
    pub schema: String,
    pub row_id: String,
    pub metric: Metric,
    pub predictor: PredictorId,
    pub value_tok_s: Option<f64>,
    pub label: Label,
    pub excluded_from_headline: bool,
    pub command: String,
    #[serde(default)]
    pub raw_sha256: Option<String>,
    #[serde(default)]
    pub assumed_quant: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Op {
    #[serde(rename = ">")]
    Gt,
    #[serde(rename = ">=")]
    Ge,
    #[serde(rename = "<")]
    Lt,
    #[serde(rename = "<=")]
    Le,
}

impl Op {
    pub fn holds(self, x: f64, t: f64) -> bool {
        match self {
            Op::Gt => x > t,
            Op::Ge => x >= t,
            Op::Lt => x < t,
            Op::Le => x <= t,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Op::Gt => ">",
            Op::Ge => ">=",
            Op::Lt => "<",
            Op::Le => "<=",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BarCheck {
    pub id: String,
    pub predictor_mode: String,
    #[serde(default)]
    pub predictor_version: Option<String>,
    pub metric: Metric,
    pub regimes: Vec<Regime>,
    pub split: Split,
    pub headline_only: bool,
    pub op: Op,
    pub threshold_pct: f64,
    #[serde(default)]
    pub min_n: Option<usize>,
    #[serde(default)]
    pub meaning: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bar {
    pub statistic: String,
    pub checks: Vec<BarCheck>,
    #[serde(default)]
    pub routes: BTreeMap<String, String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_statistic: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spill_rule: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub schema: String,
    pub freeze_id: String,
    pub frozen_utc: String,
    pub rows: Vec<Row>,
    pub predictions: Vec<Prediction>,
    pub bar: Bar,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuState {
    pub gpu_name: String,
    pub driver: String,
    pub cuda: String,
    pub sm_clock_mhz: i64,
    pub mem_clock_mhz: i64,
    pub power_limit_w: f64,
    pub temp_c: f64,
    pub throttle_reasons: String,
    #[serde(default)]
    pub pre_gpu_util: Option<f64>,
    #[serde(default)]
    pub pre_mem_used_mib: Option<f64>,
    #[serde(default)]
    pub shared_mem_used_mib: Option<f64>,
    #[serde(default)]
    pub after_temp_c: Option<f64>,
    #[serde(default)]
    pub after_sm_clock_mhz: Option<i64>,
    #[serde(default)]
    pub after_throttle_reasons: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasFlags {
    pub contaminated: bool,
    pub spill: bool,
    pub failed: bool,
    #[serde(default)]
    pub cpu_quiet: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Measurement {
    pub schema: String,
    pub row_id: String,
    pub metric: Metric,
    pub value_tok_s: Option<f64>,
    #[serde(default)]
    pub samples_tok_s: Vec<f64>,
    #[serde(default)]
    pub iqr_tok_s: Option<[f64; 2]>,
    pub reps: u32,
    pub warmup: u32,
    pub freeze_id: String,
    pub freeze_sha: String,
    pub job_id: String,
    pub start_utc: String,
    pub end_utc: String,
    pub engine: Engine,
    pub command: String,
    pub raw_path: String,
    pub raw_sha256: String,
    #[serde(default)]
    pub gpu: Option<GpuState>,
    pub flags: MeasFlags,
    #[serde(default)]
    pub failure: Option<String>,
    #[serde(default)]
    pub sol_tok_s: Option<f64>,
    #[serde(default)]
    pub sol_basis: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Scored,
    Unscored,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SettledResult {
    pub schema: String,
    pub freeze_id: String,
    pub row_id: String,
    pub metric: Metric,
    pub regime: Regime,
    pub split: Split,
    pub family: String,
    pub predictor: PredictorId,
    pub label: Label,
    pub excluded_from_headline: bool,
    pub predicted_tok_s: Option<f64>,
    pub measured_tok_s: Option<f64>,
    pub ape_pct: Option<f64>,
    pub signed_err_pct: Option<f64>,
    pub status: Status,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub job_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub predictor: String,
    pub metric: Metric,
    pub regime: Regime,
    pub label: Label,
    pub split: Split,
    pub n: usize,
    pub mdape_pct: f64,
    pub p90_ape_pct: f64,
    pub median_signed_pct: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckOutcome {
    pub id: String,
    pub n: usize,
    pub statistic_pct: Option<f64>,
    pub op: Op,
    pub threshold_pct: f64,
    pub holds: Option<bool>,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Score {
    pub schema: String,
    pub freeze_id: String,
    pub n_results: usize,
    pub n_scored: usize,
    pub n_unscored: usize,
    pub unscored_reasons: BTreeMap<String, usize>,
    pub groups: Vec<Group>,
    pub checks: Vec<CheckOutcome>,
}
