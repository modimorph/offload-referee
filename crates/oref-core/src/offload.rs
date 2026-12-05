use crate::types::{Flags, Metric, Regime, Row};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const GEOMETRY_SCHEMA: &str = "oref.geometry/v1";
pub const PARAMS_SCHEMA: &str = "oref.offload_params/v1";
pub const FEATURES_SCHEMA: &str = "oref.offload_features/v1";
pub const TG_TOKENS: f64 = 128.0;
pub const PP_TOKENS: f64 = 512.0;
const KV_ELEM_BYTES: f64 = 2.0;
const TIED_OUTPUT_MAX_BYTES: u64 = 1 << 20;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerGeom {
    pub dense_bytes: u64,
    pub dense_params: u64,
    pub expert_bytes: u64,
    pub expert_params: u64,
    pub shexp_bytes: u64,
    pub shexp_params: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GlobalGeom {
    pub token_embd_bytes: u64,
    pub token_embd_params: u64,
    pub output_bytes: u64,
    pub output_params: u64,
    pub other_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Geometry {
    pub schema: String,
    pub model: String,
    pub arch: String,
    pub source_sha256: Option<String>,
    #[serde(default)]
    pub nextn_layers_dropped: u64,
    pub n_embd: u64,
    pub n_head: u64,
    pub n_head_kv: Vec<u64>,
    pub head_dim_k: u64,
    pub head_dim_v: u64,
    pub n_expert: u64,
    pub n_expert_used: u64,
    pub full_attention_interval: Option<u64>,
    pub sliding_window: Option<u64>,
    pub layers: Vec<LayerGeom>,
    pub globals: GlobalGeom,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Card {
    pub vram_gb_s: f64,
    pub ram_read_gb_s: f64,
    pub pcie_pageable_small_gb_s: f64,
    pub pcie_pageable_large_gb_s: f64,
    pub pcie_pinned_gb_s: f64,
    pub peak_tflops: f64,
    pub vram_capacity_bytes: f64,
    pub vram_reserved_bytes: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_expert_gb_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_thread_scale: Option<BTreeMap<String, f64>>,
    pub source: String,
}

pub fn thread_tag(flags: &Flags) -> String {
    let ex = &flags.extra;
    let after = |k: &str| ex.iter().position(|x| x == k).and_then(|i| ex.get(i + 1)).map(|v| v.as_str());
    let pinned = after("-C").or(after("--cpu-mask")).is_some() && after("--cpu-strict") == Some("1");
    format!("t{}{}", flags.threads.unwrap_or(24), if pinned { "P" } else { "" })
}

pub fn thread_scale(c: &Card, flags: &Flags) -> f64 {
    c.cpu_thread_scale.as_ref().and_then(|m| m.get(&thread_tag(flags)).copied()).unwrap_or(1.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecodeCoef {
    pub vram: f64,
    pub gpu_layer_s: f64,
    pub recurrent_layer_s: f64,
    pub moe_layer_s: f64,
    pub ram: f64,
    pub sync_s: f64,
    pub pcie: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conv_layer_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_expert: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_pcie: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_island_s: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefillCoef {
    pub flops: f64,
    pub layer_s: f64,
    pub expert_gemm_s: f64,
    pub upload: f64,
    pub upload_dense: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    pub schema: String,
    pub version: String,
    pub card: Card,
    pub decode: DecodeCoef,
    pub prefill: PrefillCoef,
    pub cache_alpha: f64,
    #[serde(default)]
    pub fitted_on: Vec<String>,
    #[serde(default)]
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Attn {
    Full,
    Window(u64),
    Recurrent,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodeFeatures {
    pub vram_s: f64,
    pub gpu_layers: f64,
    pub gpu_recurrent_layers: f64,
    pub gpu_moe_layers: f64,
    pub ram_s: f64,
    pub syncs: f64,
    pub pcie_s: f64,
    #[serde(default)]
    pub gpu_conv_layers: f64,
    #[serde(default)]
    pub cpu_expert_s: f64,
    #[serde(default)]
    pub cache_cpu_s: f64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cache_up_s: f64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cache_islands: f64,
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefillFeatures {
    pub flops_s: f64,
    pub layers: f64,
    pub expert_gemms: f64,
    pub upload_s: f64,
    pub upload_dense_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Breakdown {
    pub bytes_vram: f64,
    pub bytes_ram: f64,
    pub bytes_cache_upload: f64,
    pub bytes_spill: f64,
    pub cache_ratio: Option<f64>,
    pub cache_active_bytes: f64,
    pub cache_hit: Option<f64>,
    pub flops_matmul: f64,
    pub flops_attn: f64,
    pub bytes_prefill_upload: f64,
    pub resident_bytes: f64,
    pub cpu_layers: u64,
    pub cpu_expert_layers: u64,
    #[serde(default)]
    pub bytes_cpu_expert: f64,
    #[serde(default)]
    pub cache_source: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheReplay {
    pub schema: String,
    pub row_id: String,
    pub cache_mib: f64,
    pub share: f64,
    pub up_bytes_per_token: f64,
    pub cpu_bytes_per_token: f64,
    pub hit_rate: f64,
    pub tokens_counted: u64,
    pub trace_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Features {
    pub schema: String,
    pub row_id: String,
    pub depth: u64,
    pub decode: DecodeFeatures,
    pub prefill: PrefillFeatures,
    pub breakdown: Breakdown,
}

pub fn depth_of(row: &Row) -> Result<u64, String> {
    let ex = &row.flags.extra;
    match ex.iter().position(|a| a == "-d") {
        None => Ok(0),
        Some(i) => ex
            .get(i + 1)
            .and_then(|v| v.parse::<u64>().ok())
            .ok_or_else(|| format!("{}: -d needs an integer", row.row_id)),
    }
}

pub fn cache_share_of(row: &Row) -> Result<f64, String> {
    let ex = &row.flags.extra;
    match ex.iter().position(|a| a == "--moe-cache-cpu-share") {
        None => Ok(0.0),
        Some(i) => ex
            .get(i + 1)
            .and_then(|v| v.parse::<f64>().ok())
            .ok_or_else(|| format!("{}: --moe-cache-cpu-share needs a number", row.row_id)),
    }
}

pub fn expert_host_ops(g: &Geometry) -> u64 {
    match g.arch.as_str() {
        "gpt-oss" => 3,
        _ => 0,
    }
}

pub fn cache_islands_per_layer(g: &Geometry, share: f64) -> u64 {
    expert_host_ops(g).max(u64::from(share > 0.0))
}

pub fn attention_layout(g: &Geometry) -> Vec<Attn> {
    (0..g.layers.len())
        .map(|il| {
            if g.n_head_kv.get(il).copied().unwrap_or(0) == 0 {
                return Attn::Recurrent;
            }
            if let Some(n) = g.full_attention_interval.filter(|n| *n > 0) {
                return if (il as u64 + 1).is_multiple_of(n) { Attn::Full } else { Attn::Recurrent };
            }
            match (g.arch.as_str(), g.sliding_window) {
                ("gemma3", Some(w)) => {
                    if (il + 1).is_multiple_of(6) {
                        Attn::Full
                    } else {
                        Attn::Window(w)
                    }
                }
                ("gpt-oss", Some(w)) => {
                    if il.is_multiple_of(2) {
                        Attn::Window(w)
                    } else {
                        Attn::Full
                    }
                }
                (_, Some(w)) => Attn::Window(w),
                (_, None) => Attn::Full,
            }
        })
        .collect()
}

pub struct Placement {
    pub cpu_layer: Vec<bool>,
    pub cpu_experts: Vec<bool>,
    pub output_on_gpu: bool,
}

pub fn placement(n_layers: usize, n_gpu_layers: i64, n_cpu_moe: i64) -> Placement {
    let n = n_layers as i64;
    let gpu_start = (n + 1 - n_gpu_layers.max(0)).max(0);
    let cpu_layer: Vec<bool> = (0..n).map(|il| il < gpu_start).collect();
    let cpu_experts = (0..n).map(|il| cpu_layer[il as usize] || il < n_cpu_moe.max(0)).collect();
    Placement { cpu_layer, cpu_experts, output_on_gpu: n >= gpu_start }
}

fn kv_bytes_per_token_pos(g: &Geometry, il: usize) -> f64 {
    let kv = g.n_head_kv.get(il).copied().unwrap_or(0) as f64;
    kv * (g.head_dim_k + g.head_dim_v) as f64 * KV_ELEM_BYTES
}

fn keys_seen(a: Attn, pos: f64) -> f64 {
    match a {
        Attn::Full => pos,
        Attn::Window(w) => pos.min(w as f64),
        Attn::Recurrent => 0.0,
    }
}

fn attn_flops_prefill(g: &Geometry, a: Attn, depth: f64) -> f64 {
    let per_key = 2.0 * g.n_head as f64 * (g.head_dim_k + g.head_dim_v) as f64;
    let keys: f64 = match a {
        Attn::Recurrent => 0.0,
        Attn::Full => PP_TOKENS * depth + PP_TOKENS * (PP_TOKENS + 1.0) / 2.0,
        Attn::Window(_) => (1..=PP_TOKENS as u64).map(|t| keys_seen(a, depth + t as f64)).sum(),
    };
    per_key * keys
}

fn lm_head(g: &Geometry) -> (f64, f64) {
    if g.globals.output_bytes < TIED_OUTPUT_MAX_BYTES {
        (g.globals.token_embd_bytes as f64, g.globals.token_embd_params as f64)
    } else {
        (g.globals.output_bytes as f64, g.globals.output_params as f64)
    }
}

fn is_conv_arch(g: &Geometry) -> bool {
    g.arch.starts_with("lfm2")
}

pub fn features(row: &Row, g: &Geometry, p: &Params, replay: Option<&CacheReplay>) -> Result<Features, String> {
    if g.layers.len() != g.n_head_kv.len() {
        return Err(format!("{}: n_head_kv has {} entries for {} layers", g.model, g.n_head_kv.len(), g.layers.len()));
    }
    let depth = depth_of(row)?;
    let d = depth as f64;
    let c = &p.card;
    let gb = 1e9;
    let attn = attention_layout(g);
    let n_cpu_moe = row.flags.n_cpu_moe.unwrap_or(0);
    let pl = placement(g.layers.len(), row.flags.n_gpu_layers, n_cpu_moe);
    let k_frac = if g.n_expert > 0 { g.n_expert_used as f64 / g.n_expert as f64 } else { 0.0 };
    let used_frac_pp = 1.0 - (1.0 - k_frac).powf(PP_TOKENS);
    let cache_bytes = match (row.regime, row.flags.moe_cache_mib) {
        (Regime::MoeCache, Some(mib)) => mib.max(0) as f64 * 1048576.0,
        _ => 0.0,
    };
    let split_cpu_tier = p.decode.cpu_expert.is_some();
    let split_cache = p.decode.cache_pcie.is_some() || p.decode.cache_island_s.is_some();
    let islands_per_layer = if split_cache && row.regime == Regime::MoeCache {
        cache_islands_per_layer(g, cache_share_of(row)?) as f64
    } else {
        0.0
    };
    let mut cache_islands = 0.0;
    let split_conv = p.decode.conv_layer_s.is_some() && is_conv_arch(g);
    let replay = replay.filter(|_| row.regime == Regime::MoeCache);
    let mut b_cpu_exp = 0.0;
    let mut gpu_conv = 0.0;
    let pos_avg = d + (TG_TOKENS + 1.0) / 2.0;
    let ctx = row.flags.ctx as f64;

    let (mut b_vram, mut b_ram, mut gpu_layers, mut syncs) = (0.0, 0.0, 0.0, 0.0);
    let (mut gpu_recurrent, mut gpu_moe, mut expert_gemms) = (0.0, 0.0, 0.0);
    let (mut cache_w, mut cache_active) = (0.0, 0.0);
    let (mut flops_mm, mut flops_attn, mut up_pp, mut up_dense_pp) = (0.0, 0.0, 0.0, 0.0);
    let (mut resident, mut cpu_layers, mut cpu_expert_layers) = (0.0, 0u64, 0u64);

    for (il, l) in g.layers.iter().enumerate() {
        let kv_tok = kv_bytes_per_token_pos(g, il);
        let kv_read = kv_tok * keys_seen(attn[il], pos_avg);
        let kv_alloc = kv_tok * keys_seen(attn[il], ctx);
        let active_exp = l.expert_bytes as f64 * k_frac;
        let nonexp = (l.dense_bytes + l.shexp_bytes) as f64;
        flops_mm += 2.0 * PP_TOKENS * ((l.dense_params + l.shexp_params) as f64 + l.expert_params as f64 * k_frac);
        flops_attn += attn_flops_prefill(g, attn[il], d);
        if l.expert_bytes > 0 {
            expert_gemms += g.n_expert as f64 * used_frac_pp;
        }
        if pl.cpu_layer[il] {
            cpu_layers += 1;
            b_ram += nonexp + active_exp + kv_read;
            up_dense_pp += nonexp;
            up_pp += l.expert_bytes as f64 * used_frac_pp;
            continue;
        }
        gpu_layers += 1.0;
        if attn[il] == Attn::Recurrent {
            if split_conv {
                gpu_conv += 1.0;
            } else {
                gpu_recurrent += 1.0;
            }
        }
        b_vram += nonexp + kv_read;
        resident += nonexp + kv_alloc;
        let has_exp = l.expert_bytes > 0;
        if has_exp && (!pl.cpu_experts[il] || row.regime == Regime::MoeCache) {
            gpu_moe += 1.0;
        }
        if has_exp && pl.cpu_experts[il] {
            cpu_expert_layers += 1;
            up_pp += l.expert_bytes as f64 * used_frac_pp;
            if row.regime == Regime::MoeCache {
                b_vram += active_exp;
                syncs += 1.0;
                cache_islands += islands_per_layer;
                cache_w += l.expert_bytes as f64;
                cache_active += active_exp;
            } else if split_cpu_tier {
                b_cpu_exp += active_exp;
                syncs += 2.0;
            } else {
                b_ram += active_exp;
                syncs += 2.0;
            }
        } else {
            b_vram += active_exp;
            resident += l.expert_bytes as f64;
        }
    }
    let (head_bytes, head_params) = lm_head(g);
    flops_mm += 2.0 * head_params;
    if pl.output_on_gpu {
        b_vram += head_bytes;
        resident += head_bytes;
    } else {
        b_ram += head_bytes;
    }
    resident += cache_bytes.min(cache_w);

    let cache_ratio = (cache_w > 0.0).then(|| cache_bytes / cache_w);
    let cache_hit = cache_ratio.map(|r| r.min(1.0).powf(p.cache_alpha));
    let (b_up, cache_hit) = match replay {
        Some(r) => (r.up_bytes_per_token, Some(r.hit_rate)),
        None => (cache_hit.map(|h| (1.0 - h) * cache_active).unwrap_or(0.0), cache_hit),
    };
    let cache_source = cache_ratio.map(|_| if replay.is_some() { "replay".to_string() } else { "uniform".to_string() });
    let cpu_exp_bw = c.cpu_expert_gb_s.unwrap_or(c.ram_read_gb_s) * thread_scale(c, &row.flags);
    let capacity = c.vram_capacity_bytes - c.vram_reserved_bytes;
    let spill_resident = (resident - capacity).max(0.0);
    let b_spill = if resident > 0.0 { b_vram * spill_resident / resident } else { 0.0 };

    let decode = DecodeFeatures {
        vram_s: (b_vram - b_spill) / (c.vram_gb_s * gb),
        gpu_layers,
        gpu_recurrent_layers: gpu_recurrent,
        gpu_moe_layers: gpu_moe,
        ram_s: b_ram / (c.ram_read_gb_s * gb),
        syncs,
        pcie_s: if split_cache { 0.0 } else { b_up / (c.pcie_pageable_small_gb_s * gb) } + b_spill / (c.pcie_pinned_gb_s * gb),
        gpu_conv_layers: gpu_conv,
        cpu_expert_s: b_cpu_exp / (cpu_exp_bw * gb),
        cache_cpu_s: replay.map(|r| r.cpu_bytes_per_token).unwrap_or(0.0) / (cpu_exp_bw * gb),
        cache_up_s: if split_cache { b_up / (c.pcie_pageable_small_gb_s * gb) } else { 0.0 },
        cache_islands,
    };
    let prefill = PrefillFeatures {
        flops_s: (flops_mm + flops_attn) / (c.peak_tflops * 1e12),
        layers: g.layers.len() as f64,
        expert_gemms,
        upload_s: up_pp / (c.pcie_pageable_large_gb_s * gb),
        upload_dense_s: up_dense_pp / (c.pcie_pageable_large_gb_s * gb),
    };
    Ok(Features {
        schema: FEATURES_SCHEMA.into(),
        row_id: row.row_id.clone(),
        depth,
        decode,
        prefill,
        breakdown: Breakdown {
            bytes_vram: b_vram,
            bytes_ram: b_ram,
            bytes_cache_upload: b_up,
            bytes_spill: b_spill,
            cache_ratio,
            cache_active_bytes: cache_active,
            cache_hit,
            flops_matmul: flops_mm,
            flops_attn,
            bytes_prefill_upload: up_pp + up_dense_pp,
            resident_bytes: resident,
            cpu_layers,
            cpu_expert_layers,
            bytes_cpu_expert: b_cpu_exp,
            cache_source,
        },
    })
}

pub fn decode_seconds(f: &DecodeFeatures, c: &DecodeCoef) -> f64 {
    decode_seconds_mode(f, c, false)
}

pub fn decode_seconds_mode(f: &DecodeFeatures, c: &DecodeCoef, overlap: bool) -> f64 {
    let cpu_coef = c.cpu_expert.unwrap_or(0.0);
    let up = c.pcie * f.pcie_s + c.cache_pcie.unwrap_or(0.0) * f.cache_up_s;
    let cache_cpu = cpu_coef * f.cache_cpu_s;
    let miss_paths = if overlap { up.max(cache_cpu) } else { up + cache_cpu };
    c.vram * f.vram_s
        + c.gpu_layer_s * f.gpu_layers
        + c.recurrent_layer_s * f.gpu_recurrent_layers
        + c.moe_layer_s * f.gpu_moe_layers
        + c.ram * f.ram_s
        + c.sync_s * f.syncs
        + miss_paths
        + c.conv_layer_s.unwrap_or(0.0) * f.gpu_conv_layers
        + cpu_coef * f.cpu_expert_s
        + c.cache_island_s.unwrap_or(0.0) * f.cache_islands
}

pub fn prefill_seconds(f: &PrefillFeatures, c: &PrefillCoef) -> f64 {
    c.flops * f.flops_s + c.layer_s * f.layers + c.expert_gemm_s * f.expert_gemms + c.upload * f.upload_s + c.upload_dense * f.upload_dense_s
}

pub fn tok_s(f: &Features, p: &Params, metric: Metric) -> Option<f64> {
    tok_s_mode(f, p, metric, false)
}

pub fn tok_s_mode(f: &Features, p: &Params, metric: Metric, overlap: bool) -> Option<f64> {
    let (tokens, secs) = match metric {
        Metric::Tg128 => (1.0, decode_seconds_mode(&f.decode, &p.decode, overlap)),
        Metric::Pp512 => (PP_TOKENS, prefill_seconds(&f.prefill, &p.prefill)),
    };
    (secs.is_finite() && secs > 0.0).then(|| tokens / secs)
}

pub fn validate_params(p: &Params) -> Result<(), String> {
    if p.schema != PARAMS_SCHEMA {
        return Err(format!("params schema {:?}, want {PARAMS_SCHEMA}", p.schema));
    }
    let c = &p.card;
    let bw = [c.vram_gb_s, c.ram_read_gb_s, c.pcie_pageable_small_gb_s, c.pcie_pageable_large_gb_s, c.pcie_pinned_gb_s, c.peak_tflops];
    if bw.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
        return Err("card bandwidths and peak must be positive".into());
    }
    let d = &p.decode;
    let pf = &p.prefill;
    let coefs = [
        d.vram,
        d.gpu_layer_s,
        d.recurrent_layer_s,
        d.moe_layer_s,
        d.ram,
        d.sync_s,
        d.pcie,
        pf.flops,
        pf.layer_s,
        pf.expert_gemm_s,
        pf.upload,
        pf.upload_dense,
        p.cache_alpha,
        d.conv_layer_s.unwrap_or(0.0),
        d.cpu_expert.unwrap_or(0.0),
        c.cpu_expert_gb_s.unwrap_or(1.0),
        d.cache_pcie.unwrap_or(0.0),
        d.cache_island_s.unwrap_or(0.0),
    ];
    if coefs.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
        return Err("coefficients and cache_alpha must be finite and not negative".into());
    }
    if d.cpu_expert.is_some() && c.cpu_expert_gb_s.is_none() {
        return Err("decode.cpu_expert needs card.cpu_expert_gb_s".into());
    }
    Ok(())
}

pub fn validate_geometry(g: &Geometry) -> Result<(), String> {
    if g.schema != GEOMETRY_SCHEMA {
        return Err(format!("{}: geometry schema {:?}, want {GEOMETRY_SCHEMA}", g.model, g.schema));
    }
    if g.layers.is_empty() || g.n_head == 0 {
        return Err(format!("{}: geometry has no layers or no heads", g.model));
    }
    if g.n_expert_used > g.n_expert {
        return Err(format!("{}: n_expert_used over n_expert", g.model));
    }
    Ok(())
}

pub fn geometry_index(gs: Vec<Geometry>) -> Result<BTreeMap<String, Geometry>, String> {
    let mut m = BTreeMap::new();
    for g in gs {
        validate_geometry(&g)?;
        if m.contains_key(&g.model) {
            return Err(format!("two geometries for model {}", g.model));
        }
        m.insert(g.model.clone(), g);
    }
    Ok(m)
}
