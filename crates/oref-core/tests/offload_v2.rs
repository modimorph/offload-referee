use oref_core::offload::*;
use oref_core::types::*;

fn card() -> Card {
    Card {
        vram_gb_s: 1000.0,
        ram_read_gb_s: 50.0,
        pcie_pageable_small_gb_s: 5.0,
        pcie_pageable_large_gb_s: 4.0,
        pcie_pinned_gb_s: 10.0,
        peak_tflops: 100.0,
        vram_capacity_bytes: 100e9,
        vram_reserved_bytes: 0.0,
        cpu_expert_gb_s: Some(25.0),
        source: "test".into(),
    }
}

fn params(sync_s: f64, alpha: f64) -> Params {
    Params {
        schema: PARAMS_SCHEMA.into(),
        version: "test".into(),
        card: card(),
        decode: DecodeCoef { vram: 1.0, gpu_layer_s: 0.0, recurrent_layer_s: 0.0, moe_layer_s: 0.0, ram: 1.0, sync_s, pcie: 1.0, conv_layer_s: Some(20e-6), cpu_expert: Some(1.0) },
        prefill: PrefillCoef { flops: 1.0, layer_s: 0.0, expert_gemm_s: 0.0, upload: 1.0, upload_dense: 1.0 },
        cache_alpha: alpha,
        fitted_on: vec![],
        notes: vec![],
    }
}

fn geom(layers: Vec<LayerGeom>, kv: Vec<u64>, globals: GlobalGeom, n_expert: u64, used: u64) -> Geometry {
    Geometry {
        schema: GEOMETRY_SCHEMA.into(),
        model: "m".into(),
        arch: "llama".into(),
        source_sha256: None,
        nextn_layers_dropped: 0,
        n_embd: 64,
        n_head: 1,
        n_head_kv: kv,
        head_dim_k: 64,
        head_dim_v: 64,
        n_expert,
        n_expert_used: used,
        full_attention_interval: None,
        sliding_window: None,
        layers,
        globals,
    }
}

fn row(regime: Regime, ngl: i64, ncmoe: Option<i64>, cache: Option<i64>, extra: &[&str]) -> Row {
    Row {
        schema: ROW_SCHEMA.into(),
        row_id: "R".into(),
        family: "f".into(),
        provider: "p".into(),
        model: "m".into(),
        hf_repo: None,
        gguf_file: "m.gguf".into(),
        gguf_sha256: None,
        file_bytes: 1,
        quant: "Q4_K_M".into(),
        params_b: 1.0,
        active_params_b: None,
        is_moe: ncmoe.is_some(),
        regime,
        engine: Engine { name: "llama.cpp".into(), version: "b12977".into(), commit: None },
        flags: Flags {
            n_gpu_layers: ngl,
            n_cpu_moe: ncmoe,
            moe_cache_mib: cache,
            ctx: 640,
            batch: None,
            ubatch: None,
            flash_attn: Some(true),
            threads: None,
            extra: extra.iter().map(|s| s.to_string()).collect(),
        },
        metrics: vec![Metric::Tg128, Metric::Pp512],
        split: Split::HeldOut,
        llmfit_name: None,
    }
}

fn moe_geom(expert_bytes: u64) -> Geometry {
    let l = LayerGeom { dense_bytes: 100_000_000, expert_bytes, ..Default::default() };
    let g = GlobalGeom { token_embd_bytes: 100_000_000, ..Default::default() };
    geom(vec![l.clone(), l], vec![0, 0], g, 32, 4)
}

fn close(a: f64, b: f64) {
    assert!(((a - b) / b).abs() < 1e-9, "{a} != {b}");
}

#[test]
fn v2_static_cpu_experts_run_at_the_cpu_expert_tier() {
    let p = params(10e-6, 1.0);
    let f = features(&row(Regime::StaticOffload, 99, Some(1), None, &[]), &moe_geom(3_200_000_000), &p, None).unwrap();
    close(f.breakdown.bytes_cpu_expert, 0.4e9);
    assert_eq!(f.breakdown.bytes_ram, 0.0);
    close(f.breakdown.bytes_vram, 0.7e9);
    close(tok_s(&f, &p, Metric::Tg128).unwrap(), 59.80861244019139);
}

#[test]
fn v2_cache_row_takes_uploads_and_cpu_bytes_from_the_replay() {
    let p = params(10e-6, 1.0);
    let r = row(Regime::MoeCache, 99, Some(2), Some(1024), &[]);
    let rp = CacheReplay {
        schema: "oref.cache_replay/v1".into(),
        row_id: "R".into(),
        cache_mib: 1024.0,
        share: 0.0,
        up_bytes_per_token: 0.5e9,
        cpu_bytes_per_token: 0.1e9,
        hit_rate: 0.8,
        tokens_counted: 384,
        trace_sha256: "0".repeat(64),
    };
    let f = features(&r, &moe_geom(2_147_483_648), &p, Some(&rp)).unwrap();
    close(f.breakdown.bytes_cache_upload, 0.5e9);
    close(f.breakdown.bytes_vram, 836870912.0);
    close(f.breakdown.cache_hit.unwrap(), 0.8);
    assert_eq!(f.breakdown.cache_source.as_deref(), Some("replay"));
    assert_eq!(f.decode.syncs, 2.0);
    close(tok_s(&f, &p, Metric::Tg128).unwrap(), 9.536809474690877);
    close(f.decode.cache_cpu_s, 0.004);
    close(tok_s_mode(&f, &p, Metric::Tg128, true).unwrap(), 9.915040898626762);
    let u = features(&r, &moe_geom(2_147_483_648), &p, None).unwrap();
    assert_eq!(u.breakdown.cache_source.as_deref(), Some("uniform"));
}

#[test]
fn v2_lfm2_short_conv_layers_cost_the_conv_constant_not_the_recurrent_one() {
    let p = params(0.0, 1.0);
    let mut g = moe_geom(3_200_000_000);
    g.arch = "lfm2moe".into();
    let f = features(&row(Regime::Dense, 99, None, None, &[]), &g, &p, None).unwrap();
    assert_eq!(f.decode.gpu_conv_layers, 2.0);
    assert_eq!(f.decode.gpu_recurrent_layers, 0.0);
    close(tok_s(&f, &p, Metric::Tg128).unwrap(), 877.1929824561403);
}
