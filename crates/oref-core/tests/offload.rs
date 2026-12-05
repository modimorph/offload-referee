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
        cpu_expert_gb_s: None,
        cpu_thread_scale: None,
        source: "test".into(),
    }
}

fn params(sync_s: f64, alpha: f64) -> Params {
    Params {
        schema: PARAMS_SCHEMA.into(),
        version: "test".into(),
        card: card(),
        decode: DecodeCoef { vram: 1.0, gpu_layer_s: 0.0, recurrent_layer_s: 0.0, moe_layer_s: 0.0, ram: 1.0, sync_s, pcie: 1.0, conv_layer_s: None, cpu_expert: None, cache_pcie: None, cache_island_s: None },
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

fn dense_geom() -> Geometry {
    let l = LayerGeom { dense_bytes: 1_000_000_000, dense_params: 1_000_000_000, ..Default::default() };
    let g = GlobalGeom { token_embd_bytes: 500_000_000, token_embd_params: 125_000_000, output_bytes: 250_000_000, output_params: 125_000_000, other_bytes: 0 };
    geom(vec![l.clone(), l], vec![1, 1], g, 0, 0)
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
fn dense_decode_reads_weights_kv_and_untied_head_at_vram_speed() {
    let p = params(0.0, 1.0);
    let f = features(&row(Regime::Dense, 99, None, None, &[]), &dense_geom(), &p, None).unwrap();
    close(f.breakdown.bytes_vram, 2.25e9 + 2.0 * 256.0 * 64.5);
    close(tok_s(&f, &p, Metric::Tg128).unwrap(), 444.4379212809278);
}

#[test]
fn static_offload_reads_active_experts_from_ram_with_two_syncs_per_cpu_layer() {
    let p = params(10e-6, 1.0);
    let f = features(&row(Regime::StaticOffload, 99, Some(1), None, &[]), &moe_geom(3_200_000_000), &p, None).unwrap();
    close(f.breakdown.bytes_ram, 0.4e9);
    close(f.breakdown.bytes_vram, 0.7e9);
    assert_eq!(f.decode.syncs, 2.0);
    close(tok_s(&f, &p, Metric::Tg128).unwrap(), 114.67889908256883);
}

#[test]
fn moe_cache_uploads_misses_over_pageable_pcie() {
    let e = 2_147_483_648;
    let r = row(Regime::MoeCache, 99, Some(2), Some(1024), &[]);
    let p1 = params(0.0, 1.0);
    let f1 = features(&r, &moe_geom(e), &p1, None).unwrap();
    close(f1.breakdown.cache_ratio.unwrap(), 0.25);
    close(f1.breakdown.cache_hit.unwrap(), 0.25);
    close(tok_s(&f1, &p1, Metric::Tg128).unwrap(), 12.289918028944628);
    let p2 = params(0.0, 0.5);
    let f2 = features(&r, &moe_geom(e), &p2, None).unwrap();
    close(f2.breakdown.cache_hit.unwrap(), 0.5);
    close(tok_s(&f2, &p2, Metric::Tg128).unwrap(), 18.340560026541308);
    assert_eq!(f1.decode.syncs, 2.0);
    assert_eq!(f1.decode.gpu_moe_layers, 2.0);
}

#[test]
fn dense_prefill_counts_matmul_and_causal_attention_flops() {
    let p = params(0.0, 1.0);
    let f = features(&row(Regime::Dense, 99, None, None, &[]), &dense_geom(), &p, None).unwrap();
    close(f.breakdown.flops_attn, 2.0 * 256.0 * 512.0 * 513.0 / 2.0);
    close(tok_s(&f, &p, Metric::Pp512).unwrap(), 24996.128041962755);
}

#[test]
fn prefill_uploads_cpu_experts_used_by_the_ubatch() {
    let p = params(0.0, 1.0);
    let f = features(&row(Regime::StaticOffload, 99, Some(2), None, &[]), &moe_geom(3_200_000_000), &p, None).unwrap();
    let used = 1.0 - (1.0f64 - 4.0 / 32.0).powf(512.0);
    close(f.breakdown.bytes_prefill_upload, 2.0 * 3.2e9 * used);
    close(f.prefill.upload_s, 2.0 * 3.2e9 * used / 4e9);
}

#[test]
fn ngl_keeps_the_first_layers_on_the_cpu_and_the_head_on_the_gpu() {
    let p = placement(32, 16, 0);
    assert_eq!(p.cpu_layer.iter().filter(|x| **x).count(), 17);
    assert!(p.cpu_layer[16] && !p.cpu_layer[17]);
    assert!(p.output_on_gpu);
    let none = placement(32, 0, 0);
    assert!(none.cpu_layer.iter().all(|x| *x) && !none.output_on_gpu);
    let moe = placement(40, 99, 10);
    assert!(moe.cpu_layer.iter().all(|x| !*x));
    assert_eq!(moe.cpu_experts.iter().filter(|x| **x).count(), 10);
    assert!(moe.cpu_experts[9] && !moe.cpu_experts[10]);
}

#[test]
fn partial_ngl_reads_cpu_layers_from_ram() {
    let p = params(0.0, 1.0);
    let f = features(&row(Regime::Dense, 2, None, None, &[]), &dense_geom(), &p, None).unwrap();
    assert_eq!(f.breakdown.cpu_layers, 1);
    close(f.breakdown.bytes_ram, 1e9 + 256.0 * 64.5);
    close(f.prefill.upload_dense_s, 1e9 / 4e9);
    assert_eq!(f.prefill.upload_s, 0.0);
}

#[test]
fn attention_layout_follows_each_architecture() {
    let mut g = dense_geom();
    g.layers = vec![LayerGeom::default(); 6];
    g.n_head_kv = vec![1; 6];
    g.arch = "gemma3".into();
    g.sliding_window = Some(1024);
    let w = Attn::Window(1024);
    assert_eq!(attention_layout(&g), vec![w, w, w, w, w, Attn::Full]);
    g.arch = "gpt-oss".into();
    g.sliding_window = Some(128);
    assert_eq!(attention_layout(&g)[..2], [Attn::Window(128), Attn::Full]);
    g.arch = "qwen35".into();
    g.sliding_window = None;
    g.full_attention_interval = Some(4);
    assert_eq!(attention_layout(&g)[..4], [Attn::Recurrent, Attn::Recurrent, Attn::Recurrent, Attn::Full]);
    g.full_attention_interval = None;
    g.arch = "lfm2moe".into();
    g.n_head_kv = vec![0, 8, 0, 0, 0, 0];
    assert_eq!(attention_layout(&g)[..2], [Attn::Recurrent, Attn::Full]);
}

#[test]
fn sliding_window_caps_kv_reads_at_depth() {
    let mut g = dense_geom();
    g.arch = "gpt-oss".into();
    g.sliding_window = Some(128);
    let p = params(0.0, 1.0);
    let f = features(&row(Regime::Dense, 99, None, None, &["-d", "16384"]), &g, &p, None).unwrap();
    assert_eq!(f.depth, 16384);
    close(f.breakdown.bytes_vram, 2.25e9 + 256.0 * 128.0 + 256.0 * (16384.0 + 64.5));
}

#[test]
fn tied_head_reads_the_embedding_table() {
    let p = params(0.0, 1.0);
    let mut g = dense_geom();
    g.globals.output_bytes = 4096;
    let f = features(&row(Regime::Dense, 99, None, None, &[]), &g, &p, None).unwrap();
    close(f.breakdown.bytes_vram, 2.5e9 + 2.0 * 256.0 * 64.5);
}

#[test]
fn bad_inputs_are_refused() {
    let mut p = params(0.0, 1.0);
    p.decode.vram = -1.0;
    assert!(validate_params(&p).is_err());
    let mut g = dense_geom();
    g.n_head_kv = vec![1];
    assert!(features(&row(Regime::Dense, 99, None, None, &[]), &g, &params(0.0, 1.0), None).is_err());
    assert!(features(&row(Regime::Dense, 99, None, None, &["-d", "x"]), &dense_geom(), &params(0.0, 1.0), None).is_err());
}
