//! Opening the model, resolving every tensor the engine reads.

use super::*;

fn get(m: &Model, name: &str) -> Result<View> {
    m.tensor(name)
        .map(View::whole)
        .ok_or_else(|| Error(format!("missing tensor {name}")))
}

fn hc(m: &Model, il: usize, which: &str) -> Result<HcMixer> {
    let di = get(m, &format!("blk.{il}.hc_{which}_down_inject.weight"))?;
    if di.rows != 260 || di.cols() != 8192 {
        return Err(Error(format!(
            "blk.{il}.hc_{which}_down_inject: unexpected shape"
        )));
    }
    Ok(HcMixer {
        norm: get(m, &format!("blk.{il}.hc_{which}_norm.weight"))?,
        down: di.sub(0, 256),
        inject: di.sub(256, 4),
        up: get(m, &format!("blk.{il}.hc_{which}_up.weight"))?,
    })
}

fn experts(m: &Model, name: &str) -> Result<Experts> {
    let t = m
        .tensor(name)
        .ok_or_else(|| Error(format!("missing tensor {name}")))?
        .clone();
    if t.dims.len() != 3 {
        return Err(Error(format!("{name}: expected 3-D")));
    }
    // The expert kernels of this engine cover exactly these types (the Ora gguf's routed experts).
    const EXPERT_TYPES: &[GgmlType] = &[
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::Q4_K, // block 40 (MTP)
    ];
    if !EXPERT_TYPES.contains(&t.ty) {
        return Err(Error(format!(
            "{name}: expert type {} has no kernel in this build (Ora 3.5bpw only)",
            t.ty
        )));
    }
    let (rows, n) = (t.dims[1], t.dims[2]);
    Ok(Experts {
        t,
        n_expert: n,
        rows_per_expert: rows,
    })
}

/// One tensor must have `ty`; the single-path kernels of this build assume it.
fn expect(m: &Model, name: &str, ty: GgmlType) -> Result<()> {
    let t = m
        .tensor(name)
        .ok_or_else(|| Error(format!("missing tensor {name}")))?;
    if t.ty != ty {
        return Err(Error(format!(
            "{name}: {} but this build runs only the Ora 3.5bpw gguf ({ty})",
            t.ty
        )));
    }
    Ok(())
}

fn moe(m: &Model, il: usize) -> Result<Moe> {
    let p = |s: &str| format!("blk.{il}.{s}");
    Ok(Moe {
        router: get(m, &p("ffn_gate_inp.weight"))?,
        gate: experts(m, &p("ffn_gate_exps.weight"))?,
        up: experts(m, &p("ffn_up_exps.weight"))?,
        down: experts(m, &p("ffn_down_exps.weight"))?,
        sh_gate_inp: get(m, &p("ffn_gate_inp_shexp.weight"))?,
        sh_gate: get(m, &p("ffn_gate_shexp.weight"))?,
        sh_up: get(m, &p("ffn_up_shexp.weight"))?,
        sh_down: get(m, &p("ffn_down_shexp.weight"))?,
    })
}

fn attn(m: &Model, il: usize) -> Result<Attn> {
    let p = |s: &str| format!("blk.{il}.{s}");
    Ok(Attn {
        q_gate: get(m, &p("attn_q.weight"))?,
        k: get(m, &p("attn_k.weight"))?,
        v: get(m, &p("attn_v.weight"))?,
        out: get(m, &p("attn_output.weight"))?,
        q_norm: get(m, &p("attn_q_norm.weight"))?,
        k_norm: get(m, &p("attn_k_norm.weight"))?,
        idx_q: get(m, &p("indexer.q_proj.weight"))?,
        idx_k: get(m, &p("indexer.k_proj.weight"))?,
        idx_q_norm: get(m, &p("indexer.q_norm.weight"))?,
        idx_k_norm: get(m, &p("indexer.k_norm.weight"))?,
    })
}

fn layer(m: &Model, cfg: &Config, il: usize) -> Result<Layer> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let mixer = if cfg.is_recurrent(il) {
        let qkvz = get(m, &p("attn_qkv_gate.weight"))?;
        let ba = get(m, &p("ssm_beta_alpha.weight"))?;
        if qkvz.rows != 12288 || ba.rows != 64 {
            return Err(Error(format!("blk.{il}: unexpected fused GDN shapes")));
        }
        Mixer::Gdn(Gdn {
            q: qkvz.sub(0, 2048),
            k: qkvz.sub(2048, 2048),
            v: qkvz.sub(4096, 4096),
            qkv: qkvz.sub(0, 8192),
            z: qkvz.sub(8192, 4096),
            beta: ba.sub(0, 32),
            alpha: ba.sub(32, 32),
            conv1d: get(m, &p("ssm_conv1d.weight"))?,
            dt_bias: get(m, &p("ssm_dt.bias"))?,
            a: get(m, &p("ssm_a"))?,
            norm: get(m, &p("ssm_norm.weight"))?,
            out: get(m, &p("ssm_out.weight"))?,
        })
    } else {
        Mixer::Attn(attn(m, il)?)
    };
    let ple = if il == cfg.ple_layer {
        Some(Ple {
            key: get(m, &p("ple_key.weight"))?,
            value: get(m, &p("ple_value.weight"))?,
            norm_key: get(m, &p("ple_norm_key.weight"))?,
            norm_query: get(m, &p("ple_norm_query.weight"))?,
            norm_conv: get(m, &p("ple_norm_conv.weight"))?,
            conv1d: get(m, &p("ple_conv1d.weight"))?,
        })
    } else {
        None
    };
    Ok(Layer {
        il,
        hc_attn: hc(m, il, "attn")?,
        hc_ffn: hc(m, il, "ffn")?,
        mixer,
        moe: moe(m, il)?,
        ple,
    })
}

impl Weights {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Weights> {
        let model = Model::open(path)?;
        // This build is specialized to the Ora 3.5bpw mixed gguf. Any other ggml type is a bug in the
        // file for this engine, not a path to run: refuse it here instead of finding out in a kernel.
        const MODEL_TYPES: &[GgmlType] = &[
            GgmlType::F32,
            GgmlType::BF16,
            GgmlType::Q8_0,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::IQ4_XS,
            GgmlType::IQ4_NL, // the shard-2 PLE table
            GgmlType::IQ2_XS,
            GgmlType::IQ2_S,
            GgmlType::IQ3_XXS,
            GgmlType::IQ3_S,
        ];
        for t in model.tensors() {
            if !MODEL_TYPES.contains(&t.ty) {
                return Err(Error(format!(
                    "{}: type {} is not used by the Ora 3.5bpw model",
                    t.name, t.ty
                )));
            }
        }
        let cfg = Config::from_gguf(&model)?;
        // The paths below have one form here (BF16 embedding/PLE, Q8_0 trunk HC, Q4_K MTP HC).
        expect(&model, "token_embd.weight", GgmlType::BF16)?;
        expect(&model, "per_layer_token_embd.weight", GgmlType::IQ4_NL)?;
        expect(&model, "output_hc_down.weight", GgmlType::BF16)?;
        expect(&model, "output_hc_up.weight", GgmlType::BF16)?;
        let p = |s: &str| format!("blk.{}.{s}", cfg.ple_layer);
        expect(&model, &p("ple_key.weight"), GgmlType::BF16)?;
        expect(&model, &p("ple_value.weight"), GgmlType::BF16)?;
        expect(&model, &p("ple_conv1d.weight"), GgmlType::BF16)?;
        for il in 0..=cfg.n_layer {
            let ty = if il < cfg.n_layer {
                GgmlType::Q8_0
            } else {
                GgmlType::Q4_K // the MTP block
            };
            for which in ["attn", "ffn"] {
                expect(&model, &format!("blk.{il}.hc_{which}_down_inject.weight"), ty)?;
                expect(&model, &format!("blk.{il}.hc_{which}_up.weight"), ty)?;
            }
        }
        let layers = (0..cfg.n_layer)
            .map(|il| layer(&model, &cfg, il))
            .collect::<Result<Vec<_>>>()?;
        let n = cfg.n_layer;
        let mtp = Mtp {
            layer: Layer {
                il: n,
                hc_attn: hc(&model, n, "attn")?,
                hc_ffn: hc(&model, n, "ffn")?,
                mixer: Mixer::Attn(attn(&model, n)?),
                moe: moe(&model, n)?,
                ple: None,
            },
            eh_proj: get(&model, &format!("blk.{n}.nextn.eh_proj.weight"))?,
            enorm: get(&model, &format!("blk.{n}.nextn.enorm.weight"))?,
            hnorm: get(&model, &format!("blk.{n}.nextn.hnorm.weight"))?,
            head_norm: get(&model, &format!("blk.{n}.nextn.hc_head_norm.weight"))?,
            head_down: get(&model, &format!("blk.{n}.nextn.hc_head_down.weight"))?,
            head_up: get(&model, &format!("blk.{n}.nextn.hc_head_up.weight"))?,
        };
        Ok(Weights {
            token_embd: get(&model, "token_embd.weight")?,
            ple_table: get(&model, "per_layer_token_embd.weight")?,
            out_hc_norm: get(&model, "output_hc_norm.weight")?,
            out_hc_down: get(&model, "output_hc_down.weight")?,
            out_hc_up: get(&model, "output_hc_up.weight")?,
            output: get(&model, "output.weight")?,
            layers,
            mtp,
            cfg,
            model,
        })
    }

    /// Every tensor name referenced by the views (for the coverage test).
    pub fn referenced_tensors(&self) -> std::collections::BTreeSet<String> {
        let mut s = std::collections::BTreeSet::new();
        let mut add = |v: &View| {
            s.insert(v.t.name.clone());
        };
        for v in [
            &self.token_embd,
            &self.ple_table,
            &self.out_hc_norm,
            &self.out_hc_down,
            &self.out_hc_up,
            &self.output,
        ] {
            add(v);
        }
        let mtp = &self.mtp;
        for v in [
            &mtp.eh_proj,
            &mtp.enorm,
            &mtp.hnorm,
            &mtp.head_norm,
            &mtp.head_down,
            &mtp.head_up,
        ] {
            add(v);
        }
        for l in self.layers.iter().chain(std::iter::once(&mtp.layer)) {
            for h in [&l.hc_attn, &l.hc_ffn] {
                for v in [&h.norm, &h.down, &h.inject, &h.up] {
                    add(v);
                }
            }
            let mo = &l.moe;
            for v in [
                &mo.router,
                &mo.sh_gate_inp,
                &mo.sh_gate,
                &mo.sh_up,
                &mo.sh_down,
            ] {
                add(v);
            }
            for e in [&mo.gate, &mo.up, &mo.down] {
                add(&e.expert(0));
            }
            match &l.mixer {
                Mixer::Gdn(g) => {
                    for v in [
                        &g.qkv, &g.z, &g.beta, &g.alpha, &g.conv1d, &g.dt_bias, &g.a, &g.norm,
                        &g.out,
                    ] {
                        add(v);
                    }
                }
                Mixer::Attn(a) => {
                    for v in [
                        &a.q_gate,
                        &a.k,
                        &a.v,
                        &a.out,
                        &a.q_norm,
                        &a.k_norm,
                        &a.idx_q,
                        &a.idx_k,
                        &a.idx_q_norm,
                        &a.idx_k_norm,
                    ] {
                        add(v);
                    }
                }
            }
            if let Some(p) = &l.ple {
                for v in [
                    &p.key,
                    &p.value,
                    &p.norm_key,
                    &p.norm_query,
                    &p.norm_conv,
                    &p.conv1d,
                ] {
                    add(v);
                }
            }
        }
        s
    }
}
