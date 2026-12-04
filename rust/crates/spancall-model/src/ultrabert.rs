use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{embedding, linear_b, ops::softmax_last_dim, rms_norm, Embedding, Linear, RmsNorm, VarBuilder};
use serde::Deserialize;

use crate::engine::SpanCallEncoder;

fn default_hidden_size() -> usize {
    1024
}
fn default_num_layers() -> usize {
    24
}
fn default_num_heads() -> usize {
    8
}
fn default_intermediate_size() -> usize {
    3072
}
fn default_vocab_size() -> usize {
    50368
}
fn default_max_pos() -> usize {
    32768
}
fn default_rms_eps() -> f64 {
    1e-6
}
fn default_global_rope_theta() -> f64 {
    2_560_000.0
}
fn default_local_rope_theta() -> f64 {
    10_000.0
}
fn default_local_attention() -> usize {
    128
}
fn default_global_every_n() -> usize {
    3
}

/// Configuration for `dmis-lab/UltraBERT-380M` (and variants).
///
/// Mirrors `config.json` from Hugging Face (`trust_remote_code=True`).
/// Alternating local-128 (two layers) + global (every 3rd layer) bidirectional
/// attention with dual RoPE bases, RMSNorm, and SwiGLU FFN.
#[derive(Debug, Clone, Deserialize)]
pub struct UltraBertConfig {
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_num_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_global_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub global_rope_theta: Option<f64>,
    #[serde(default = "default_local_rope_theta")]
    pub local_rope_theta: f64,
    #[serde(default = "default_local_attention")]
    pub local_attention: usize,
    #[serde(default = "default_global_every_n")]
    pub global_attn_every_n_layers: usize,
    #[serde(default)]
    pub attention_windows: Option<Vec<Option<usize>>>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
}

impl UltraBertConfig {
    pub fn layer_window(&self, layer_idx: usize) -> Option<usize> {
        if let Some(ref wins) = self.attention_windows {
            if let Some(w) = wins.get(layer_idx) {
                return *w;
            }
        }
        let n = self.global_attn_every_n_layers.max(1);
        if (layer_idx + 1) % n == 0 {
            None
        } else {
            Some(self.local_attention)
        }
    }

    pub fn effective_global_theta(&self) -> f64 {
        self.global_rope_theta.unwrap_or(self.rope_theta)
    }
}

struct RotaryCache {
    cos_global: Tensor,
    sin_global: Tensor,
    cos_local: Tensor,
    sin_local: Tensor,
}

impl RotaryCache {
    fn new(
        head_dim: usize,
        max_len: usize,
        global_theta: f64,
        local_theta: f64,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let (cos_global, sin_global) = Self::build_tables(head_dim, max_len, global_theta, dtype, device)?;
        let (cos_local, sin_local) = Self::build_tables(head_dim, max_len, local_theta, dtype, device)?;
        Ok(Self {
            cos_global,
            sin_global,
            cos_local,
            sin_local,
        })
    }

    fn build_tables(
        head_dim: usize,
        max_len: usize,
        theta: f64,
        dtype: DType,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let half = head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0_f32 / (theta.powf((2 * i) as f64 / head_dim as f64) as f32))
            .collect();
        let inv_freq_t = Tensor::from_vec(inv_freq, (1, half), device)?;
        let pos: Vec<f32> = (0..max_len).map(|p| p as f32).collect();
        let pos_t = Tensor::from_vec(pos, (max_len, 1), device)?;
        let freqs = pos_t.matmul(&inv_freq_t)?; // [L, half]
        let cos = freqs.cos()?.to_dtype(dtype)?;
        let sin = freqs.sin()?.to_dtype(dtype)?;
        Ok((cos, sin))
    }

    fn apply(&self, x: &Tensor, seq_len: usize, is_local: bool) -> Result<Tensor> {
        let (cos, sin) = if is_local {
            (&self.cos_local, &self.sin_local)
        } else {
            (&self.cos_global, &self.sin_global)
        };
        let cos = cos.narrow(0, 0, seq_len)?.contiguous()?;
        let sin = sin.narrow(0, 0, seq_len)?.contiguous()?;
        // x is [B, H, L, D]; rotary_emb expects [L, D/2]
        candle_nn::rotary_emb::rope(&x.contiguous()?, &cos, &sin)
    }
}

enum AttnProj {
    Fused { wqkv: Linear, wo: Linear },
    Split { q: Linear, k: Linear, v: Linear, o: Linear },
}

struct UltraBertAttention {
    proj: AttnProj,
    num_heads: usize,
    head_dim: usize,
    window: Option<usize>,
    scale: f64,
}

impl UltraBertAttention {
    fn load(vb: VarBuilder, cfg: &UltraBertConfig, window: Option<usize>) -> Result<Self> {
        let d = cfg.hidden_size;
        let bias = cfg.attention_bias;
        let proj = if vb.contains_tensor("Wqkv.weight") {
            AttnProj::Fused {
                wqkv: linear_b(d, d * 3, bias, vb.pp("Wqkv"))?,
                wo: linear_b(d, d, bias, vb.pp("Wo"))?,
            }
        } else {
            let o_name = if vb.contains_tensor("o_proj.weight") {
                "o_proj"
            } else {
                "out_proj"
            };
            AttnProj::Split {
                q: linear_b(d, d, bias, vb.pp("q_proj"))?,
                k: linear_b(d, d, bias, vb.pp("k_proj"))?,
                v: linear_b(d, d, bias, vb.pp("v_proj"))?,
                o: linear_b(d, d, bias, vb.pp(o_name))?,
            }
        };
        let head_dim = d / cfg.num_attention_heads;
        Ok(Self {
            proj,
            num_heads: cfg.num_attention_heads,
            head_dim,
            window,
            scale: 1.0 / (head_dim as f64).sqrt(),
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        attention_bias_mask: Option<&Tensor>,
        rope: &RotaryCache,
    ) -> Result<Tensor> {
        let (b, l, d) = xs.dims3()?;
        let (q, k, v) = match &self.proj {
            AttnProj::Fused { wqkv, .. } => {
                let qkv = wqkv.forward(&xs.contiguous()?)?;
                let qkv = qkv.reshape((b, l, 3, self.num_heads, self.head_dim))?;
                let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?;
                let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?;
                let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.transpose(1, 2)?;
                (q, k, v)
            }
            AttnProj::Split { q, k, v, .. } => {
                let xs_c = xs.contiguous()?;
                let q = q.forward(&xs_c)?.reshape((b, l, self.num_heads, self.head_dim))?.transpose(1, 2)?;
                let k = k.forward(&xs_c)?.reshape((b, l, self.num_heads, self.head_dim))?.transpose(1, 2)?;
                let v = v.forward(&xs_c)?.reshape((b, l, self.num_heads, self.head_dim))?.transpose(1, 2)?;
                (q, k, v)
            }
        };

        let is_local = self.window.is_some();
        let q = rope.apply(&q, l, is_local)?;
        let k = rope.apply(&k, l, is_local)?;
        let v = v.contiguous()?;

        #[cfg(feature = "flash-attn")]
        let attn_out = {
            if xs.device().is_cuda() && (q.dtype() == DType::F16 || q.dtype() == DType::BF16) {
                let q_fa = q.transpose(1, 2)?.contiguous()?;
                let k_fa = k.transpose(1, 2)?.contiguous()?;
                let v_fa = v.transpose(1, 2)?.contiguous()?;
                let out = match self.window {
                    Some(w) => candle_flash_attn::flash_attn_windowed(
                        &q_fa,
                        &k_fa,
                        &v_fa,
                        self.scale as f32,
                        Some(w),
                        Some(w),
                    )?,
                    None => candle_flash_attn::flash_attn(&q_fa, &k_fa, &v_fa, self.scale as f32, false)?,
                };
                out.transpose(1, 2)?
            } else {
                self.dense_sdpa(&q, &k, &v, l, attention_bias_mask)?
            }
        };

        #[cfg(not(feature = "flash-attn"))]
        let attn_out = self.dense_sdpa(&q, &k, &v, l, attention_bias_mask)?;

        let merged = attn_out.transpose(1, 2)?.contiguous()?.reshape((b, l, d))?;
        match &self.proj {
            AttnProj::Fused { wo, .. } => wo.forward(&merged),
            AttnProj::Split { o, .. } => o.forward(&merged),
        }
    }

    fn dense_sdpa(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        l: usize,
        pad_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let mut scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * self.scale)?;
        if let Some(w) = self.window {
            let win_mask = build_sliding_window_bias(l, w, scores.dtype(), scores.device())?;
            scores = scores.broadcast_add(&win_mask)?;
        }
        if let Some(pm) = pad_mask {
            scores = scores.broadcast_add(pm)?;
        }
        let probs = softmax_last_dim(&scores)?;
        probs.matmul(v)
    }
}

fn build_sliding_window_bias(
    l: usize,
    window: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let neg = -1e4_f32;
    let mut buf = vec![0.0_f32; l * l];
    for i in 0..l {
        for j in 0..l {
            if i.abs_diff(j) > window {
                buf[i * l + j] = neg;
            }
        }
    }
    Tensor::from_vec(buf, (1, 1, l, l), device)?.to_dtype(dtype)
}

struct UltraBertSwiGlu {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl UltraBertSwiGlu {
    fn load(vb: VarBuilder, cfg: &UltraBertConfig) -> Result<Self> {
        let d = cfg.hidden_size;
        let m = cfg.intermediate_size;
        let b = cfg.mlp_bias;
        Ok(Self {
            gate_proj: linear_b(d, m, b, vb.pp("gate_proj"))?,
            up_proj: linear_b(d, m, b, vb.pp("up_proj"))?,
            down_proj: linear_b(m, d, b, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let x = xs.contiguous()?;
        let gate = self.gate_proj.forward(&x)?.silu()?;
        let up = self.up_proj.forward(&x)?;
        self.down_proj.forward(&(gate * up)?.contiguous()?)
    }
}

struct UltraBertLayer {
    attn_norm: Option<RmsNorm>,
    attn: UltraBertAttention,
    mlp_norm: RmsNorm,
    mlp: UltraBertSwiGlu,
}

impl UltraBertLayer {
    fn load(vb: VarBuilder, cfg: &UltraBertConfig, layer_idx: usize) -> Result<Self> {
        let attn_norm = if vb.contains_tensor("attn_norm.weight") {
            Some(rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("attn_norm"))?)
        } else if vb.contains_tensor("input_layernorm.weight") {
            Some(rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?)
        } else {
            None
        };
        let attn_vb = if vb.contains_tensor("attn.Wqkv.weight") || vb.contains_tensor("attn.q_proj.weight") {
            vb.pp("attn")
        } else {
            vb.pp("self_attn")
        };
        let attn = UltraBertAttention::load(attn_vb, cfg, cfg.layer_window(layer_idx))?;
        let mlp_norm_vb = if vb.contains_tensor("mlp_norm.weight") {
            vb.pp("mlp_norm")
        } else {
            vb.pp("post_attention_layernorm")
        };
        let mlp_norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, mlp_norm_vb)?;
        let mlp = UltraBertSwiGlu::load(vb.pp("mlp"), cfg)?;
        Ok(Self {
            attn_norm,
            attn,
            mlp_norm,
            mlp,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        pad_mask: Option<&Tensor>,
        rope: &RotaryCache,
    ) -> Result<Tensor> {
        let normed = match &self.attn_norm {
            Some(n) => n.forward(xs)?,
            None => xs.clone(),
        };
        let xs = (xs + self.attn.forward(&normed, pad_mask, rope)?)?;
        let m = self.mlp.forward(&self.mlp_norm.forward(&xs)?)?;
        xs + m
    }
}

pub struct UltraBertEncoder {
    word_embeddings: Embedding,
    emb_norm: Option<RmsNorm>,
    layers: Vec<UltraBertLayer>,
    final_norm: RmsNorm,
    rope: RotaryCache,
    hidden_size: usize,
    max_position_embeddings: usize,
}

impl UltraBertEncoder {
    /// Load UltraBERT trunk from `vb.pp("backbone")`, discarding any MLM heads.
    pub fn load(vb: VarBuilder, config_json: &str) -> anyhow::Result<Self> {
        let cfg: UltraBertConfig = serde_json::from_str(config_json)?;
        let root = vb.pp("backbone");
        let emb_vb = root.pp("embeddings");
        let word_embeddings = if emb_vb.contains_tensor("tok_embeddings.weight") {
            embedding(cfg.vocab_size, cfg.hidden_size, emb_vb.pp("tok_embeddings"))?
        } else {
            embedding(cfg.vocab_size, cfg.hidden_size, root.pp("embed_tokens"))?
        };
        let emb_norm = if emb_vb.contains_tensor("norm.weight") {
            Some(rms_norm(cfg.hidden_size, cfg.rms_norm_eps, emb_vb.pp("norm"))?)
        } else {
            None
        };

        let layers_vb = root.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(UltraBertLayer::load(layers_vb.pp(i), &cfg, i)?);
        }

        let final_norm_vb = if root.contains_tensor("final_norm.weight") {
            root.pp("final_norm")
        } else {
            root.pp("norm")
        };
        let final_norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, final_norm_vb)?;

        let head_dim = cfg.hidden_size / cfg.num_attention_heads;
        let rope = RotaryCache::new(
            head_dim,
            cfg.max_position_embeddings,
            cfg.effective_global_theta(),
            cfg.local_rope_theta,
            root.dtype(),
            root.device(),
        )?;

        Ok(Self {
            word_embeddings,
            emb_norm,
            layers,
            final_norm,
            rope,
            hidden_size: cfg.hidden_size,
            max_position_embeddings: cfg.max_position_embeddings,
        })
    }
}

impl SpanCallEncoder for UltraBertEncoder {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    fn max_position_embeddings(&self) -> usize {
        self.max_position_embeddings
    }

    fn forward(&self, input_ids: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        let mut h = self.word_embeddings.forward(input_ids)?;
        if let Some(ref norm) = self.emb_norm {
            h = norm.forward(&h)?;
        }

        // Convert binary attention_mask [B, L] (1=keep, 0=pad) into additive [B, 1, 1, L] bias.
        let pad_bias = {
            let m = attention_mask.to_dtype(h.dtype())?;
            let ones = Tensor::ones_like(&m)?;
            let inv = (ones - m)?;
            let scaled = (inv * (-1e4_f64))?;
            Some(scaled.unsqueeze(1)?.unsqueeze(1)?)
        };

        for layer in &self.layers {
            h = layer.forward(&h, pad_bias.as_ref(), &self.rope)?;
        }
        self.final_norm.forward(&h)
    }
}
