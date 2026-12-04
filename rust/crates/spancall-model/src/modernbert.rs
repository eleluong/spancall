use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{
    embedding, linear_no_bias, ops::softmax, Embedding, LayerNorm, Linear, VarBuilder,
};
use serde::Deserialize;

use crate::engine::SpanCallEncoder;

#[derive(Debug, Clone, Deserialize)]
struct RopeSubConfig {
    rope_theta: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct RopeParameters {
    full_attention: Option<RopeSubConfig>,
    sliding_attention: Option<RopeSubConfig>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawModernBertConfig {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    max_position_embeddings: usize,
    #[serde(default)]
    layer_norm_eps: Option<f64>,
    #[serde(default)]
    norm_eps: Option<f64>,
    #[serde(default = "default_global_every_n")]
    global_attn_every_n_layers: usize,
    #[serde(default)]
    global_rope_theta: Option<f64>,
    #[serde(default = "default_local_attn")]
    local_attention: usize,
    #[serde(default)]
    local_rope_theta: Option<f64>,
    #[serde(default)]
    rope_parameters: Option<RopeParameters>,
}

fn default_global_every_n() -> usize {
    3
}
fn default_local_attn() -> usize {
    128
}

#[derive(Debug, Clone)]
pub struct ModernBertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f64,
    pub global_attn_every_n_layers: usize,
    pub global_rope_theta: f64,
    pub local_attention: usize,
    pub local_rope_theta: f64,
}

impl ModernBertConfig {
    pub fn from_json_str(s: &str) -> anyhow::Result<Self> {
        let raw: RawModernBertConfig = serde_json::from_str(s)?;
        let layer_norm_eps = raw.layer_norm_eps.or(raw.norm_eps).unwrap_or(1e-5);
        let global_rope_theta = raw
            .global_rope_theta
            .or_else(|| {
                raw.rope_parameters
                    .as_ref()
                    .and_then(|rp| rp.full_attention.as_ref())
                    .map(|f| f.rope_theta)
            })
            .unwrap_or(160_000.0);
        let local_rope_theta = raw
            .local_rope_theta
            .or_else(|| {
                raw.rope_parameters
                    .as_ref()
                    .and_then(|rp| rp.sliding_attention.as_ref())
                    .map(|sl| sl.rope_theta)
            })
            .unwrap_or(10_000.0);
        Ok(Self {
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            intermediate_size: raw.intermediate_size,
            max_position_embeddings: raw.max_position_embeddings,
            layer_norm_eps,
            global_attn_every_n_layers: raw.global_attn_every_n_layers.max(1),
            global_rope_theta,
            local_attention: raw.local_attention,
            local_rope_theta,
        })
    }
}

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmbedding {
    fn new(config: &ModernBertConfig, rope_theta: f64, dev: &Device) -> Result<Self> {
        let dim = config.hidden_size / config.num_attention_heads;
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1.0_f32 / rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        // Keep sin/cos in F32 and cast q/k to F32 around rope (matching HF `apply_rotary_pos_emb`)
        // because BF16's 7 mantissa bits quantize positions and distort rotary products.
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?;
        let max_seq_len = config.max_position_embeddings;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: freqs.sin()?,
            cos: freqs.cos()?,
        })
    }

    fn apply_rotary_emb_qkv(&self, q: &Tensor, k: &Tensor, seq_len: usize) -> Result<(Tensor, Tensor)> {
        let orig_dtype = q.dtype();
        let cos = self.cos.narrow(0, 0, seq_len)?.contiguous()?;
        let sin = self.sin.narrow(0, 0, seq_len)?.contiguous()?;
        let q_f32 = q.to_dtype(DType::F32)?.contiguous()?;
        let k_f32 = k.to_dtype(DType::F32)?.contiguous()?;
        let q_embed = candle_nn::rotary_emb::rope(&q_f32, &cos, &sin)?.to_dtype(orig_dtype)?;
        let k_embed = candle_nn::rotary_emb::rope(&k_f32, &cos, &sin)?.to_dtype(orig_dtype)?;
        Ok((q_embed, k_embed))
    }
}

struct ModernBertAttention {
    qkv: Linear,
    proj: Linear,
    num_attention_heads: usize,
    attention_head_size: usize,
    rotary_emb: Arc<RotaryEmbedding>,
}

impl ModernBertAttention {
    fn load(vb: VarBuilder, config: &ModernBertConfig, rotary_emb: Arc<RotaryEmbedding>) -> Result<Self> {
        let num_attention_heads = config.num_attention_heads;
        let attention_head_size = config.hidden_size / config.num_attention_heads;
        let qkv = linear_no_bias(config.hidden_size, config.hidden_size * 3, vb.pp("Wqkv"))?;
        let proj = linear_no_bias(config.hidden_size, config.hidden_size, vb.pp("Wo"))?;
        Ok(Self {
            qkv,
            proj,
            num_attention_heads,
            attention_head_size,
            rotary_emb,
        })
    }

    fn forward(&self, hidden_states: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        let (b, seq_len, d) = hidden_states.dims3()?;
        let qkv = hidden_states
            .contiguous()?
            .apply(&self.qkv)?
            .reshape((
                b,
                seq_len,
                3,
                self.num_attention_heads,
                self.attention_head_size,
            ))?
            .permute((2, 0, 3, 1, 4))?;

        let q = qkv.get(0)?;
        let k = qkv.get(1)?;
        let v = qkv.get(2)?.contiguous()?;

        let (q, k) = self.rotary_emb.apply_rotary_emb_qkv(&q, &k, seq_len)?;

        let scale = (self.attention_head_size as f64).powf(-0.5);
        let q = (q * scale)?;
        let att = q.matmul(&k.transpose(D::Minus2, D::Minus1)?.contiguous()?)?;
        let att = att.to_dtype(DType::F32)?.broadcast_add(attention_mask)?;
        let att = softmax(&att, D::Minus1)?.to_dtype(hidden_states.dtype())?;
        let xs = att.matmul(&v)?;
        let xs = xs.transpose(1, 2)?.contiguous()?.reshape((b, seq_len, d))?;
        xs.apply(&self.proj)
    }
}

/// Computes bias-free LayerNorm in F32 (matching PyTorch CUDA `F.layer_norm`
/// internal accumulation) and casts back to the activation dtype.
struct F32LayerNorm(LayerNorm);

impl F32LayerNorm {
    fn load(size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get(size, "weight")?.to_dtype(DType::F32)?;
        Ok(Self(LayerNorm::new_no_bias(weight, eps)))
    }
}

impl Module for F32LayerNorm {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let orig_dtype = xs.dtype();
        let xs_f32 = xs.to_dtype(DType::F32)?;
        self.0.forward(&xs_f32)?.to_dtype(orig_dtype)
    }
}

struct ModernBertMLP {
    wi: Linear,
    wo: Linear,
}

impl ModernBertMLP {
    fn load(vb: VarBuilder, config: &ModernBertConfig) -> Result<Self> {
        let wi = linear_no_bias(
            config.hidden_size,
            config.intermediate_size * 2,
            vb.pp("Wi"),
        )?;
        let wo = linear_no_bias(config.intermediate_size, config.hidden_size, vb.pp("Wo"))?;
        Ok(Self { wi, wo })
    }
}

impl Module for ModernBertMLP {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = xs.contiguous()?.apply(&self.wi)?;
        let xs = xs.chunk(2, D::Minus1)?;
        let dt = xs[0].dtype();
        let gelu = xs[0].to_dtype(DType::F32)?.gelu_erf()?.to_dtype(dt)?;
        let act = (gelu * &xs[1])?.contiguous()?;
        act.apply(&self.wo)
    }
}

struct ModernBertLayer {
    attn: ModernBertAttention,
    mlp: ModernBertMLP,
    attn_norm: Option<F32LayerNorm>,
    mlp_norm: F32LayerNorm,
    uses_local_attention: bool,
}

impl ModernBertLayer {
    fn load(
        vb: VarBuilder,
        config: &ModernBertConfig,
        rotary_emb: Arc<RotaryEmbedding>,
        uses_local_attention: bool,
    ) -> Result<Self> {
        let attn = ModernBertAttention::load(vb.pp("attn"), config, rotary_emb)?;
        let mlp = ModernBertMLP::load(vb.pp("mlp"), config)?;
        let attn_norm = if vb.contains_tensor("attn_norm.weight") {
            Some(F32LayerNorm::load(
                config.hidden_size,
                config.layer_norm_eps,
                vb.pp("attn_norm"),
            )?)
        } else {
            None
        };
        let mlp_norm = F32LayerNorm::load(
            config.hidden_size,
            config.layer_norm_eps,
            vb.pp("mlp_norm"),
        )?;
        Ok(Self {
            attn,
            mlp,
            attn_norm,
            mlp_norm,
            uses_local_attention,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        global_attention_mask: &Tensor,
        local_attention_mask: &Tensor,
    ) -> Result<Tensor> {
        let residual = xs.clone();
        let xs = match &self.attn_norm {
            Some(norm) => xs.apply(norm)?,
            None => xs.clone(),
        };
        let attention_mask = if self.uses_local_attention {
            global_attention_mask.broadcast_add(local_attention_mask)?
        } else {
            global_attention_mask.clone()
        };
        let xs = (self.attn.forward(&xs, &attention_mask)? + residual)?;
        let mlp_out = xs.apply(&self.mlp_norm)?.apply(&self.mlp)?;
        xs + mlp_out
    }
}

fn prepare_4d_attention_mask(mask: &Tensor) -> Result<Tensor> {
    let bsz = mask.dim(0)?;
    let src_len = mask.dim(1)?;
    let expanded = mask
        .unsqueeze(1)?
        .unsqueeze(2)?
        .expand((bsz, 1, src_len, src_len))?
        .to_dtype(DType::F32)?;
    let inverted = (1.0 - expanded)?;
    inverted * (-1e4_f64)
}

fn get_local_attention_mask(
    seq_len: usize,
    max_distance: usize,
    device: &Device,
) -> Result<Tensor> {
    let mut mask = vec![0.0_f32; seq_len * seq_len];
    for i in 0..seq_len {
        for j in 0..seq_len {
            if i.abs_diff(j) > max_distance {
                mask[i * seq_len + j] = -1e4_f32;
            }
        }
    }
    Tensor::from_vec(mask, (1, 1, seq_len, seq_len), device)
}

const MAX_LOCAL_MASK_CACHE_ENTRIES: usize = 16;

pub struct ModernBertEncoder {
    word_embeddings: Embedding,
    norm: F32LayerNorm,
    layers: Vec<ModernBertLayer>,
    final_norm: F32LayerNorm,
    local_attention_size: usize,
    hidden_size: usize,
    max_position_embeddings: usize,
    device: Device,
    /// Bounded FIFO-evicted `[1, 1, L, L]` sliding-window bias cache keyed by sequence length.
    ///
    /// Building this is `O(L^2)` on the host; at long context that dominates
    /// forward latency and allocates hundreds of MB per call, so we memoise up
    /// to `MAX_LOCAL_MASK_CACHE_ENTRIES` distinct lengths.
    local_mask_cache: Mutex<(HashMap<usize, Tensor>, VecDeque<usize>)>,
}

impl ModernBertEncoder {
    /// Load ModernBERT trunk from `vb.pp("backbone")` (matching `export_candle_bundle`).
    pub fn load(vb: VarBuilder, config_json: &str) -> anyhow::Result<Self> {
        let config = ModernBertConfig::from_json_str(config_json)?;
        let root = vb.pp("backbone");

        let word_embeddings = embedding(
            config.vocab_size,
            config.hidden_size,
            root.pp("embeddings.tok_embeddings"),
        )?;
        let norm = F32LayerNorm::load(
            config.hidden_size,
            config.layer_norm_eps,
            root.pp("embeddings.norm"),
        )?;

        let global_rotary_emb = Arc::new(RotaryEmbedding::new(
            &config,
            config.global_rope_theta,
            root.device(),
        )?);
        let local_rotary_emb = Arc::new(RotaryEmbedding::new(
            &config,
            config.local_rope_theta,
            root.device(),
        )?);

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer_id in 0..config.num_hidden_layers {
            let layer_uses_local_attention = layer_id % config.global_attn_every_n_layers != 0;
            layers.push(ModernBertLayer::load(
                root.pp(format!("layers.{layer_id}")),
                &config,
                if layer_uses_local_attention {
                    local_rotary_emb.clone()
                } else {
                    global_rotary_emb.clone()
                },
                layer_uses_local_attention,
            )?);
        }

        let final_norm = F32LayerNorm::load(
            config.hidden_size,
            config.layer_norm_eps,
            root.pp("final_norm"),
        )?;

        let device = root.device().clone();
        Ok(Self {
            word_embeddings,
            norm,
            layers,
            final_norm,
            local_attention_size: config.local_attention,
            hidden_size: config.hidden_size,
            max_position_embeddings: config.max_position_embeddings,
            device,
            local_mask_cache: Mutex::new((HashMap::new(), VecDeque::new())),
        })
    }

    fn local_attention_mask(&self, seq_len: usize) -> Result<Tensor> {
        if let Ok(cache) = self.local_mask_cache.lock() {
            if let Some(t) = cache.0.get(&seq_len) {
                return Ok(t.clone());
            }
        }
        let mask = get_local_attention_mask(
            seq_len,
            self.local_attention_size / 2,
            &self.device,
        )?;
        if let Ok(mut cache) = self.local_mask_cache.lock() {
            let (map, order) = &mut *cache;
            if !map.contains_key(&seq_len) {
                while map.len() >= MAX_LOCAL_MASK_CACHE_ENTRIES {
                    if let Some(oldest) = order.pop_front() {
                        map.remove(&oldest);
                    } else {
                        break;
                    }
                }
                map.insert(seq_len, mask.clone());
                order.push_back(seq_len);
            }
        }
        Ok(mask)
    }
}

impl SpanCallEncoder for ModernBertEncoder {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    fn max_position_embeddings(&self) -> usize {
        self.max_position_embeddings
    }

    fn forward(&self, input_ids: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        let seq_len = input_ids.dim(1)?;
        let mut xs = input_ids
            .apply(&self.word_embeddings)?
            .apply(&self.norm)?;
        let global_attention_mask = prepare_4d_attention_mask(attention_mask)?;
        let local_attention_mask = self.local_attention_mask(seq_len)?;
        for layer in &self.layers {
            xs = layer.forward(&xs, &global_attention_mask, &local_attention_mask)?;
        }
        xs.apply(&self.final_norm)
    }
}
