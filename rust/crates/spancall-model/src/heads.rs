use candle_core::{DType, IndexOp, Result, Tensor};
use candle_nn::{embedding, layer_norm, linear, Embedding, LayerNorm, Linear, Module, VarBuilder};

/// H1 — Scores candidate `<|tool|>` anchors over `[H_tau_t; H_CLS]`.
///
/// Mirrors `spancall/model/heads.py::ToolHead`:
///   `mlp.0`: Linear(2 * d, d)
///   `GELU`
///   `mlp.2`: Linear(d, 1)
///
/// Executes strictly in `DType::F32` and calls `.contiguous()` before every
/// linear projection (Metal safety: candle#3138).
pub struct ToolHead {
    fc1: Linear,
    fc2: Linear,
    pub hidden_dim: usize,
}

impl ToolHead {
    pub fn load(vb: VarBuilder, hidden_dim: usize) -> Result<Self> {
        let mlp = vb.pp("mlp");
        let fc1 = linear(hidden_dim * 2, hidden_dim, mlp.pp("0"))?;
        let fc2 = linear(hidden_dim, 1, mlp.pp("2"))?;
        Ok(Self {
            fc1,
            fc2,
            hidden_dim,
        })
    }

    /// `tool_token_embeddings`: `[B, T, d]`, `cls_embedding`: `[B, d]` (or `[B, 1, d]`).
    /// Returns `[B, T]` F32 logits.
    pub fn forward(
        &self,
        tool_token_embeddings: &Tensor,
        cls_embedding: Option<&Tensor>,
    ) -> Result<Tensor> {
        let tool_h = tool_token_embeddings.to_dtype(DType::F32)?.contiguous()?;
        let (b, t, d) = tool_h.dims3()?;
        let cls = match cls_embedding {
            Some(c) => {
                let c = c.to_dtype(DType::F32)?;
                if c.rank() == 2 {
                    c.unsqueeze(1)?
                } else {
                    c
                }
            }
            None => tool_h.mean_keepdim(1)?,
        };
        let cls = cls.expand((b, t, d))?.contiguous()?;
        let inp = Tensor::cat(&[&tool_h, &cls], 2)?.contiguous()?;
        let h = self.fc1.forward(&inp)?.gelu_erf()?;
        let logits = self.fc2.forward(&h.contiguous()?)?.squeeze(2)?;
        Ok(logits)
    }
}

/// Lean H3 — Boundary-factorized span pointer strictly over candidate spans.
///
/// Mirrors `spancall/lean/model.py::LeanPointerHead`:
///   `q_k = query_proj(query_norm(H_pi_k))`
///   `K_s = start_proj(H)`, `K_e = end_proj(H)`
///   `M(k, c) = (q_k^T K_{s,i} + q_k^T K_{e,j}) / sqrt(d_h) + width_bias[min(j - i, W_max)]`
///
/// Invalid / `-1`-padded candidate slots are masked to `-1e4`.
pub struct LeanPointerHead {
    query_norm: LayerNorm,
    query_proj: Linear,
    start_proj: Linear,
    end_proj: Linear,
    width_bias: Embedding,
    pub hidden_dim: usize,
    pub head_dim: usize,
    pub max_span_width: usize,
    scale: f64,
}

impl LeanPointerHead {
    pub fn load(
        vb: VarBuilder,
        hidden_dim: usize,
        head_dim: usize,
        max_span_width: usize,
    ) -> Result<Self> {
        let query_norm = layer_norm(hidden_dim, 1e-5, vb.pp("query_norm"))?;
        let query_proj = linear(hidden_dim, head_dim, vb.pp("query_proj"))?;
        let start_proj = linear(hidden_dim, head_dim, vb.pp("start_proj"))?;
        let end_proj = linear(hidden_dim, head_dim, vb.pp("end_proj"))?;
        let width_bias = embedding(max_span_width + 1, 1, vb.pp("width_bias"))?;
        Ok(Self {
            query_norm,
            query_proj,
            start_proj,
            end_proj,
            width_bias,
            hidden_dim,
            head_dim,
            max_span_width,
            scale: (head_dim as f64).sqrt(),
        })
    }

    /// Computes `[B, K, C]` span logits given:
    /// - `param_token_embeddings`: `[B, K, d]`
    /// - `sequence_embeddings`: `[B, L, d]`
    /// - `cand_starts` / `cand_ends`: `[B, K, C]` I64 tensors (padded with `-1`)
    pub fn forward(
        &self,
        param_token_embeddings: &Tensor,
        sequence_embeddings: &Tensor,
        cand_starts: &Tensor,
        cand_ends: &Tensor,
    ) -> Result<Tensor> {
        let param_h = param_token_embeddings.to_dtype(DType::F32)?.contiguous()?;
        let seq_h = sequence_embeddings.to_dtype(DType::F32)?.contiguous()?;

        let q_normed = self.query_norm.forward(&param_h)?.contiguous()?;
        let q = self.query_proj.forward(&q_normed)?.contiguous()?; // [B, K, d_h]
        let k_s = self.start_proj.forward(&seq_h)?.contiguous()?; // [B, L, d_h]
        let k_e = self.end_proj.forward(&seq_h)?.contiguous()?; // [B, L, d_h]

        let k_s_t = k_s.transpose(1, 2)?.contiguous()?;
        let k_e_t = k_e.transpose(1, 2)?.contiguous()?;

        let start_logits = (q.matmul(&k_s_t)? / self.scale)?; // [B, K, L]
        let end_logits = (q.matmul(&k_e_t)? / self.scale)?; // [B, K, L]

        self.score_candidates(&start_logits, &end_logits, cand_starts, cand_ends)
    }

    pub fn score_candidates(
        &self,
        start_logits: &Tensor,
        end_logits: &Tensor,
        cand_starts: &Tensor,
        cand_ends: &Tensor,
    ) -> Result<Tensor> {
        let (b, k, l) = start_logits.dims3()?;
        let (_, _, c) = cand_starts.dims3()?;
        if c == 0 || l == 0 {
            return Tensor::zeros((b, k, c), DType::F32, start_logits.device());
        }

        let dev = start_logits.device();
        let max_l = (l - 1) as i64;
        let zero = Tensor::zeros_like(cand_starts)?;
        let max_l_t = Tensor::full(max_l, cand_starts.shape(), dev)?;
        let safe_s = cand_starts.maximum(&zero)?.minimum(&max_l_t)?;
        let safe_e = cand_ends.maximum(&zero)?.minimum(&max_l_t)?;

        let safe_s_u32 = safe_s.to_dtype(DType::U32)?;
        let safe_e_u32 = safe_e.to_dtype(DType::U32)?;

        let s_ij = start_logits.gather(&safe_s_u32, 2)?;
        let e_ij = end_logits.gather(&safe_e_u32, 2)?;

        let w_max_t = Tensor::full(self.max_span_width as i64, cand_starts.shape(), dev)?;
        let width = cand_ends
            .sub(cand_starts)?
            .maximum(&zero)?
            .minimum(&w_max_t)?
            .to_dtype(DType::U32)?;
        let r = self.width_bias.forward(&width)?.squeeze(3)?; // [B, K, C]

        let scores = ((s_ij + e_ij)? + r)?;

        // Valid mask: (s >= 0) & (e >= 0) & (s < L) & (e < L)
        let l_t = Tensor::full(l as i64, cand_starts.shape(), dev)?;
        let valid_s0 = cand_starts.ge(&zero)?;
        let valid_e0 = cand_ends.ge(&zero)?;
        let valid_sl = cand_starts.lt(&l_t)?;
        let valid_el = cand_ends.lt(&l_t)?;
        let valid = valid_s0
            .mul(&valid_e0)?
            .mul(&valid_sl)?
            .mul(&valid_el)?;

        let neg_inf = Tensor::full(-1e4_f32, scores.shape(), dev)?;
        valid.where_cond(&scores, &neg_inf)
    }
}

/// Gather `[B, N, d]` rows from `[B, L, d]` using `[B, N]` I64 token positions.
pub fn gather_token_embeddings(h: &Tensor, positions: &Tensor) -> Result<Tensor> {
    let (b, l, d) = h.dims3()?;
    let (_, n) = positions.dims2()?;
    let dev = h.device();
    let max_l = (l.saturating_sub(1)) as i64;
    let zero = Tensor::zeros_like(positions)?;
    let max_t = Tensor::full(max_l, positions.shape(), dev)?;
    let clamped = positions.maximum(&zero)?.minimum(&max_t)?.to_dtype(DType::U32)?;
    let idx = clamped.unsqueeze(2)?.expand((b, n, d))?.contiguous()?;
    let gathered = h.contiguous()?.gather(&idx, 1)?;
    Ok(gathered.contiguous()?)
}

/// Extract row 0 `[B, d]` from `[B, L, d]`, contiguous for Metal safety.
pub fn extract_cls_embedding(h: &Tensor, cls_positions: Option<&Tensor>) -> Result<Tensor> {
    match cls_positions {
        Some(pos) => {
            let p2 = if pos.rank() == 1 {
                pos.unsqueeze(1)?
            } else {
                pos.clone()
            };
            gather_token_embeddings(h, &p2)?.squeeze(1)?.contiguous()
        }
        None => h.i((.., 0, ..))?.contiguous(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_nn::VarMap;

    #[test]
    fn test_pointer_head_padding_mask() -> Result<()> {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let head = LeanPointerHead::load(vb.pp("pointer_head"), 8, 4, 4)?;
        let param_h = Tensor::zeros((1, 1, 8), DType::F32, &dev)?;
        let seq_h = Tensor::zeros((1, 5, 8), DType::F32, &dev)?;
        let starts = Tensor::new(&[[[0i64, -1i64]]], &dev)?;
        let ends = Tensor::new(&[[[2i64, -1i64]]], &dev)?;
        let out = head.forward(&param_h, &seq_h, &starts, &ends)?;
        let vals = out.to_vec3::<f32>()?;
        assert!((vals[0][0][1] - (-1e4_f32)).abs() < 1e-3);
        Ok(())
    }

    #[test]
    fn test_tool_head_shapes() -> Result<()> {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let head = ToolHead::load(vb.pp("tool_head"), 8)?;
        let tool_h = Tensor::zeros((1, 3, 8), DType::F32, &dev)?;
        let cls_h = Tensor::zeros((1, 8), DType::F32, &dev)?;
        let out = head.forward(&tool_h, Some(&cls_h))?;
        assert_eq!(out.dims(), &[1, 3]);
        Ok(())
    }
}
