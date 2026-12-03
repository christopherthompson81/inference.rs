//! UBTree (inclusionAI): a DFlash backbone whose candidate selector derives its bigram codebooks from the target's
//! token embedding and scales its two score terms per draft depth.

use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Device, Result, Tensor};

pub const ARCHITECTURE: &str = "UBTree";
pub const SELECTOR_PREFIX: &str = "ubtree_selector";
// vocabulary rows embedded and factorized per pass when the codebooks are built
const FACTORIZE_CHUNK: usize = 4096;

#[derive(Debug, Clone, inference_json::FromJson, Default)]
pub struct UBTreeConfig {
    pub candidate_k: usize,
    pub rank: usize,
    pub factorizer_hidden_width: usize,
    pub target_embedding_dim: usize,
    pub depth_condition_count: usize,
    pub tree_budget: Option<usize>,
    pub token_factorizer: Option<String>,
}

const TARGET_EMBEDDING_MLP: &str = "target_embedding_mlp";

struct FactorMlp {
    input: Tensor,
    output: Tensor,
}

impl FactorMlp {
    fn load(vb: &ShardedVarBuilder, cfg: &UBTreeConfig) -> Result<Self> {
        Ok(Self {
            input: vb.pp("input_projection").get(
                (cfg.factorizer_hidden_width, cfg.target_embedding_dim),
                "weight",
            )?,
            output: vb
                .pp("output_projection")
                .get((cfg.rank, cfg.factorizer_hidden_width), "weight")?,
        })
    }

    fn forward(&self, rows: &Tensor) -> Result<Tensor> {
        rows.to_dtype(self.input.dtype())?
            .broadcast_matmul(&self.input.t()?)?
            .silu()?
            .broadcast_matmul(&self.output.t()?)
    }
}

/// The MLPs that map each target token embedding to its predecessor and successor factors.
pub struct TokenFactorizer {
    predecessor: FactorMlp,
    successor: FactorMlp,
}

impl TokenFactorizer {
    pub fn load(vb: &ShardedVarBuilder, cfg: &UBTreeConfig) -> Result<Self> {
        if let Some(kind) = cfg.token_factorizer.as_deref()
            && kind != TARGET_EMBEDDING_MLP
        {
            inference_tensor::bail!("UBTree token_factorizer `{kind}` is unsupported");
        }
        let vb = vb.pp("tied_token_factorizer");
        Ok(Self {
            predecessor: FactorMlp::load(&vb.pp("predecessor_mlp"), cfg)?,
            successor: FactorMlp::load(&vb.pp("successor_mlp"), cfg)?,
        })
    }

    /// The `[vocab, rank]` predecessor and successor codebooks over the first `vocab` target tokens.
    pub fn codebooks(
        &self,
        vocab: usize,
        device: &Device,
        embed: &dyn Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let mut predecessor = Vec::new();
        let mut successor = Vec::new();
        for start in (0..vocab).step_by(FACTORIZE_CHUNK) {
            let end = (start + FACTORIZE_CHUNK).min(vocab);
            let ids = (start..end)
                .map(u32::try_from)
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(inference_tensor::Error::wrap)?;
            let rows = embed(&Tensor::from_vec(ids, (end - start,), device)?)?;
            let rows = rows.reshape((end - start, ()))?;
            predecessor.push(self.predecessor.forward(&rows)?);
            successor.push(self.successor.forward(&rows)?);
        }
        Ok((Tensor::cat(&predecessor, 0)?, Tensor::cat(&successor, 0)?))
    }
}

/// Per-depth weights of the selector's unary (target logit) and correction (bigram) terms, F32 `[depths]`.
pub struct DepthScales {
    unary: Tensor,
    correction: Tensor,
}

impl DepthScales {
    pub fn load(vb: &ShardedVarBuilder, depths: usize, device: &Device) -> Result<Self> {
        let vb = vb.pp("depth_conditioner");
        let scale = |name: &str| -> Result<Tensor> {
            vb.get_unchecked(name)?
                .to_dtype(DType::F32)?
                .reshape(depths)?
                .exp()?
                .to_device(device)
        };
        Ok(Self {
            unary: scale("unary_log_scale")?,
            correction: scale("correction_log_scale")?,
        })
    }

    fn by_depth(scales: &Tensor, values: &Tensor, positions: usize) -> Result<Tensor> {
        let scales = scales
            .narrow(0, 0, positions)?
            .to_dtype(values.dtype())?
            .reshape((1, positions, 1))?;
        values.broadcast_mul(&scales)
    }

    /// `logits` `[batch, positions, vocab]` with each position's unary scale.
    pub fn scale_unary(&self, logits: &Tensor) -> Result<Tensor> {
        let positions = logits.dim(1)?;
        Self::by_depth(&self.unary, logits, positions)
    }

    /// `projected` `[batch * positions, rank]` with each position's correction scale.
    pub fn scale_correction(&self, projected: &Tensor, positions: usize) -> Result<Tensor> {
        let (rows, rank) = projected.dims2()?;
        Self::by_depth(
            &self.correction,
            &projected.reshape((rows / positions, positions, rank))?,
            positions,
        )?
        .reshape((rows, rank))
    }
}

/// Best-first tree over the edge lattice: `edges` `[depths, k, k]` log-probabilities (row: the parent's candidate,
/// or any row at depth 0 where the anchor is the parent), `candidates` `[depths, k]`. Returns `budget` nodes in
/// selection order as (token, parent node, 0 = the root), every parent chosen before its children.
pub fn best_first_tree(
    edges: &[f32],
    candidates: &[u32],
    depths: usize,
    k: usize,
    budget: usize,
) -> Vec<(u32, usize)> {
    // frontier entries: (score, parent node, parent depth, parent candidate index, candidate index)
    let mut nodes: Vec<(u32, usize, usize, usize, f32)> = Vec::with_capacity(budget);
    let mut frontier: Vec<(f32, usize, usize, usize, usize)> =
        (0..k).map(|c| (edges[c], 0, 0, 0, c)).collect();
    while nodes.len() < budget && !frontier.is_empty() {
        let best = frontier
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.0.total_cmp(&b.1.0).then(b.0.cmp(&a.0)))
            .map(|(i, _)| i)
            .expect("frontier is not empty");
        let (score, parent, depth, _, cand) = frontier.swap_remove(best);
        nodes.push((candidates[depth * k + cand], parent, depth, cand, score));
        let node = nodes.len();
        if depth + 1 < depths {
            let row = ((depth + 1) * k + cand) * k;
            frontier.extend((0..k).map(|c| (score + edges[row + c], node, depth + 1, cand, c)));
        }
    }
    nodes.into_iter().map(|(t, p, ..)| (t, p)).collect()
}
