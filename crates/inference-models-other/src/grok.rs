//! Grok 1 (`GrokForCausalLM`): sandwich-normed blocks of two GELU-gated experts a token, with capped attention scores.

use inference_quant::{QuantizedConfig, ShardedVarBuilder, StoredPart};
use inference_tensor::Result;
use serde::Serialize;

use crate::{
    decoder::{
        DecoderSpec, ModuleNames, MoeRouting, MoeSpec, NormNames, RopeKind, RouterScore,
        RouterSpec, ScoredRouting,
    },
    layers::Activation,
    moe::ExpertProjNames,
    serde_default_fn,
};

const ATTENTION_CAP: f32 = 30.;

serde_default_fn!(bool, default_true, true);
serde_default_fn!(f32, default_rope_theta, 10_000.);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct GrokConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_local_experts: usize,
    pub num_experts_per_tok: usize,
    pub hidden_act: Activation,
    pub rms_norm_eps: f64,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// The attention scores' scale, in place of `1 / sqrt(head_dim)`.
    pub attn_output_multiplier: f32,
    pub embedding_multiplier_scale: f64,
    pub output_multiplier_scale: f64,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl GrokConfig {
    pub fn decoder_spec(&self) -> Result<DecoderSpec> {
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim: self.hidden_size / self.num_attention_heads,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeKind::Default {
                theta: self.rope_theta,
            },
            max_position_embeddings: self.max_position_embeddings,
            softmax_scale: Some(self.attn_output_multiplier),
            attn_softcap: Some(ATTENTION_CAP),
            embed_scale: Some(self.embedding_multiplier_scale),
            logit_scale: Some(self.output_multiplier_scale),
            o_proj_name: Some("linear"),
            norm_names: NormNames {
                input: Some("rms_norm"),
                post_attn: Some("rms_norm_1"),
                pre_ffn: Some("rms_norm_2"),
                post_ffn: Some("rms_norm_3"),
                last: "rms_norm",
            },
            module_names: ModuleNames {
                model: "transformer",
                embed_tokens: "in_out_embed",
                layers: "decoder_layer",
                self_attn: "multi_head_attention",
                ..ModuleNames::HF
            },
            router: RouterSpec {
                name: "router",
                ..Default::default()
            },
            experts_name: Some("moe"),
            moe: Some(MoeSpec {
                num_experts: self.num_local_experts,
                intermediate_size: self.intermediate_size,
                // the norm after the experts takes their weights' sum out
                routing: MoeRouting::Scored(ScoredRouting {
                    k: self.num_experts_per_tok,
                    score: RouterScore::Softmax,
                    renormalize: false,
                    scale: 1.,
                    softcap: None,
                    bias: None,
                }),
                quantized_router: false,
                expert_names: ExpertProjNames::GROK,
                name: "",
                dense_layers: Vec::new(),
                cuda_decode_graphs: true,
                shared_expert: None,
            }),
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }

    pub fn place(
        &self,
        spec: DecoderSpec,
        vb: ShardedVarBuilder,
    ) -> (DecoderSpec, ShardedVarBuilder) {
        let parts = [
            StoredPart::whole("q_proj", "query"),
            StoredPart::whole("k_proj", "key"),
            StoredPart::whole("v_proj", "value"),
        ];
        (spec, vb.with_stored_parts(&parts))
    }
}
