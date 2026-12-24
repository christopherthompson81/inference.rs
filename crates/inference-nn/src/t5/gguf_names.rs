//! llama.cpp's names for T5's tensors (`t5`, `t5encoder`) against the Hugging Face ones.

const TOP_NAMES: [(&str, &str); 4] = [
    ("token_embd.weight", "shared.weight"),
    ("output.weight", "lm_head.weight"),
    ("enc.output_norm.weight", "encoder.final_layer_norm.weight"),
    ("dec.output_norm.weight", "decoder.final_layer_norm.weight"),
];
const SELF_ATTENTION: [(&str, &str); 6] = [
    ("attn_q.weight", "layer.0.SelfAttention.q.weight"),
    ("attn_k.weight", "layer.0.SelfAttention.k.weight"),
    ("attn_v.weight", "layer.0.SelfAttention.v.weight"),
    ("attn_o.weight", "layer.0.SelfAttention.o.weight"),
    (
        "attn_rel_b.weight",
        "layer.0.SelfAttention.relative_attention_bias.weight",
    ),
    ("attn_norm.weight", "layer.0.layer_norm.weight"),
];
const CROSS_ATTENTION: [(&str, &str); 5] = [
    ("cross_attn_q.weight", "layer.1.EncDecAttention.q.weight"),
    ("cross_attn_k.weight", "layer.1.EncDecAttention.k.weight"),
    ("cross_attn_v.weight", "layer.1.EncDecAttention.v.weight"),
    ("cross_attn_o.weight", "layer.1.EncDecAttention.o.weight"),
    ("cross_attn_norm.weight", "layer.1.layer_norm.weight"),
];
// under a block's last layer; `ffn_up` is the plain layer's input projection and the gated one's ungated half
const FEED_FORWARD: [(&str, &str); 5] = [
    ("ffn_gate.weight", "DenseReluDense.wi_0.weight"),
    ("ffn_up.weight", "DenseReluDense.wi_1.weight"),
    ("ffn_up.weight", "DenseReluDense.wi.weight"),
    ("ffn_down.weight", "DenseReluDense.wo.weight"),
    ("ffn_norm.weight", "layer_norm.weight"),
];
// each stack's block prefix in either naming and the index of its feed-forward layer
const STACKS: [(&str, &str, &str); 2] = [
    ("enc.blk.", "encoder.block.", "layer.1."),
    ("dec.blk.", "decoder.block.", "layer.2."),
];

/// The gate a feed-forward has only when it is gated.
pub const T5_GGUF_GATE: &str = "enc.blk.0.ffn_gate.weight";

/// The Hugging Face name of a GGUF tensor, whose model's feed-forwards are `gated` or plain.
pub fn t5_native_name(gguf_name: &str, gated: bool) -> Option<String> {
    if let Some((_, native)) = TOP_NAMES.iter().find(|(gguf, _)| *gguf == gguf_name) {
        return Some(native.to_string());
    }
    STACKS.iter().find_map(|(gguf_stack, stack, last_layer)| {
        let (block, tensor) = gguf_name.strip_prefix(gguf_stack)?.split_once('.')?;
        if let Some((_, native)) = SELF_ATTENTION
            .iter()
            .chain(&CROSS_ATTENTION)
            .find(|(gguf, _)| *gguf == tensor)
        {
            return Some(format!("{stack}{block}.{native}"));
        }
        let up = if gated { "wi_1." } else { "wi." };
        let (_, native) = FEED_FORWARD.iter().find(|(gguf, native)| {
            *gguf == tensor && (tensor != "ffn_up.weight" || native.contains(up))
        })?;
        Some(format!("{stack}{block}.{last_layer}{native}"))
    })
}

/// The GGUF name of a Hugging Face tensor.
pub fn t5_gguf_name(native_name: &str) -> Option<String> {
    if let Some((gguf, _)) = TOP_NAMES.iter().find(|(_, native)| *native == native_name) {
        return Some(gguf.to_string());
    }
    STACKS.iter().find_map(|(gguf_stack, stack, last_layer)| {
        let (block, tensor) = native_name.strip_prefix(stack)?.split_once('.')?;
        let feed_forward = tensor.strip_prefix(last_layer);
        let found = FEED_FORWARD
            .iter()
            .find(|(_, native)| feed_forward == Some(*native))
            .or_else(|| {
                SELF_ATTENTION
                    .iter()
                    .chain(&CROSS_ATTENTION)
                    .find(|(_, native)| *native == tensor)
            });
        found.map(|(gguf, _)| format!("{gguf_stack}{block}.{gguf}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama_cpp_names_map_onto_transformers_and_back() {
        for (gguf, native, gated) in [
            ("token_embd.weight", "shared.weight", true),
            ("output.weight", "lm_head.weight", true),
            (
                "enc.output_norm.weight",
                "encoder.final_layer_norm.weight",
                true,
            ),
            (
                "enc.blk.0.attn_rel_b.weight",
                "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
                true,
            ),
            (
                "enc.blk.23.ffn_gate.weight",
                "encoder.block.23.layer.1.DenseReluDense.wi_0.weight",
                true,
            ),
            (
                "enc.blk.23.ffn_up.weight",
                "encoder.block.23.layer.1.DenseReluDense.wi_1.weight",
                true,
            ),
            (
                "enc.blk.2.ffn_up.weight",
                "encoder.block.2.layer.1.DenseReluDense.wi.weight",
                false,
            ),
            (
                "dec.blk.2.ffn_up.weight",
                "decoder.block.2.layer.2.DenseReluDense.wi.weight",
                false,
            ),
            (
                "dec.blk.2.ffn_norm.weight",
                "decoder.block.2.layer.2.layer_norm.weight",
                false,
            ),
            (
                "dec.blk.2.cross_attn_o.weight",
                "decoder.block.2.layer.1.EncDecAttention.o.weight",
                false,
            ),
            (
                "dec.blk.2.cross_attn_norm.weight",
                "decoder.block.2.layer.1.layer_norm.weight",
                false,
            ),
        ] {
            assert_eq!(
                t5_native_name(gguf, gated).as_deref(),
                Some(native),
                "{gguf}"
            );
            assert_eq!(t5_gguf_name(native).as_deref(), Some(gguf), "{native}");
        }
        assert_eq!(
            t5_native_name("dec.blk.0.cross_attn_rel_b.weight", false),
            None
        );
    }
}
