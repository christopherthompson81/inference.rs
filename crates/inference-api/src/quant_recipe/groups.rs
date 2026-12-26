use std::collections::{BTreeMap, BTreeSet};

use inference_tensor::quantized::gguf_file::Header;
use itertools::Itertools;

use super::{Group, Ladder, Recipe};
use crate::gguf_requantize::writable_type;

// the routed experts, most of a large model, get a group for each third of their layers: early drift feeds every
// router after it
const EXPERT_BANDS: [&str; 3] = ["experts_early", "experts_middle", "experts_late"];
const LADDER: [&str; 5] = ["iq4_kss", "iq4_ks", "q5_k", "q6_k", "q8_0"];
const EMBEDDING_LADDER: [&str; 4] = ["q4_k", "q5_k", "q6_k", "q8_0"];
const SMALL: &str = "iq4_ks";
const EMBEDDING: &str = "q4_k";
const LARGE: &str = "q6_k";
const LARGEST: &str = "q8_0";
const BLOCK: &str = "blk";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Embedding,
    PerLayerEmbedding,
    Output,
    Attention,
    Recurrent,
    // what a recurrent layer writes, more sensitive than its other projections
    RecurrentOut,
    FeedForward,
    SharedExperts,
    Experts(usize),
    HyperConnections,
    // no score runs the draft head, so its types all price alike: it takes a rule in place of a group
    Mtp,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::Embedding => "token_embd",
            Self::PerLayerEmbedding => "per_layer_embd",
            Self::Output => "output",
            Self::Attention => "attention",
            Self::Recurrent => "recurrent",
            Self::RecurrentOut => "recurrent_out",
            Self::FeedForward => "ffn",
            Self::SharedExperts => "shared_experts",
            Self::Experts(band) => EXPERT_BANDS[band],
            Self::HyperConnections => "hyper_connections",
            Self::Mtp => "mtp",
        }
    }

    fn ladder(self) -> &'static [&'static str] {
        match self {
            Self::Embedding | Self::PerLayerEmbedding => &EMBEDDING_LADDER,
            _ => &LADDER,
        }
    }

    // where the search starts
    fn start(self) -> &'static str {
        match self {
            Self::Embedding | Self::PerLayerEmbedding => EMBEDDING,
            Self::Experts(_) | Self::FeedForward => SMALL,
            Self::SharedExperts | Self::RecurrentOut | Self::HyperConnections => LARGEST,
            _ => LARGE,
        }
    }
}

/// A recipe over the groups a model's tensors fall into, each at a middling type, and the matrices left as the source
/// stores them (routers, small or oddly shaped ones).
#[derive(Debug, Clone)]
pub struct Discovered {
    pub recipe: Recipe,
    pub left: Vec<String>,
}

// a layer's number and its tensor's name, or the whole name
fn split(name: &str) -> (Option<usize>, &str) {
    let block = name.strip_prefix(BLOCK).and_then(|n| n.strip_prefix('.'));
    let layer = block.and_then(|n| n.split_once('.'));
    match layer.and_then(|(layer, rest)| Some((layer.parse().ok()?, rest))) {
        Some((layer, rest)) => (Some(layer), rest),
        None => (None, name),
    }
}

/// The groups of a GGUF's tensors, by their names and shapes.
pub fn discover(header: &Header) -> Discovered {
    let names = || header.tensor_order.iter().map(String::as_str);
    let recurrent: BTreeSet<_> = names()
        .map(split)
        .filter(|(_, tensor)| tensor.starts_with("ssm_"))
        .filter_map(|(layer, _)| layer)
        .collect();
    let routed: Vec<usize> = names()
        .map(split)
        .filter(|(_, tensor)| tensor.ends_with("_exps.weight"))
        .filter_map(|(layer, _)| layer)
        .sorted()
        .dedup()
        .collect();
    let band = |layer: usize| {
        let at = routed.partition_point(|routed| *routed < layer);
        at * EXPERT_BANDS.len() / routed.len().max(1)
    };
    let kind = |name: &str| {
        let (layer, tensor) = split(name);
        let tensor = tensor.strip_suffix(".weight")?;
        let Some(layer) = layer else {
            return Some(match tensor {
                "token_embd" => Kind::Embedding,
                "per_layer_token_embd" => Kind::PerLayerEmbedding,
                "output" => Kind::Output,
                _ => return None,
            });
        };
        let part = |part: &str| tensor.starts_with(part);
        Some(match tensor {
            _ if tensor.contains("gate_inp") => return None,
            _ if part("nextn.") => Kind::Mtp,
            _ if part("hc_") => Kind::HyperConnections,
            "ssm_out" => Kind::RecurrentOut,
            _ if part("ssm_") => Kind::Recurrent,
            _ if part("attn_") && recurrent.contains(&layer) => Kind::Recurrent,
            _ if part("attn_") || part("indexer.") => Kind::Attention,
            _ if part("ffn_") && tensor.ends_with("_exps") => Kind::Experts(band(layer)),
            _ if part("ffn_") && tensor.ends_with("_shexp") => Kind::SharedExperts,
            _ if part("ffn_") => Kind::FeedForward,
            _ => return None,
        })
    };
    // each group's tensors with their row lengths
    let mut members = BTreeMap::<Kind, Vec<(&str, usize)>>::new();
    let mut left = Vec::new();
    for name in names() {
        let dims = header.tensor_infos[name].shape.dims();
        if dims.len() < 2 || !name.ends_with(".weight") || name.contains("norm") {
            continue;
        }
        match kind(name) {
            Some(kind) => {
                let member = (name, dims[dims.len() - 1]);
                members.entry(kind).or_default().push(member);
            }
            None => left.push(name.to_string()),
        }
    }
    let mut groups = Vec::new();
    let mut rules = Vec::new();
    for (kind, members) in members {
        let ladder = kind.ladder();
        let fits = |ty: &str, cols: usize| {
            let ty = writable_type(ty).expect("the ladders hold types this build writes");
            ty.row_bytes(cols).is_some()
        };
        // a few odd rows (a convolution's) do not take types from the group; a small model's rows shorten its ladder
        let whole = |cols: usize| ladder.iter().all(|ty| fits(ty, cols));
        let any_whole = members.iter().any(|(_, cols)| whole(*cols));
        let (members, odd): (Vec<_>, Vec<_>) = members
            .into_iter()
            .partition(|(_, cols)| whole(*cols) || !any_whole && fits(LARGEST, *cols));
        left.extend(odd.iter().map(|(name, _)| name.to_string()));
        if members.is_empty() {
            continue;
        }
        let types: Vec<&str> = ladder
            .iter()
            .copied()
            .filter(|ty| members.iter().all(|(_, cols)| fits(ty, *cols)))
            .collect();
        let members: Vec<&str> = members.into_iter().map(|(name, _)| name).collect();
        let start = types.contains(&kind.start()).then(|| kind.start());
        let ty = start.unwrap_or(LARGEST);
        let pattern = pattern(&members, names());
        if kind == Kind::Mtp {
            rules.push(format!("{pattern}={ty}"));
            continue;
        }
        groups.push(Group {
            name: kind.name().to_string(),
            pattern,
            ladder: Ladder::new(types),
            ty: ty.to_string(),
        });
    }
    Discovered {
        recipe: Recipe { groups, rules },
        left,
    }
}

// a regex of exactly `members` among `all`: the tensors in the same layers together, any layer where they are all taken
fn pattern<'a>(members: &[&'a str], all: impl Iterator<Item = &'a str>) -> String {
    let layers_of = |names: &mut dyn Iterator<Item = &'a str>| {
        let mut layers = BTreeMap::<&str, BTreeSet<Option<usize>>>::new();
        for name in names {
            let (layer, tensor) = split(name);
            layers.entry(tensor).or_default().insert(layer);
        }
        layers
    };
    let everywhere = layers_of(&mut { all });
    let mut alike = BTreeMap::<String, Vec<String>>::new();
    for (tensor, layers) in layers_of(&mut members.iter().copied()) {
        let blocks = if layers.contains(&None) {
            String::new()
        } else if layers == everywhere[tensor] {
            format!(r"{BLOCK}\.\d+\.")
        } else {
            let layers = layers.iter().flatten().join("|");
            format!(r"{BLOCK}\.(?:{layers})\.")
        };
        alike.entry(blocks).or_default().push(regex::escape(tensor));
    }
    let either = |of: Vec<String>| match &of[..] {
        [one] => one.clone(),
        _ => format!("(?:{})", of.join("|")),
    };
    let parts = alike
        .into_iter()
        .map(|(blocks, tensors)| blocks + &either(tensors))
        .collect();
    format!("^{}$", either(parts))
}

#[cfg(test)]
mod tests {
    use inference_tensor::quantized::gguf_file::{RawTensorInfo, VersionedMagic};
    use regex::Regex;

    use super::*;

    const WIDE: usize = 512;

    fn header(tensors: &[(&str, &[usize])]) -> Header {
        let info = |dims: &[usize]| RawTensorInfo {
            ggml_dtype: 0,
            shape: dims.into(),
            offset: 0,
        };
        Header {
            magic: VersionedMagic::GgufV3,
            metadata: Default::default(),
            large_arrays: Default::default(),
            tensor_infos: tensors
                .iter()
                .map(|(name, dims)| (name.to_string(), info(dims)))
                .collect(),
            tensor_data_offset: 0,
            metadata_span: 0..0,
            tensor_order: tensors.iter().map(|(name, _)| name.to_string()).collect(),
        }
    }

    // a hybrid mixture of experts: a dense layer, then recurrent layers with an attention layer among them
    fn hybrid() -> Vec<(String, Vec<usize>)> {
        let mut tensors = vec![
            ("token_embd.weight".to_string(), vec![1000, WIDE]),
            ("output.weight".to_string(), vec![1000, WIDE]),
            ("output_norm.weight".to_string(), vec![WIDE]),
            ("blk.6.nextn.eh_proj.weight".to_string(), vec![WIDE, WIDE]),
        ];
        for layer in 0..7 {
            let mut add = |name: &str, dims: &[usize]| {
                tensors.push((format!("blk.{layer}.{name}"), dims.to_vec()));
            };
            add("attn_norm.weight", &[WIDE]);
            if layer % 3 == 2 {
                add("attn_q.weight", &[WIDE, WIDE]);
                add("attn_q.bias", &[WIDE]);
            } else {
                add("attn_qkv.weight", &[WIDE, WIDE]);
                add("ssm_out.weight", &[WIDE, WIDE]);
                add("ssm_conv1d.weight", &[WIDE, 4]);
            }
            add("attn_output.weight", &[WIDE, WIDE]);
            if layer == 0 {
                add("ffn_down.weight", &[WIDE, WIDE]);
            } else {
                add("ffn_gate_inp.weight", &[8, WIDE]);
                add("ffn_down_exps.weight", &[8, WIDE, WIDE]);
                add("ffn_down_shexp.weight", &[WIDE, WIDE]);
            }
        }
        tensors
    }

    #[test]
    fn a_models_tensors_fall_into_groups() -> anyhow::Result<()> {
        let tensors = hybrid();
        let named: Vec<(&str, &[usize])> = tensors
            .iter()
            .map(|(name, dims)| (name.as_str(), &dims[..]))
            .collect();
        let found = discover(&header(&named));
        found.recipe.check()?;
        let mut of = BTreeMap::<&str, Vec<&str>>::new();
        for (name, _) in &named {
            let matching = found.recipe.groups.iter().filter(|group| {
                Regex::new(&group.pattern).is_ok_and(|pattern| pattern.is_match(name))
            });
            let matching: Vec<_> = matching.map(|group| group.name.as_str()).collect();
            assert!(matching.len() <= 1, "{name}: {matching:?}");
            of.entry(matching.first().copied().unwrap_or_default())
                .or_default()
                .push(name);
        }
        assert_eq!(of["token_embd"], ["token_embd.weight"]);
        assert_eq!(of["output"], ["output.weight"]);
        assert_eq!(
            of["attention"],
            [
                "blk.2.attn_q.weight",
                "blk.2.attn_output.weight",
                "blk.5.attn_q.weight",
                "blk.5.attn_output.weight",
            ]
        );
        assert_eq!(of["recurrent_out"].len(), 5);
        assert_eq!(of["ffn"], ["blk.0.ffn_down.weight"]);
        assert_eq!(of["shared_experts"].len(), 6);
        assert_eq!(
            of["experts_middle"],
            ["blk.3.ffn_down_exps.weight", "blk.4.ffn_down_exps.weight"]
        );
        assert_eq!(of["recurrent"].len(), 10);
        assert!(of[""].contains(&"blk.1.ffn_gate_inp.weight"));
        assert_eq!(
            found.recipe.rules,
            [r"^blk\.\d+\.nextn\.eh_proj\.weight$=q6_k"]
        );
        assert!(found.left.contains(&"blk.1.ssm_conv1d.weight".to_string()));
        Ok(())
    }
}
