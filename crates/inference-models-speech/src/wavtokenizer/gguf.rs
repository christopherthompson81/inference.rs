//! llama.cpp's WavTokenizer GGUFs (`wavtokenizer-dec`): the checkpoint's tensors under other names, vectors as columns, and
//! of each norm for several bandwidths the first row alone.

use std::collections::HashMap;
use std::path::Path;

use inference_tensor::quantized::gguf_file::{Content, peek_architecture};
use inference_tensor::{DType, Device, Result, Tensor, bail};

const ARCHITECTURE: &str = "wavtokenizer-dec";
const EXTENSION: &str = "gguf";

/// Whether the file at `path` is a WavTokenizer GGUF.
pub fn is_wavtokenizer_gguf(path: &Path) -> bool {
    let read = || -> Result<bool> {
        let mut file = std::io::BufReader::new(std::fs::File::open(path)?);
        Ok(peek_architecture(&mut file)?.is_some_and(|a| a == ARCHITECTURE))
    };
    path.extension().is_some_and(|e| e == EXTENSION) && path.is_file() && read().unwrap_or(false)
}

/// The checkpoint's name of the tensor a GGUF calls `name`, and whether it has a row for each bandwidth there.
fn named(name: &str) -> Option<(String, bool)> {
    let (module, kind) = name.rsplit_once('.')?;
    let row = |module: String| {
        let kind = if kind == "weight" { "scale" } else { "shift" };
        Some((format!("{module}.{kind}.weight"), true))
    };
    let plain = |module: String| Some((format!("{module}.{kind}"), false));
    match module.split('.').collect::<Vec<_>>().as_slice() {
        ["token_embd"] => Some(("codebook_weights".to_string(), false)),
        ["token_embd_norm"] => row("backbone.norm".to_string()),
        ["conv1d"] => plain("backbone.embed".to_string()),
        ["output_norm"] => plain("backbone.final_layer_norm".to_string()),
        ["output"] => plain("head.out".to_string()),
        ["posnet", "5", "attn_norm"] => plain("backbone.pos_net.5".to_string()),
        ["posnet", i, part] => {
            let part = match *part {
                "attn_norm" => "norm",
                "attn_q" => "q",
                "attn_k" => "k",
                "attn_v" => "v",
                "attn_output" => "proj_out",
                part => part,
            };
            plain(format!("backbone.pos_net.{i}.{part}"))
        }
        ["convnext", i, "norm"] => row(format!("backbone.convnext.{i}.norm")),
        ["convnext", i, "gamma"] => Some((format!("backbone.convnext.{i}.gamma"), false)),
        ["convnext", i, "dw"] => plain(format!("backbone.convnext.{i}.dwconv")),
        ["convnext", i, "pw1"] => plain(format!("backbone.convnext.{i}.pwconv1")),
        ["convnext", i, "pw2"] => plain(format!("backbone.convnext.{i}.pwconv2")),
        _ => None,
    }
}

/// Every tensor in F32, named and shaped as in the checkpoint.
pub fn tensors(path: &Path, device: &Device) -> Result<HashMap<String, Tensor>> {
    let mut file = std::io::BufReader::new(std::fs::File::open(path)?);
    let content = Content::read(&mut file)?;
    let mut tensors = HashMap::new();
    for stored in content.tensor_infos.keys() {
        let Some((name, rows)) = named(stored) else {
            bail!("a WavTokenizer has no `{stored}`")
        };
        let tensor = content
            .tensor(&mut file, stored, &Device::Cpu)?
            .dequantize(device)?
            .to_dtype(DType::F32)?;
        let tensor = match tensor.dims() {
            [width, 1] => tensor.reshape(*width)?,
            [_] if rows => tensor.unsqueeze(0)?,
            _ => tensor,
        };
        tensors.insert(name, tensor);
    }
    Ok(tensors)
}
