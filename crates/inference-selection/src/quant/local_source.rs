use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use inference_core::{GGUF_MULTI_FILE_DELIMITER, ensure_hub_request, local_model_paths};

use super::{QUANT_WITH_FILENAME, into_gguf, is_gguf};
use crate::{
    MmprojSelection, ModelSelected,
    inventory::{InventoryKind, inspect_model},
};

/// `model` as the GGUF spec of the local GGUF files its id names, when it names some and they load as one; any other
/// model as it is. An id or file written as a path that does not exist is an error.
pub fn settle_local_source(model: ModelSelected) -> Result<ModelSelected> {
    let Some(files) = local_model_paths(model.model_id())? else {
        for file in named_files(&model) {
            ensure_hub_request(Path::new(model.model_id()), Some(file))?;
        }
        return Ok(model);
    };
    let several = files.len() > 1;
    let gguf = files
        .iter()
        .all(|file| file.is_file() && is_gguf(&file.to_string_lossy()));
    let takes_gguf = match &model {
        ModelSelected::Run { exl3_out, .. } | ModelSelected::Plain { exl3_out, .. } => {
            if gguf && exl3_out.is_some() {
                bail!("EXL3 is written from a safetensors checkpoint, not from a GGUF");
            }
            true
        }
        ModelSelected::Lora { .. } | ModelSelected::MultimodalPlain { .. } => true,
        _ => false,
    };
    if !(gguf && takes_gguf && (several || loads_as_gguf(&files[0]))) {
        if several {
            bail!(
                "`{}` names several files, which only a GGUF language model loads from",
                model.model_id()
            );
        }
        return Ok(model);
    }
    if model.quant().is_some() {
        bail!(QUANT_WITH_FILENAME);
    }

    let root = directory(&files[0]);
    if files.iter().any(|file| directory(file) != root) {
        bail!("The GGUF files of one model must share a directory");
    }
    let names = files
        .iter()
        .map(|file| {
            let name = file.file_name().context("a GGUF path names a file")?;
            Ok(name.to_string_lossy().into_owned())
        })
        .collect::<Result<Vec<_>>>()?;
    let mut model = into_gguf(model, names.join(GGUF_MULTI_FILE_DELIMITER))?;
    if let ModelSelected::GGUF {
        quantized_model_id,
        mmproj_selection,
        ..
    } = &mut model
    {
        *quantized_model_id = root.to_string_lossy().into_owned();
        // the files were named one by one, so their directory is not a repository to judge
        if *mmproj_selection != MmprojSelection::Required {
            *mmproj_selection = MmprojSelection::Any;
        }
    }
    Ok(model)
}

// the weight and projector files a spec asks its repository for
fn named_files(model: &ModelSelected) -> impl Iterator<Item = &str> {
    let names = match model {
        ModelSelected::GGUF {
            quantized_filename,
            mmproj_filename,
            ..
        } => [Some(quantized_filename), mmproj_filename.as_ref()],
        ModelSelected::GGML {
            quantized_filename, ..
        } => [Some(quantized_filename), None],
        _ => [None, None],
    };
    names
        .into_iter()
        .flatten()
        .flat_map(|names| names.split(GGUF_MULTI_FILE_DELIMITER))
        .map(str::trim)
}

fn directory(file: &Path) -> PathBuf {
    file.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .to_path_buf()
}

// speech, transcription and image GGUFs load by their path, through the auto loader
fn loads_as_gguf(file: &Path) -> bool {
    !inspect_model(file).is_ok_and(|model| {
        model
            .kind
            .is_some_and(|kind| !matches!(kind, InventoryKind::Text | InventoryKind::Embedding))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(model_id: &str) -> ModelSelected {
        serde_json::from_value(serde_json::json!({ "Run": { "model_id": model_id } })).unwrap()
    }

    #[test]
    fn joined_local_files_become_a_gguf_spec() {
        let dir = tempfile::tempdir().unwrap();
        let [first, second] = ["m-00001.gguf", "m-00002.gguf"].map(|name| dir.path().join(name));
        std::fs::write(&first, []).unwrap();
        std::fs::write(&second, []).unwrap();
        for (id, names) in [
            (
                format!("{};{}", first.display(), second.display()),
                "m-00001.gguf;m-00002.gguf",
            ),
            (first.display().to_string(), "m-00001.gguf"),
        ] {
            let ModelSelected::GGUF {
                quantized_model_id,
                quantized_filename,
                mmproj_selection,
                ..
            } = settle_local_source(run(&id)).unwrap()
            else {
                panic!("`{id}` stayed a repository id");
            };
            assert_eq!(Path::new(&quantized_model_id), dir.path());
            assert_eq!(quantized_filename, names);
            assert_eq!(mmproj_selection, MmprojSelection::Any);
        }

        let missing = format!("{};{}/m-00003.gguf", first.display(), dir.path().display());
        let error = settle_local_source(run(&missing)).unwrap_err().to_string();
        assert!(error.contains("m-00003.gguf` does not exist"), "{error}");
        assert!(matches!(
            settle_local_source(run("org/model")).unwrap(),
            ModelSelected::Run { model_id, .. } if model_id == "org/model"
        ));
    }
}
