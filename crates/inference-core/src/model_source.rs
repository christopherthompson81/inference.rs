//! Whether a model string names files on this machine or a Hugging Face repository.

use std::path::{Component, Path, PathBuf};

use anyhow::{Result, bail};

use crate::{GGUF_MULTI_FILE_DELIMITER, pipeline::audiocpp::split_t3};

/// Whether `name` is written as a path (absolute, `./`, `../`, `~`, or several files), which no repository id is.
fn is_written_as_path(name: &str) -> bool {
    name.contains(GGUF_MULTI_FILE_DELIMITER)
        || name.starts_with('~')
        || Path::new(name).components().any(|part| {
            matches!(
                part,
                Component::Prefix(_)
                    | Component::RootDir
                    | Component::CurDir
                    | Component::ParentDir
            )
        })
}

/// The directory or files (`;`-separated) `model` names on this machine, or `None` for a Hugging Face repository id.
/// A path that does not exist is an error, so that it is never asked of the Hub.
pub fn local_model_paths(model: &str) -> Result<Option<Vec<PathBuf>>> {
    if Path::new(model).exists() {
        return Ok(Some(vec![PathBuf::from(model)]));
    }
    if !is_written_as_path(model) {
        return Ok(None);
    }
    // a T3 within a local package, which has no path of its own
    if let (package, Some(_)) = split_t3(model)
        && Path::new(package).exists()
    {
        return Ok(Some(vec![PathBuf::from(model)]));
    }
    let paths = model
        .split(GGUF_MULTI_FILE_DELIMITER)
        .map(|file| PathBuf::from(file.trim()))
        .collect::<Vec<_>>();
    if let Some(missing) = paths.iter().find(|path| !path.exists()) {
        bail!("Local model path `{}` does not exist", missing.display());
    }
    Ok(Some(paths))
}

/// Refuses to ask the Hub for a local path, whether as the repository or as the `file` in it.
pub fn ensure_hub_request(model_id: &Path, file: Option<&str>) -> Result<()> {
    if let Some(paths) = local_model_paths(&model_id.to_string_lossy())? {
        bail!(
            "`{}` names {} local path(s), not a Hugging Face repository; Hugging Face was not queried",
            model_id.display(),
            paths.len()
        );
    }
    if let Some(file) = file.filter(|file| is_written_as_path(file)) {
        bail!(
            "`{file}` is a local path, but the model it was given with, `{}`, is a Hugging Face repository; \
             Hugging Face was not queried. Leave the repository out to load a local file.",
            model_id.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_is_told_from_a_repository_id() {
        let dir = tempfile::tempdir().unwrap();
        let [first, second] = ["a.gguf", "b.gguf"].map(|name| dir.path().join(name));
        std::fs::write(&first, []).unwrap();
        std::fs::write(&second, []).unwrap();
        let joined = format!("{};{}", first.display(), second.display());

        assert_eq!(
            local_model_paths(&joined).unwrap(),
            Some(vec![first.clone(), second])
        );
        for hub in ["org/model", "gpt2", "org/repo/dir/model.gguf", "org/m-1.5"] {
            assert_eq!(local_model_paths(hub).unwrap(), None, "{hub}");
            ensure_hub_request(Path::new(hub), Some("BF16/model.gguf")).unwrap();
        }
        for package in [first.as_path(), dir.path()] {
            let t3 = package.join("t3_mtl23ls_v2.safetensors");
            let id = t3.to_string_lossy();
            assert_eq!(local_model_paths(&id).unwrap(), Some(vec![t3.clone()]));
            assert!(ensure_hub_request(&t3, None).is_err(), "{id}");
        }
        let missing = format!("{};{}/c.gguf", first.display(), dir.path().display());
        for path in [
            "/no/such/model",
            "./no-such-model",
            "../no-such-model",
            "~/no-such-model",
            "no-a.gguf;no-b.gguf",
            &missing,
        ] {
            let error = local_model_paths(path).unwrap_err().to_string();
            assert!(error.contains("does not exist"), "{path}: {error}");
            assert!(ensure_hub_request(Path::new(path), None).is_err(), "{path}");
        }
        assert!(ensure_hub_request(Path::new(&joined), None).is_err());
        assert!(ensure_hub_request(Path::new("org/model"), Some("/no/model.gguf")).is_err());
    }
}
