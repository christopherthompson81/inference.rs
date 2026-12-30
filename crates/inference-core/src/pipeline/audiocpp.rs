//! The speech models that load from audio.cpp's GGUFs: how a caller names one, and what is in Chatterbox's.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use hf_hub::{Repo, RepoType};
use inference_gguf::audiocpp::{self, ARCHITECTURE, AudioCppGguf, Package};
use inference_models_speech::chatterbox::audiocpp as layout;
use inference_models_speech::chatterbox::{
    CANGJIE_TABLE, EarWeights, Edition, Parts, TURBO_T3, Voice,
};
use inference_models_speech::kokoro::GGUF_EXTENSION;
use inference_models_speech::minimax_music3::{
    self, Configs, DEPTH_PARTS, FLOW_PARTS, MiniMaxMusic3, Weights,
};
use inference_tensor::quantized::gguf_file::peek_architecture;
use inference_tensor::{DType, Device};

use super::speech::{chatterbox_gguf_refusal, is_chatterbox_gguf};
use super::{SpeechLoader, SpeechLoaderType, TokenSource};

const KOKORO_FAMILY: &str = "kokoro_tts";
const QWEN3_TTS_FAMILY: &str = "qwen3_tts";
// enough of a GGUF for its first key, the architecture
const HEAD_BYTES: u64 = 96;

/// An audio.cpp GGUF as a model id names it.
pub(super) struct Named {
    pub package: Package,
    pub family: String,
    /// The T3 asked for, by the name of its published file.
    pub t3: Option<String>,
    /// Whether the id names a file on the Hub.
    pub on_hub: bool,
}

/// The speech model a family is.
pub(super) fn speech_family(family: &str) -> Option<SpeechLoaderType> {
    match family {
        KOKORO_FAMILY => Some(SpeechLoaderType::Kokoro),
        QWEN3_TTS_FAMILY => Some(SpeechLoaderType::Qwen3Tts),
        layout::FAMILY | layout::TURBO_FAMILY => Some(SpeechLoaderType::Chatterbox),
        _ => None,
    }
}

/// The loader of the speech model in `path`, a GGUF given as a repository or folder and a `file` in it.
pub(super) fn speech_loader(repo: &str, file: &str, path: &Path) -> Result<Option<SpeechLoader>> {
    if !audiocpp::is_audiocpp_gguf(path) {
        return Ok(None);
    }
    let model_id = if Path::new(repo).exists() {
        path.to_string_lossy().into_owned()
    } else {
        format!("{repo}/{file}")
    };
    let family = AudioCppGguf::open(path)?.family().to_string();
    Ok(speech_family(&family).map(|arch| SpeechLoader {
        model_id,
        dac_model_id: None,
        arch: Some(arch),
        cfg: None,
    }))
}

/// The package a model id names, and the Chatterbox T3 in it: named after the file that holds it, as in the published
/// repositories.
pub(crate) fn split_t3(model_id: &str) -> (&str, Option<&str>) {
    match model_id.rsplit_once('/') {
        Some((package, t3)) if Edition::of(t3).is_some() && !Path::new(model_id).exists() => {
            (package, Some(t3))
        }
        _ => (model_id, None),
    }
}

/// The repository and the GGUF in it that `<owner>/<repo>/<path>.gguf` names.
fn hub_file(id: &str) -> Option<(&str, &str)> {
    let (owner, rest) = id.split_once('/')?;
    let (repo, file) = rest.split_once('/')?;
    let gguf = Path::new(file)
        .extension()
        .is_some_and(|extension| extension == GGUF_EXTENSION);
    let local = ["", ".", "..", "~"].contains(&owner) || repo.is_empty() || Path::new(id).exists();
    (gguf && !local).then(|| (&id[..owner.len() + 1 + repo.len()], file))
}

fn is_audiocpp_on_hub(
    repo: &str,
    file: &str,
    revision: &str,
    token_source: &TokenSource,
) -> Result<bool> {
    let head = crate::verified_download::on_thread(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let range = 0..HEAD_BYTES;
        let head = super::hf::read_model_file_range(repo, revision, file, range, token_source);
        runtime.block_on(head)
    })?;
    Ok(peek_architecture(&mut std::io::Cursor::new(head))?.is_some_and(|a| a == ARCHITECTURE))
}

/// The audio.cpp GGUF that `model_id` names, a local file or folder or `<owner>/<repo>/<path>.gguf`, downloaded first.
pub(super) fn find(
    model_id: &str,
    revision: Option<&str>,
    token_source: &TokenSource,
    silent: bool,
) -> Result<Option<Named>> {
    let (id, t3) = split_t3(model_id);
    let on_hub = hub_file(id);
    let path = match on_hub {
        None => PathBuf::from(id),
        Some((repo, file)) => {
            let revision = revision.unwrap_or("main");
            if !is_audiocpp_on_hub(repo, file, revision, token_source)? {
                anyhow::ensure!(
                    !is_chatterbox_gguf(repo, &[file.to_string()]),
                    chatterbox_gguf_refusal(id)
                );
                return Ok(None);
            }
            let api = super::hf::build_api(token_source, !silent)?.repo(Repo::with_revision(
                repo.to_string(),
                RepoType::Model,
                revision.to_string(),
            ));
            super::hf::get_file(&api, Path::new(repo), file, revision)?
        }
    };
    let Some(package) = audiocpp::unpack(&path)? else {
        return Ok(None);
    };
    Ok(Some(Named {
        family: AudioCppGguf::open(&package.gguf)?.family().to_string(),
        package,
        t3: t3.map(str::to_string),
        on_hub: on_hub.is_some(),
    }))
}

/// `<gguf>/<the T3's published file>` for the T3 asked for, or the first the package has.
pub(super) fn chatterbox_t3(named: &Named) -> Result<PathBuf> {
    let path = &named.package.gguf;
    let gguf = AudioCppGguf::open(path)?;
    let has = if named.family == layout::TURBO_FAMILY {
        vec![TURBO_T3]
    } else {
        let sources = layout::T3S.iter();
        let held = sources.filter(|(source, _)| gguf.has_source(source));
        held.map(|(_, file)| *file).collect()
    };
    let t3 = match &named.t3 {
        Some(asked) => has.iter().find(|file| *file == asked),
        None => has.first(),
    };
    let t3 = t3.with_context(|| {
        let asked = named.t3.as_deref().unwrap_or("T3");
        format!("`{}` has no `{asked}`, only {has:?}", path.display())
    })?;
    Ok(path.join(t3))
}

/// The parts of the package that holds `t3` as [`chatterbox_t3`] names it, or none for a file of its own.
pub(super) fn chatterbox_parts(
    t3: &Path,
    dir: &Path,
    watermark: &Path,
    dtype: DType,
    device: &Device,
) -> Result<Option<Parts>> {
    let (Some(path), Some(file)) = (t3.parent(), t3.file_name().and_then(|name| name.to_str()))
    else {
        return Ok(None);
    };
    if !audiocpp::is_audiocpp_gguf(path) {
        return Ok(None);
    }
    let edition = Edition::of(file).with_context(|| format!("`{file}` is no Chatterbox T3"))?;
    let gguf = AudioCppGguf::open(path)?;
    let cangjie_table = dir.join(CANGJIE_TABLE);
    let watermark = watermark.to_path_buf();
    let dense =
        |source, device, rename| gguf.dense_var_builder(Some(source), DType::F32, device, rename);
    if gguf.family() == layout::TURBO_FAMILY {
        let tokens = |name| -> Result<Vec<u32>> {
            let ids = gguf.integers(name)?.into_iter();
            Ok(ids.map(u32::try_from).collect::<Result<_, _>>()?)
        };
        return Ok(Some(Parts {
            edition,
            t3: gguf.renamed_var_builder(
                Some(layout::TURBO_T3),
                dtype,
                device,
                Some(layout::turbo_t3_name),
            )?,
            s3gen: dense(layout::S3GEN, device, Some(layout::turbo_s3gen_name))?,
            ears: None,
            tokenizer: layout::turbo_tokenizer(dir)?,
            built_in: Some(layout::turbo_voice(
                &dense(layout::TURBO_VOICE, device, None)?,
                tokens(layout::TURBO_PROMPT)?,
                tokens(layout::TURBO_TOKENS)?,
            )?),
            cangjie_table,
            watermark,
        }));
    }
    let source = layout::T3S.iter().find(|(_, published)| *published == file);
    let (source, _) = source.with_context(|| format!("audio.cpp has no source of `{file}`"))?;
    let s3gen = dense(layout::S3GEN, device, None)?;
    Ok(Some(Parts {
        edition,
        t3: gguf.var_builder(Some(source), dtype, device)?,
        s3gen: s3gen.clone(),
        ears: Some(EarWeights {
            voice_encoder: dense(layout::VOICE_ENCODER, &Device::Cpu, None)?,
            s3gen,
            sharded_s3gen: gguf.var_builder(Some(layout::S3GEN), DType::F32, device)?,
        }),
        tokenizer: edition.read_tokenizer(dir)?,
        built_in: Voice::beside(dir, device)?,
        cangjie_table,
        watermark,
    }))
}

/// Where a package of a GGUF for each part keeps a part's config.
pub(super) fn part_config(part: &str) -> String {
    format!("config/{part}.json")
}

/// The GGUF of each of `parts` among the `files` of a package that has one for each (`<part>.gguf` or
/// `<part>_<quantization>.gguf`), or none when it has no part's.
pub(super) fn package_parts(
    package: &str,
    files: &[String],
    parts: &[&str],
) -> Result<Option<Vec<String>>> {
    let of = |part: &str| {
        let is = |file: &&String| {
            let rest = file
                .strip_suffix(".gguf")
                .and_then(|f| f.strip_prefix(part));
            rest.is_some_and(|rest| rest.is_empty() || rest.starts_with('_'))
        };
        files.iter().filter(is).cloned().collect::<Vec<_>>()
    };
    let found = parts.iter().map(|part| of(part)).collect::<Vec<_>>();
    if found.iter().all(Vec::is_empty) {
        return Ok(None);
    }
    let one = |(part, mut files): (&&str, Vec<String>)| {
        anyhow::ensure!(
            files.len() == 1,
            "`{package}` needs one GGUF of its `{part}` to load, and has {files:?}: put the one to use of each part in a \
             folder with its `config` and `tokenizer`"
        );
        Ok(files.swap_remove(0))
    };
    let parts = parts.iter().zip(found).map(one);
    Ok(Some(parts.collect::<Result<_>>()?))
}

/// The GGUFs of the model `dir` is when it is a package of one for each part (MiniMax-Music3's, by its config), in the order
/// of its parts. An error when a part has none, or several to choose from.
pub fn local_package_ggufs(dir: &Path) -> Result<Option<Vec<PathBuf>>> {
    let config = std::fs::read_to_string(dir.join(minimax_music3::CONFIG));
    if !config.is_ok_and(|config| minimax_music3::is_config(&config)) {
        return Ok(None);
    }
    let files = std::fs::read_dir(dir)?
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .collect::<Vec<_>>();
    let name = dir.to_string_lossy();
    let parts = package_parts(&name, &files, &minimax_music3::PARTS)?;
    Ok(parts.map(|parts| parts.iter().map(|part| dir.join(part)).collect()))
}

/// MiniMax-Music3 from a package's `ggufs`, in the order of its parts.
pub(super) fn minimax_music3(
    dir: &Path,
    ggufs: &[PathBuf],
    dtype: DType,
    device: &Device,
) -> Result<MiniMaxMusic3> {
    let ggufs = ggufs.iter().map(|gguf| AudioCppGguf::open(gguf));
    let [writer, depth, condition, flow, vocoder]: [AudioCppGguf; 5] = ggufs
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| anyhow::anyhow!("MiniMax-Music3 has a GGUF for each of its five parts"))?;
    let weights = Weights {
        writer: writer.var_builder(None, dtype, device)?,
        depth: depth.parts_var_builder(dtype, device, &DEPTH_PARTS)?,
        condition: condition.dense_var_builder(None, DType::F32, device, None)?,
        flow: flow.parts_var_builder(dtype, device, &FLOW_PARTS)?,
        vocoder: vocoder.dense_var_builder(None, DType::F32, device, None)?,
    };
    let configs = Configs::read(|part| dir.join(part_config(part)))?;
    MiniMaxMusic3::new(
        configs,
        weights,
        &dir.join(minimax_music3::TOKENIZER),
        device,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_package_has_one_gguf_of_each_part() -> Result<()> {
        let files = |names: &[&str]| {
            names
                .iter()
                .map(|name| name.to_string())
                .collect::<Vec<_>>()
        };
        let parts = ["flow", "head"];
        assert_eq!(package_parts("p", &files(&["config.json"]), &parts)?, None);
        let one = files(&["head_q8_0.gguf", "flow.gguf", "flower.gguf"]);
        assert_eq!(
            package_parts("p", &one, &parts)?,
            Some(files(&["flow.gguf", "head_q8_0.gguf"]))
        );
        for unclear in [
            files(&["flow.gguf"]),
            files(&["flow.gguf", "head_q8_0.gguf", "head_q4_k.gguf"]),
        ] {
            let refused = package_parts("p", &unclear, &parts).expect_err("a part without one");
            assert!(refused.to_string().contains("`head`"), "{refused}");
        }
        Ok(())
    }

    #[test]
    fn a_model_id_names_a_gguf_of_a_repository_and_a_t3_in_it() {
        let id = "owner/repo/Folder-GGUF/speech-q8_0.gguf";
        assert_eq!(
            hub_file(id),
            Some(("owner/repo", "Folder-GGUF/speech-q8_0.gguf"))
        );
        for id in [
            "owner/repo",
            "owner/repo/t3_cfg.safetensors",
            "owner/speech-q8_0.gguf",
            "/models/speech/speech-q8_0.gguf",
            "./models/speech/speech-q8_0.gguf",
        ] {
            assert_eq!(hub_file(id), None, "{id}");
        }
        let t3 = "t3_mtl23ls_v2.safetensors";
        assert_eq!(split_t3(&format!("{id}/{t3}")), (id, Some(t3)));
        assert_eq!(split_t3(id), (id, None));
    }
}
