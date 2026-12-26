use std::{
    env, fs,
    ops::Range,
    path::{Path, PathBuf},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::{Result, anyhow};
use futures::future::BoxFuture;
use hf_hub::{
    Cache, Repo, RepoType,
    api::{
        sync::{Api, ApiBuilder, ApiError, ApiRepo},
        tokio::{
            Api as AsyncApi, ApiBuilder as AsyncApiBuilder, ApiError as AsyncApiError,
            ApiRepo as AsyncApiRepo,
        },
    },
};
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tracing::{trace, warn};

use crate::{model_source::ensure_hub_request, pipeline::tokens::get_token};

/// Env variable that, when set to a truthy value, disables all network calls
/// to the Hugging Face Hub. Only cached files are used.
pub const HF_HUB_OFFLINE_ENV: &str = "HF_HUB_OFFLINE";

/// Returns true when the user has requested fully-offline operation via
/// `HF_HUB_OFFLINE`. Accepted truthy values: `1`, `true`, `yes`, `on`
/// (case-insensitive). Anything else, or unset, is treated as online.
pub fn is_hf_hub_offline() -> bool {
    matches!(
        env::var(HF_HUB_OFFLINE_ENV)
            .ok()
            .map(|v| v.trim().to_ascii_lowercase()),
        Some(ref v) if matches!(v.as_str(), "1" | "true" | "yes" | "on")
    )
}

fn offline_repo(model_id: &Path, revision: &str) -> Repo {
    Repo::with_revision(
        model_id.display().to_string(),
        RepoType::Model,
        revision.to_string(),
    )
}

fn resolve_hf_cache(cache: Option<Cache>) -> Cache {
    cache
        .or_else(|| crate::GLOBAL_HF_CACHE.get().cloned())
        .or_else(|| hf_hub_cache_dir().map(Cache::new))
        .unwrap_or_else(Cache::from_env)
}

// a download's bytes as a progress stage, for the sinks listening to loads
#[derive(Default)]
struct DownloadProgress(Option<inference_nn::utils::progress::StageReporter>);

impl hf_hub::api::Progress for DownloadProgress {
    // hf-hub calls this again before each attempt, then reports the byte offset the attempt resumes from
    fn init(&mut self, size: usize, filename: &str) {
        match &self.0 {
            Some(reporter) => reporter.restart(),
            None => {
                self.0 = inference_nn::utils::progress::StageReporter::new(
                    format!("Downloading {filename}"),
                    size as u64,
                    inference_nn::utils::progress::ProgressUnit::Bytes,
                )
            }
        }
    }

    fn update(&mut self, size: usize) {
        if let Some(reporter) = &self.0 {
            reporter.inc(size as u64);
        }
    }

    fn finish(&mut self) {}
}

/// `done` of `total` bytes of one file of a download.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct FileDownloadProgress {
    pub file: String,
    pub done: u64,
    pub total: u64,
}

// one file's bytes, reported about once per percent; hf-hub clones it for each parallel chunk
#[derive(Clone)]
struct ReportedDownload<F> {
    file: Arc<str>,
    total: Arc<AtomicU64>,
    done: Arc<AtomicU64>,
    reported_percent: Arc<AtomicU64>,
    report: F,
}

impl<F: Fn(FileDownloadProgress) + Clone + Send + Sync + 'static> ReportedDownload<F> {
    fn send(&self, done: u64) {
        (self.report)(FileDownloadProgress {
            file: self.file.to_string(),
            done,
            total: self.total.load(Ordering::Relaxed),
        });
    }
}

impl<F: Fn(FileDownloadProgress) + Clone + Send + Sync + 'static> hf_hub::api::tokio::Progress
    for ReportedDownload<F>
{
    // called again before each retry, which restarts the count
    async fn init(&mut self, size: usize, _filename: &str) {
        self.total.store(size as u64, Ordering::Relaxed);
        self.done.store(0, Ordering::Relaxed);
        self.reported_percent.store(0, Ordering::Relaxed);
        self.send(0);
    }

    async fn update(&mut self, size: usize) {
        let done = self.done.fetch_add(size as u64, Ordering::Relaxed) + size as u64;
        let percent = done * 100 / self.total.load(Ordering::Relaxed).max(1);
        if percent > self.reported_percent.fetch_max(percent, Ordering::Relaxed) {
            self.send(done);
        }
    }

    async fn finish(&mut self) {}
}

/// Downloads `files` of Hub repository `repo_id` into the Hugging Face cache (`cache`, or the one loads use) and
/// returns their local paths. A file
/// already cached reports once, complete; one being fetched reports about every percent.
pub async fn download_repo_files<F>(
    repo_id: &str,
    revision: &str,
    files: &[String],
    token_source: &crate::pipeline::TokenSource,
    cache: Option<PathBuf>,
    report: F,
) -> Result<Vec<PathBuf>>
where
    F: Fn(FileDownloadProgress) + Clone + Send + Sync + 'static,
{
    ensure_hub_request(Path::new(repo_id), None)?;
    let repo = Repo::with_revision(repo_id.to_string(), RepoType::Model, revision.to_string());
    let cache = resolve_hf_cache(cache.map(Cache::new));
    let cached = cache.repo(repo.clone());
    let api = build_async_api_with_cache(token_source, false, Some(cache))?.repo(repo);
    let mut paths = Vec::with_capacity(files.len());
    for file in files {
        if let Some(path) = cached.get(file) {
            let size = fs::metadata(&path).map_or(0, |metadata| metadata.len());
            report(FileDownloadProgress {
                file: file.clone(),
                done: size,
                total: size,
            });
            paths.push(path);
            continue;
        }
        let progress = ReportedDownload {
            file: Arc::from(file.as_str()),
            total: Arc::default(),
            done: Arc::default(),
            reported_percent: Arc::default(),
            report: report.clone(),
        };
        let path = api
            .download_with_progress(file, progress.clone())
            .await
            .map_err(|err| hf_async_api_error(Path::new(repo_id), Some(file), revision, &err))?;
        // an empty file sends no byte updates to report it complete
        if progress.reported_percent.load(Ordering::Relaxed) < 100 {
            progress.send(progress.total.load(Ordering::Relaxed));
        }
        paths.push(path);
    }
    Ok(paths)
}

// `api.get(file)`, downloading through the progress sinks when one listens and the file is not cached yet
fn fetch(
    api: &ApiRepo,
    model_id: &Path,
    file: &str,
    revision: &str,
) -> std::result::Result<PathBuf, ApiError> {
    if inference_nn::utils::progress::progress_reported()
        && offline_cache_repo(model_id, revision).get(file).is_none()
    {
        return api.download_with_progress(file, DownloadProgress::default());
    }
    api.get(file)
}

pub(crate) fn offline_cache_repo(model_id: &Path, revision: &str) -> hf_hub::CacheRepo {
    resolve_hf_cache(None).repo(offline_repo(model_id, revision))
}

fn offline_cached_file_in_cache(
    cache: &Cache,
    model_id: &Path,
    revision: &str,
    file: &str,
) -> Option<PathBuf> {
    let repo = offline_repo(model_id, revision);
    if let Some(path) = cache.repo(repo.clone()).get(file) {
        return Some(path);
    }
    // Literal commit snapshots downloaded by Python huggingface_hub have no refs/<commit> file.
    let path = cache
        .path()
        .join(repo.folder_name())
        .join("snapshots")
        .join(revision)
        .join(file);
    path.is_file().then_some(path)
}

fn offline_cached_file(model_id: &Path, revision: &str, file: &str) -> Option<PathBuf> {
    offline_cached_file_in_cache(&resolve_hf_cache(None), model_id, revision, file)
}

pub(crate) fn offline_missing_file_error(
    model_id: &Path,
    file: &str,
    revision: &str,
) -> anyhow::Error {
    anyhow!(
        "`{HF_HUB_OFFLINE_ENV}` is set, so Hugging Face was not queried. `{file}` for `{}` (revision `{revision}`) was not found in the local Hugging Face cache. \
         Unset `{HF_HUB_OFFLINE_ENV}` to fetch it online, or pre-download it with `huggingface-cli download {} {file} --revision {revision}`.",
        model_id.display(),
        model_id.display()
    )
}

fn offline_missing_snapshot_error(model_id: &Path, revision: &str) -> anyhow::Error {
    anyhow!(
        "`{HF_HUB_OFFLINE_ENV}` is set, so Hugging Face was not queried. No local Hugging Face snapshot was found for `{}` (revision `{revision}`). \
         Unset `{HF_HUB_OFFLINE_ENV}` to fetch it online, or pre-download it with `huggingface-cli download {} --revision {revision}`.",
        model_id.display(),
        model_id.display()
    )
}

fn offline_snapshot_files_in_cache(cache: &Cache, model_id: &Path, revision: &str) -> Vec<String> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) -> std::io::Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                walk(root, &path, out)?;
            } else if path.exists()
                && let Ok(rel) = path.strip_prefix(root)
            {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
        Ok(())
    }

    let cache_dir = cache.path();
    let repo = offline_repo(model_id, revision);
    let folder = repo.folder_name();
    let ref_path = cache_dir.join(&folder).join("refs").join(revision);
    // Refs file is typically a branch/tag name; fall back to treating revision as a literal commit.
    let commit = fs::read_to_string(&ref_path)
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| revision.to_string());
    let snapshot_dir = cache_dir.join(&folder).join("snapshots").join(&commit);
    if !snapshot_dir.is_dir() {
        return Vec::new();
    }
    let mut files = Vec::new();
    let _ = walk(&snapshot_dir, &snapshot_dir, &mut files);
    files.sort();
    files
}

fn offline_snapshot_files(model_id: &Path, revision: &str) -> Vec<String> {
    offline_snapshot_files_in_cache(&resolve_hf_cache(None), model_id, revision)
}

fn local_resolution_hint(model_id: &Path) -> String {
    format!(
        "No local directory exists at `{}`, so inference.rs treated it as a Hugging Face model ID.",
        model_id.display()
    )
}

fn offline_cache_hint(model_id: &Path, revision: &str, file: Option<&str>) -> Option<String> {
    if is_hf_hub_offline() {
        return None;
    }

    if let Some(file) = file {
        if offline_cached_file(model_id, revision, file).is_some() {
            return Some(format!(
                "`{file}` is present in the local Hugging Face cache. If you are offline, set `{HF_HUB_OFFLINE_ENV}=1` to use cached files only."
            ));
        }
        return None;
    }

    if !offline_snapshot_files(model_id, revision).is_empty() {
        return Some(format!(
            "A local Hugging Face snapshot exists for revision `{revision}`. If you are offline, set `{HF_HUB_OFFLINE_ENV}=1` to use cached files only."
        ));
    }

    None
}

#[derive(Clone, Debug)]
pub(crate) struct RemoteAccessIssue {
    pub status_code: Option<u16>,
    pub message: String,
    pub file: Option<String>,
    pub revision: String,
}

/// Resolve the Hugging Face home directory.
///
/// Precedence:
/// 1. HF_HOME
/// 2. ~/.cache/huggingface
pub fn hf_home_dir() -> Option<PathBuf> {
    let dir = env::var("HF_HOME")
        .ok()
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|home| home.join(".cache").join("huggingface")));

    if let Some(ref dir) = dir
        && let Err(err) = fs::create_dir_all(dir)
    {
        warn!(
            "Could not create Hugging Face home directory `{}`: {err}",
            dir.display()
        );
    }

    dir
}

/// Resolve the Hugging Face Hub cache directory.
///
/// Precedence:
/// 1. HF_HUB_CACHE
/// 2. HF_HOME/hub
/// 3. ~/.cache/huggingface/hub
pub fn hf_hub_cache_dir() -> Option<PathBuf> {
    let dir = env::var("HF_HUB_CACHE")
        .ok()
        .map(PathBuf::from)
        .or_else(|| hf_home_dir().map(|home| home.join("hub")));

    if let Some(ref dir) = dir
        && let Err(err) = fs::create_dir_all(dir)
    {
        warn!(
            "Could not create Hugging Face hub cache directory `{}`: {err}",
            dir.display()
        );
    }

    dir
}

/// The cache loads and downloads use by default: the process-wide one a load set, else the environment's.
pub fn default_hf_cache_dir() -> Option<PathBuf> {
    crate::GLOBAL_HF_CACHE
        .get()
        .map(|cache| cache.path().clone())
        .or_else(hf_hub_cache_dir)
}

/// Resolve the Hugging Face token file path.
pub fn hf_token_path() -> Option<PathBuf> {
    hf_home_dir().map(|home| home.join("token"))
}

/// True when every listed file is already present in the local HF cache (or a local dir).
pub(crate) fn files_cached_locally(model_id: &str, revision: &str, files: &[&str]) -> bool {
    let model_path = Path::new(model_id);
    if model_path.exists() {
        return files.iter().all(|file| model_path.join(file).exists());
    }
    let cache = resolve_hf_cache(None);
    files
        .iter()
        .all(|file| offline_cached_file_in_cache(&cache, model_path, revision, file).is_some())
}

fn hub_endpoint() -> String {
    env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".to_string())
}

pub(crate) fn build_api(
    token_source: &crate::pipeline::TokenSource,
    progress: bool,
) -> Result<Api> {
    build_api_with_cache(token_source, progress, None)
}

pub fn build_api_with_cache(
    token_source: &crate::pipeline::TokenSource,
    progress: bool,
    cache: Option<Cache>,
) -> Result<Api> {
    let token = get_token(token_source)?;
    ApiBuilder::from_cache(resolve_hf_cache(cache))
        .with_endpoint(hub_endpoint())
        .with_progress(progress)
        .with_token(token)
        .build()
        .map_err(Into::into)
}

pub(crate) fn build_async_api(
    token_source: &crate::pipeline::TokenSource,
    progress: bool,
) -> Result<AsyncApi> {
    build_async_api_with_cache(token_source, progress, None)
}

pub(crate) fn build_async_api_with_cache(
    token_source: &crate::pipeline::TokenSource,
    progress: bool,
    cache: Option<Cache>,
) -> Result<AsyncApi> {
    let token = get_token(token_source)?;
    AsyncApiBuilder::from_cache(resolve_hf_cache(cache))
        .with_endpoint(hub_endpoint())
        .with_progress(progress)
        .with_token(token)
        .build()
        .map_err(Into::into)
}

pub fn list_model_files<'a>(
    model_id: &'a str,
    revision: &'a str,
    token_source: &'a crate::pipeline::TokenSource,
    should_error: bool,
) -> BoxFuture<'a, Result<Vec<String>>> {
    Box::pin(list_model_files_inner(
        model_id,
        revision,
        token_source,
        should_error,
    ))
}

async fn list_model_files_inner(
    model_id: &str,
    revision: &str,
    token_source: &crate::pipeline::TokenSource,
    should_error: bool,
) -> Result<Vec<String>> {
    let api = build_async_api(token_source, false)?;
    let repo = api.repo(Repo::with_revision(
        model_id.to_string(),
        RepoType::Model,
        revision.to_string(),
    ));
    list_repo_files_async(&repo, Path::new(model_id), should_error, revision).await
}

pub async fn try_get_model_file(
    model_id: &str,
    revision: &str,
    file: &str,
    token_source: &crate::pipeline::TokenSource,
) -> Result<Option<PathBuf>> {
    let api = build_async_api(token_source, false)?;
    let repo = api.repo(Repo::with_revision(
        model_id.to_string(),
        RepoType::Model,
        revision.to_string(),
    ));
    try_get_file_async(&repo, Path::new(model_id), file, revision)
        .await
        .map_err(|err| hf_async_api_error(Path::new(model_id), Some(file), revision, &err))
}

pub fn read_model_file_range<'a>(
    model_id: &'a str,
    revision: &'a str,
    file: &'a str,
    range: Range<u64>,
    token_source: &'a crate::pipeline::TokenSource,
) -> BoxFuture<'a, Result<Vec<u8>>> {
    Box::pin(read_model_file_range_inner(
        model_id,
        revision,
        file,
        range,
        token_source,
    ))
}

async fn read_model_file_range_inner(
    model_id: &str,
    revision: &str,
    file: &str,
    range: Range<u64>,
    token_source: &crate::pipeline::TokenSource,
) -> Result<Vec<u8>> {
    let model_path = Path::new(model_id);
    if model_path.exists() {
        return read_local_file_range(&model_path.join(file), range).await;
    }
    ensure_hub_request(model_path, Some(file))?;

    if let Some(path) = offline_cached_file(model_path, revision, file) {
        return read_local_file_range(&path, range).await;
    }

    if is_hf_hub_offline() {
        return Err(offline_missing_file_error(model_path, file, revision));
    }

    let url = model_file_url(model_id, revision, file);
    read_remote_file_range(&url, model_path, file, range, token_source).await
}

async fn read_local_file_range(path: &Path, range: Range<u64>) -> Result<Vec<u8>> {
    if range.start > range.end {
        return Err(anyhow!(
            "Invalid byte range {}..{} for `{}`.",
            range.start,
            range.end,
            path.display()
        ));
    }
    let len = usize::try_from(range.end - range.start)
        .map_err(|_| anyhow!("Byte range is too large for `{}`.", path.display()))?;
    let mut file = tokio::fs::File::open(path).await.map_err(|err| {
        anyhow!(
            "Could not open `{}` while reading byte range: {err}",
            path.display()
        )
    })?;
    file.seek(std::io::SeekFrom::Start(range.start)).await?;
    let mut data = vec![0u8; len];
    file.read_exact(&mut data).await?;
    Ok(data)
}

async fn read_remote_file_range(
    url: &str,
    model_id: &Path,
    file: &str,
    range: Range<u64>,
    token_source: &crate::pipeline::TokenSource,
) -> Result<Vec<u8>> {
    if range.start > range.end {
        return Err(anyhow!(
            "Invalid byte range {}..{} for `{file}`.",
            range.start,
            range.end
        ));
    }
    let len = usize::try_from(range.end - range.start)
        .map_err(|_| anyhow!("Byte range is too large for `{file}`."))?;
    if len == 0 {
        return Ok(Vec::new());
    }
    let http_range = format!("bytes={}-{}", range.start, range.end - 1);
    let mut request = range_http_client()
        .get(url)
        .header(reqwest::header::RANGE, http_range.clone());
    if let Some(token) = get_token(token_source)? {
        request = request.bearer_auth(token);
    }
    let response = request.send().await.map_err(|err| {
        anyhow!(
            "Failed to read byte range {http_range} from `{file}` for `{}`: {err}",
            model_id.display()
        )
    })?;

    if let Err(err) = response.error_for_status_ref() {
        return Err(anyhow!(
            "Failed to read byte range {http_range} from `{file}` for `{}`: {err}",
            model_id.display()
        ));
    }
    if response.status() != reqwest::StatusCode::PARTIAL_CONTENT
        && !response
            .headers()
            .contains_key(reqwest::header::CONTENT_RANGE)
    {
        return Err(anyhow!(
            "Server did not return a byte-range response for `{file}` in `{}`.",
            model_id.display()
        ));
    }

    let data = response.bytes().await?.to_vec();
    if data.len() != len {
        return Err(anyhow!(
            "Expected {len} bytes for range {http_range} from `{file}`, got {}.",
            data.len()
        ));
    }
    Ok(data)
}

fn range_http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        crate::remote_fetch::http_client_builder()
            .build()
            .expect("the TLS provider is installed, so the default client builds")
    })
}

fn model_file_url(model_id: &str, revision: &str, file: &str) -> String {
    let endpoint = hub_endpoint();
    let repo = Repo::with_revision(model_id.to_string(), RepoType::Model, revision.to_string());
    format!(
        "{}/{}/resolve/{}/{}",
        endpoint.trim_end_matches('/'),
        repo.url(),
        repo.url_revision(),
        file
    )
}

pub(crate) fn parse_status_code(message: &str) -> Option<u16> {
    let marker = "status code ";
    let (_, tail) = message.split_once(marker)?;
    let digits = tail
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>();
    digits.parse().ok()
}

pub(crate) fn api_error_status_code(err: &ApiError) -> Option<u16> {
    match err {
        ApiError::TooManyRetries(inner) => api_error_status_code(inner),
        _ => parse_status_code(&err.to_string()),
    }
}

pub(crate) fn async_api_error_status_code(err: &AsyncApiError) -> Option<u16> {
    match err {
        AsyncApiError::TooManyRetries(inner) => async_api_error_status_code(inner),
        _ => parse_status_code(&err.to_string()),
    }
}

pub(crate) fn should_propagate_api_error(err: &ApiError) -> bool {
    matches!(api_error_status_code(err), Some(401 | 403 | 404))
}

pub(crate) fn should_propagate_async_api_error(err: &AsyncApiError) -> bool {
    matches!(async_api_error_status_code(err), Some(401 | 403 | 404))
}

pub(crate) fn remote_issue_from_api_error(
    model_id: &Path,
    file: Option<&str>,
    revision: &str,
    err: &ApiError,
) -> RemoteAccessIssue {
    let target = match file {
        Some(file) => format!("`{file}` for `{}`", model_id.display()),
        None => format!("`{}`", model_id.display()),
    };
    RemoteAccessIssue {
        status_code: api_error_status_code(err),
        message: format!("Failed to access {target} (revision `{revision}`): {err}"),
        file: file.map(ToString::to_string),
        revision: revision.to_string(),
    }
}

pub(crate) fn hf_access_error(model_id: &Path, issue: &RemoteAccessIssue) -> anyhow::Error {
    hf_error(
        model_id,
        issue.file.as_deref(),
        &issue.revision,
        issue.status_code,
        Some(&issue.message),
    )
}

fn hf_error(
    model_id: &Path,
    file: Option<&str>,
    revision: &str,
    status_code: Option<u16>,
    detail: Option<&str>,
) -> anyhow::Error {
    let target = match file {
        Some(file) => format!(
            "`{file}` for `{}` (revision `{revision}`)",
            model_id.display()
        ),
        None => format!("`{}` (revision `{revision}`)", model_id.display()),
    };
    let check_hint = if file.is_some() {
        "Check the model ID, revision, access token, and requested filename."
    } else {
        "Check the model ID, revision, and access token."
    };
    let mut message = match status_code {
        Some(code @ (401 | 403)) => format!(
            "Could not access {target} on Hugging Face (HTTP {code}). Run `inference login` or set `HF_TOKEN` if this is a private or gated repo."
        ),
        Some(404) => format!("Could not find {target} on Hugging Face (HTTP 404). {check_hint}"),
        Some(code) => format!("Failed to access {target} on Hugging Face (HTTP {code})."),
        None => format!("Failed to access {target} on Hugging Face."),
    };

    message.push(' ');
    message.push_str(&local_resolution_hint(model_id));

    if let Some(hint) = offline_cache_hint(model_id, revision, file) {
        message.push(' ');
        message.push_str(&hint);
    } else if status_code.is_none() {
        message.push_str(&format!(
            " If you are offline and have this repo cached, set `{HF_HUB_OFFLINE_ENV}=1`."
        ));
    }

    if let Some(detail) = detail {
        message.push_str(" Details: ");
        message.push_str(detail);
    }

    anyhow!(message)
}

pub(crate) fn hf_api_error(
    model_id: &Path,
    file: Option<&str>,
    revision: &str,
    err: &ApiError,
) -> anyhow::Error {
    let status_code = api_error_status_code(err);
    let detail = err.to_string();
    hf_error(model_id, file, revision, status_code, Some(&detail))
}

pub(crate) fn hf_async_api_error(
    model_id: &Path,
    file: Option<&str>,
    revision: &str,
    err: &AsyncApiError,
) -> anyhow::Error {
    let status_code = async_api_error_status_code(err);
    let detail = err.to_string();
    hf_error(model_id, file, revision, status_code, Some(&detail))
}

pub(crate) fn local_file_missing_error(model_id: &Path, file: &str) -> anyhow::Error {
    anyhow!(
        "File `{file}` was not found in local model directory `{}`. This model ID was treated as local because that directory exists, so Hugging Face was not queried for this file.",
        model_id.display()
    )
}

// an audio.cpp GGUF reads as the checkpoint directory its embedded files unpack to
fn local_root(model_id: &Path) -> Result<std::borrow::Cow<'_, Path>> {
    if !model_id.exists() {
        return Ok(model_id.into());
    }
    Ok(match inference_gguf::audiocpp::unpack(model_id)? {
        Some(package) => package.dir.into(),
        None => model_id.into(),
    })
}

/// The audio.cpp GGUF `model_id` names, as a checkpoint's one weight file, when it names one.
pub(crate) fn audiocpp_weights(model_id: &Path) -> Option<PathBuf> {
    model_id
        .exists()
        .then(|| inference_gguf::audiocpp::find(model_id))
        .flatten()
        .filter(|_| !(model_id.is_dir() && model_id.join("config.json").exists()))
}

pub(crate) fn list_repo_files(
    api: &ApiRepo,
    model_id: &Path,
    should_error: bool,
    revision: &str,
) -> Result<Vec<String>> {
    list_repo_files_with_cache(
        api,
        model_id,
        should_error,
        revision,
        &resolve_hf_cache(None),
    )
}

fn list_repo_files_with_cache(
    api: &ApiRepo,
    model_id: &Path,
    should_error: bool,
    revision: &str,
    cache: &Cache,
) -> Result<Vec<String>> {
    let model_id = &*local_root(model_id)?;
    if model_id.exists() {
        let listing = fs::read_dir(model_id).map_err(|err| {
            anyhow!(
                "Cannot list local model directory `{}`: {err}",
                model_id.display()
            )
        })?;
        let files = listing
            .filter_map(|entry| entry.ok())
            .filter_map(|entry| {
                entry
                    .path()
                    .file_name()
                    .and_then(|name| name.to_str())
                    .map(std::string::ToString::to_string)
            })
            .collect::<Vec<_>>();
        return Ok(files);
    }
    ensure_hub_request(model_id, None)?;

    if is_hf_hub_offline() {
        let files = offline_snapshot_files_in_cache(cache, model_id, revision);
        if !files.is_empty() {
            return Ok(files);
        }
        if should_error {
            return Err(offline_missing_snapshot_error(model_id, revision));
        }
        warn!(
            "`{HF_HUB_OFFLINE_ENV}` is set and no local Hugging Face cache was found for `{}` (revision `{revision}`)",
            model_id.display()
        );
        return Ok(Vec::new());
    }

    match api.info() {
        Ok(repo) => {
            let files = repo
                .siblings
                .iter()
                .map(|x| x.rfilename.clone())
                .collect::<Vec<_>>();
            Ok(files)
        }
        Err(err) => {
            if !should_propagate_api_error(&err) {
                let cached = offline_snapshot_files_in_cache(cache, model_id, revision);
                if !cached.is_empty() {
                    warn!(
                        "Could not get directory listing from Hugging Face for `{}`: {err}; \
                         using {} cached file(s) from local snapshot",
                        model_id.display(),
                        cached.len()
                    );
                    return Ok(cached);
                }
            }
            if should_error || should_propagate_api_error(&err) {
                Err(hf_api_error(model_id, None, revision, &err))
            } else {
                warn!(
                    "Could not get directory listing from Hugging Face for `{}`: {err}",
                    model_id.display()
                );
                Ok(Vec::new())
            }
        }
    }
}

pub(crate) async fn list_repo_files_async(
    api: &AsyncApiRepo,
    model_id: &Path,
    should_error: bool,
    revision: &str,
) -> Result<Vec<String>> {
    list_repo_files_async_with_cache(
        api,
        model_id,
        should_error,
        revision,
        &resolve_hf_cache(None),
    )
    .await
}

async fn list_repo_files_async_with_cache(
    api: &AsyncApiRepo,
    model_id: &Path,
    should_error: bool,
    revision: &str,
    cache: &Cache,
) -> Result<Vec<String>> {
    if model_id.exists() {
        let listing = fs::read_dir(model_id).map_err(|err| {
            anyhow!(
                "Cannot list local model directory `{}`: {err}",
                model_id.display()
            )
        })?;
        let files = listing
            .filter_map(|entry| entry.ok())
            .filter_map(|entry| {
                entry
                    .path()
                    .file_name()
                    .and_then(|name| name.to_str())
                    .map(std::string::ToString::to_string)
            })
            .collect::<Vec<_>>();
        return Ok(files);
    }
    ensure_hub_request(model_id, None)?;

    if is_hf_hub_offline() {
        let files = offline_snapshot_files_in_cache(cache, model_id, revision);
        if !files.is_empty() {
            return Ok(files);
        }
        if should_error {
            return Err(offline_missing_snapshot_error(model_id, revision));
        }
        warn!(
            "`{HF_HUB_OFFLINE_ENV}` is set and no local Hugging Face cache was found for `{}` (revision `{revision}`)",
            model_id.display()
        );
        return Ok(Vec::new());
    }

    match api.info().await {
        Ok(repo) => {
            let files = repo
                .siblings
                .iter()
                .map(|x| x.rfilename.clone())
                .collect::<Vec<_>>();
            Ok(files)
        }
        Err(err) => {
            if !should_propagate_async_api_error(&err) {
                let cached = offline_snapshot_files_in_cache(cache, model_id, revision);
                if !cached.is_empty() {
                    warn!(
                        "Could not get directory listing from Hugging Face for `{}`: {err}; \
                         using {} cached file(s) from local snapshot",
                        model_id.display(),
                        cached.len()
                    );
                    return Ok(cached);
                }
            }
            if should_error || should_propagate_async_api_error(&err) {
                Err(hf_async_api_error(model_id, None, revision, &err))
            } else {
                warn!(
                    "Could not get directory listing from Hugging Face for `{}`: {err}",
                    model_id.display()
                );
                Ok(Vec::new())
            }
        }
    }
}

pub(crate) fn get_file(
    api: &ApiRepo,
    model_id: &Path,
    file: &str,
    revision: &str,
) -> Result<PathBuf> {
    // the GGUF itself, asked for by name
    if inference_gguf::audiocpp::is_audiocpp_gguf(&model_id.join(file)) {
        return Ok(model_id.join(file));
    }
    let model_id = &*local_root(model_id)?;
    if model_id.exists() {
        let path = model_id.join(file);
        if !path.exists() {
            return Err(local_file_missing_error(model_id, file));
        }
        trace!("Loading `{file}` locally at `{}`", path.display());
        return Ok(path);
    }
    ensure_hub_request(model_id, Some(file))?;

    if let Some(path) = offline_cached_file(model_id, revision, file) {
        trace!(
            "Loading `{file}` from local Hugging Face cache at `{}`",
            path.display()
        );
        return Ok(path);
    }

    if is_hf_hub_offline() {
        return Err(offline_missing_file_error(model_id, file, revision));
    }

    fetch(api, model_id, file, revision)
        .map_err(|err| hf_api_error(model_id, Some(file), revision, &err))
}

/// Like [`get_file`] but returns `Ok(None)` (instead of an error) when the file is genuinely missing, and used with `HF_HUB_OFFLINE`.
pub(crate) fn try_get_file(
    api: &ApiRepo,
    model_id: &Path,
    file: &str,
    revision: &str,
) -> std::result::Result<Option<PathBuf>, ApiError> {
    let unpacked = local_root(model_id).ok();
    let model_id = unpacked.as_deref().unwrap_or(model_id);
    if model_id.exists() {
        let path = model_id.join(file);
        if path.exists() {
            trace!("Loading `{file}` locally at `{}`", path.display());
            return Ok(Some(path));
        }
        return Ok(None);
    }
    ensure_hub_request(model_id, Some(file)).map_err(std::io::Error::other)?;

    if let Some(path) = offline_cached_file(model_id, revision, file) {
        return Ok(Some(path));
    }

    if is_hf_hub_offline() {
        return Ok(None);
    }

    match fetch(api, model_id, file, revision) {
        Ok(p) => Ok(Some(p)),
        Err(err) => match api_error_status_code(&err) {
            Some(404) => Ok(None),
            _ => Err(err),
        },
    }
}

pub(crate) async fn try_get_file_async(
    api: &AsyncApiRepo,
    model_id: &Path,
    file: &str,
    revision: &str,
) -> std::result::Result<Option<PathBuf>, AsyncApiError> {
    if model_id.exists() {
        let path = model_id.join(file);
        if path.exists() {
            trace!("Loading `{file}` locally at `{}`", path.display());
            return Ok(Some(path));
        }
        return Ok(None);
    }
    ensure_hub_request(model_id, Some(file)).map_err(std::io::Error::other)?;

    if let Some(path) = offline_cached_file(model_id, revision, file) {
        return Ok(Some(path));
    }

    if is_hf_hub_offline() {
        return Ok(None);
    }

    match api.get(file).await {
        Ok(p) => Ok(Some(p)),
        Err(err) => match async_api_error_status_code(&err) {
            Some(404) => Ok(None),
            _ => Err(err),
        },
    }
}

/// Best-effort file listing for a HF repo. Returns `None` on 404, API failure,
/// or offline-without-cache. Quiet by design: callers choose what to log.
pub fn probe_hf_repo_files(
    model_id: &str,
    revision: &str,
    token_source: &crate::pipeline::TokenSource,
) -> Option<Vec<String>> {
    ensure_hub_request(Path::new(model_id), None).ok()?;
    if is_hf_hub_offline() {
        let files = offline_snapshot_files(Path::new(model_id), revision);
        return (!files.is_empty()).then_some(files);
    }

    let repo = build_api(token_source, false)
        .ok()?
        .repo(Repo::with_revision(
            model_id.to_string(),
            RepoType::Model,
            revision.to_string(),
        ));
    match repo.info() {
        Ok(info) => Some(
            info.siblings
                .into_iter()
                .map(|sibling| sibling.rfilename)
                .collect(),
        ),
        Err(_) => {
            let files = offline_snapshot_files(Path::new(model_id), revision);
            (!files.is_empty()).then_some(files)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        io::{Read, Write},
        net::TcpListener,
        path::Path,
        thread,
    };

    use hf_hub::{
        Cache, Repo, RepoType,
        api::{sync::ApiBuilder, tokio::ApiBuilder as AsyncApiBuilder},
    };
    use tempfile::tempdir;

    use super::{
        list_repo_files_async_with_cache, list_repo_files_with_cache, offline_cached_file_in_cache,
        offline_snapshot_files_in_cache, resolve_hf_cache,
    };

    fn populate_snapshot(
        cache: &Cache,
        model_id: &str,
        revision: &str,
        commit: Option<&str>,
        files: &[&str],
    ) {
        let repo = Repo::with_revision(model_id.to_string(), RepoType::Model, revision.to_string());
        let repo_dir = cache.path().join(repo.folder_name());
        let snapshot_name = match commit {
            Some(commit) => {
                let ref_path = repo_dir.join("refs").join(revision);
                fs::create_dir_all(ref_path.parent().unwrap()).unwrap();
                fs::write(ref_path, commit).unwrap();
                commit
            }
            None => revision,
        };
        let snapshot_dir = repo_dir.join("snapshots").join(snapshot_name);
        for file in files {
            let path = snapshot_dir.join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"{}").unwrap();
        }
    }

    fn unreachable_endpoint() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        format!("http://{addr}")
    }

    fn status_endpoint(status_line: &'static str) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                let response = format!(
                    "HTTP/1.1 {status_line}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        (format!("http://{addr}"), handle)
    }

    #[test]
    fn explicit_cache_path_is_preserved() {
        let path = std::env::temp_dir().join("inference-explicit-hf-cache");
        let cache = resolve_hf_cache(Some(Cache::new(path.clone())));
        assert_eq!(cache.path(), &path);
    }

    #[test]
    fn sync_listing_falls_back_to_cached_snapshot_when_hub_unreachable() {
        let dir = tempdir().unwrap();
        let cache = Cache::new(dir.path().to_path_buf());
        let model_id = "org/cached-model";
        let revision = "main";
        populate_snapshot(
            &cache,
            model_id,
            revision,
            Some("deadbeef"),
            &["config.json", "tokenizer.json", "nested/file.txt"],
        );

        let api = ApiBuilder::from_cache(cache.clone())
            .with_endpoint(unreachable_endpoint())
            .with_progress(false)
            .build()
            .unwrap();
        let repo = api.repo(Repo::with_revision(
            model_id.to_string(),
            RepoType::Model,
            revision.to_string(),
        ));

        for should_error in [false, true] {
            let files = list_repo_files_with_cache(
                &repo,
                Path::new(model_id),
                should_error,
                revision,
                &cache,
            )
            .unwrap();
            assert_eq!(
                files,
                vec!["config.json", "nested/file.txt", "tokenizer.json"]
            );
        }
    }

    #[tokio::test]
    async fn async_listing_falls_back_to_cached_snapshot_when_hub_unreachable() {
        let dir = tempdir().unwrap();
        let cache = Cache::new(dir.path().to_path_buf());
        let model_id = "org/cached-async-model";
        let revision = "main";
        populate_snapshot(
            &cache,
            model_id,
            revision,
            Some("deadbeef"),
            &["config.json", "tokenizer.json"],
        );

        let api = AsyncApiBuilder::from_cache(cache.clone())
            .with_endpoint(unreachable_endpoint())
            .with_progress(false)
            .build()
            .unwrap();
        let repo = api.repo(Repo::with_revision(
            model_id.to_string(),
            RepoType::Model,
            revision.to_string(),
        ));

        for should_error in [false, true] {
            let files = list_repo_files_async_with_cache(
                &repo,
                Path::new(model_id),
                should_error,
                revision,
                &cache,
            )
            .await
            .unwrap();
            assert_eq!(files, vec!["config.json", "tokenizer.json"]);
        }
    }

    #[test]
    fn sync_listing_errors_when_hub_unreachable_and_cache_empty() {
        let dir = tempdir().unwrap();
        let cache = Cache::new(dir.path().to_path_buf());
        let model_id = "org/uncached-model";
        let revision = "main";
        let api = ApiBuilder::from_cache(cache.clone())
            .with_endpoint(unreachable_endpoint())
            .with_progress(false)
            .build()
            .unwrap();
        let repo = api.repo(Repo::with_revision(
            model_id.to_string(),
            RepoType::Model,
            revision.to_string(),
        ));

        assert!(
            list_repo_files_with_cache(&repo, Path::new(model_id), true, revision, &cache).is_err()
        );
        assert!(
            list_repo_files_with_cache(&repo, Path::new(model_id), false, revision, &cache)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn sync_listing_propagates_not_found_even_with_cached_snapshot() {
        let dir = tempdir().unwrap();
        let cache = Cache::new(dir.path().to_path_buf());
        let model_id = "org/missing-remote";
        let revision = "main";
        populate_snapshot(
            &cache,
            model_id,
            revision,
            Some("deadbeef"),
            &["config.json"],
        );

        let (endpoint, server) = status_endpoint("404 Not Found");
        let api = ApiBuilder::from_cache(cache.clone())
            .with_endpoint(endpoint)
            .with_progress(false)
            .build()
            .unwrap();
        let repo = api.repo(Repo::with_revision(
            model_id.to_string(),
            RepoType::Model,
            revision.to_string(),
        ));

        let err = list_repo_files_with_cache(&repo, Path::new(model_id), false, revision, &cache)
            .unwrap_err();
        assert!(err.to_string().contains("404"), "unexpected error: {err}");
        server.join().unwrap();
    }

    #[test]
    fn commit_snapshot_without_ref_is_listed_and_resolved() {
        let dir = tempdir().unwrap();
        let cache = Cache::new(dir.path().to_path_buf());
        let model_id = "org/commit-model";
        let commit = "0123456789abcdef";
        populate_snapshot(&cache, model_id, commit, None, &["config.json"]);

        let files = offline_snapshot_files_in_cache(&cache, Path::new(model_id), commit);
        assert_eq!(files, vec!["config.json"]);
        let path = offline_cached_file_in_cache(&cache, Path::new(model_id), commit, "config.json");
        assert!(path.is_some_and(|p| p.is_file()));
    }
}
