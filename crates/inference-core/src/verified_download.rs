//! Files of a known size and SHA-256 downloaded from outside the Hugging Face hub.

use std::{
    io::{Read, Write},
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

pub(crate) const PARTIAL_SUFFIX: &str = ".part";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
// how long a download may go without a byte before it fails
const READ_STALL_TIMEOUT: Duration = Duration::from_secs(120);
const COPY_BUFFER: usize = 1 << 20;
// plain http is only for a server on this machine
const LOOPBACK_URLS: [&str; 3] = ["http://127.0.0.1", "http://localhost", "http://[::1]"];

/// What a download must be.
pub(crate) struct Expected<'a> {
    pub sha256: &'a str,
    pub size: u64,
}

// a blocking client on its own thread, since model loading can run inside an async runtime
pub(crate) fn on_thread<T: Send>(work: impl FnOnce() -> Result<T> + Send) -> Result<T> {
    std::thread::scope(|scope| {
        scope
            .spawn(work)
            .join()
            .unwrap_or_else(|_| bail!("the download thread panicked"))
    })
}

pub(crate) fn get(url: &str) -> Result<reqwest::blocking::Response> {
    let loopback = LOOPBACK_URLS.iter().any(|prefix| url.starts_with(prefix));
    let client = crate::remote_fetch::blocking_http_client_builder()
        .https_only(!loopback)
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(READ_STALL_TIMEOUT)
        .build()?;
    let response = client
        .get(url)
        .send()
        .with_context(|| format!("fetching {url}"))?;
    if response.status() == reqwest::StatusCode::NOT_FOUND {
        bail!("{url} does not exist");
    }
    Ok(response.error_for_status()?)
}

/// Writes a file of its own beside `target`, renamed into place once its size and hash are the expected ones.
pub(crate) fn download(url: &str, expected: &Expected, target: &Path) -> Result<()> {
    static PARTIALS: AtomicUsize = AtomicUsize::new(0);
    let dir = target.parent().context("a download's path has a dir")?;
    let target_name = target
        .file_name()
        .context("a download's path has a file name")?
        .to_string_lossy();
    std::fs::create_dir_all(dir)?;
    let partial = dir.join(format!(
        ".{target_name}.{}.{}{PARTIAL_SUFFIX}",
        std::process::id(),
        PARTIALS.fetch_add(1, Ordering::Relaxed)
    ));
    let written = on_thread(|| {
        let mut response = get(url)?;
        let mut out = std::fs::File::create(&partial)?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; COPY_BUFFER];
        let mut size = 0u64;
        loop {
            let read = response.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            size += read as u64;
            if size > expected.size {
                bail!("{url} is larger than the expected {} bytes", expected.size);
            }
            hasher.update(&buffer[..read]);
            out.write_all(&buffer[..read])?;
        }
        out.sync_all()?;
        Ok((size, hex(&hasher.finalize())))
    })
    .and_then(|(size, digest)| {
        if size != expected.size {
            bail!("{url} is {size} bytes, expected {}", expected.size);
        }
        if digest != expected.sha256 {
            bail!("{url} has SHA-256 {digest}, expected {}", expected.sha256);
        }
        Ok(())
    });
    if let Err(error) = written {
        let _ = std::fs::remove_file(&partial);
        return Err(error);
    }
    std::fs::rename(&partial, target)?;
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const BODY: &str = "a file";
    const BODY_SHA256: &str = "7365d029861e32c521f8089b00a6fb32daf0615025b69b599d1ce53501b845c2";

    // answers one request on a port of its own
    fn serve() -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = stream.read(&mut [0u8; 1024]).unwrap();
            let len = BODY.len();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {len}\r\n\r\n{BODY}"
            )
            .unwrap();
        });
        url
    }

    #[test]
    fn only_the_expected_file_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("file");
        let size = BODY.len() as u64;
        let wrong = [
            ("0", size),
            (BODY_SHA256, size + 1),
            (BODY_SHA256, size - 1),
        ];
        for (sha256, size) in wrong {
            assert!(download(&serve(), &Expected { sha256, size }, &target).is_err());
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        }
        let expected = Expected {
            sha256: BODY_SHA256,
            size,
        };
        download(&serve(), &expected, &target).unwrap();
        assert_eq!(std::fs::read_to_string(target).unwrap(), BODY);
    }
}
