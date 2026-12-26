//! A local path given to a command never reaches the Hub, here an endpoint that records what it is asked.

use std::{
    io::{Read, Write},
    net::TcpListener,
    path::Path,
    process::Command,
    sync::{Arc, Mutex},
    thread,
};

const REQUEST_BYTES: usize = 4096;

struct Hub {
    endpoint: String,
    requests: Arc<Mutex<Vec<String>>>,
}

impl Hub {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = requests.clone();
        thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut request = vec![0; REQUEST_BYTES];
                let read = stream.read(&mut request).unwrap_or(0);
                let line = String::from_utf8_lossy(&request[..read]);
                recorded
                    .lock()
                    .unwrap()
                    .push(line.lines().next().unwrap_or_default().to_string());
                let _ = stream.write_all(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
            }
        });
        Self { endpoint, requests }
    }

    /// A failing command's error output and the requests it made.
    fn run(&self, dir: &Path, args: &[&str]) -> (String, Vec<String>) {
        self.requests.lock().unwrap().clear();
        let output = Command::new(env!("CARGO_BIN_EXE_inference"))
            .args(args)
            .current_dir(dir)
            .env("HF_ENDPOINT", &self.endpoint)
            .env("HF_HOME", dir.join("hf"))
            .env_remove("HF_HUB_OFFLINE")
            .env_remove("HF_HUB_CACHE")
            .env("NO_PROXY", "127.0.0.1")
            .output()
            .unwrap();
        assert!(!output.status.success(), "{args:?} succeeded");
        let log = [output.stdout, output.stderr].concat();
        (
            String::from_utf8_lossy(&log).into_owned(),
            self.requests.lock().unwrap().clone(),
        )
    }
}

#[test]
fn no_command_asks_the_hub_for_a_local_path() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name).to_string_lossy().into_owned();
    for file in ["a.gguf", "b.gguf", "base", "text"] {
        std::fs::write(path(file), []).unwrap();
    }
    let (base, text, out) = (path("base"), path("text"), path("out.gguf"));
    let commands: &[&[&str]] = &[
        &["run"],
        &["serve", "--port", "0"],
        &["bench"],
        &["tune"],
        &["agent"],
        &["quantize", "--isq", "4", "-o", &out],
        &["quantize", "kld", "--kld-base", &base],
        &["quantize", "kv-layers", "--kld-base", &base],
        &[
            "quantize",
            "hessians",
            "--calibration-file",
            &text,
            "-o",
            &out,
        ],
        &[
            "quantize",
            "exl3",
            "--bits",
            "4",
            "--calibration-file",
            &text,
            "-o",
            &out,
        ],
        &["quantize", "asr", "-o", &out],
        &["quantize", "hidream-o1", "-o", &out],
        &["uqff", "report"],
        &["uqff", "verify"],
        &["uqff", "inspect"],
    ];
    let hub = Hub::start();
    let existing = format!("{};{}", path("a.gguf"), path("b.gguf"));
    let one_missing = format!("{};{}", path("a.gguf"), path("missing.gguf"));
    let absolute = path("missing");
    for command in commands {
        for model in [&existing, &one_missing, &absolute, "./missing", "~/missing"] {
            let (log, requests) = hub.run(dir.path(), &[command, &["-m", model][..]].concat());
            assert!(requests.is_empty(), "{command:?} -m {model}: {requests:?}");
            if model != existing {
                assert!(
                    log.contains("does not exist"),
                    "{command:?} -m {model}: {log}"
                );
            }
        }
    }

    let missing_file = path("missing.gguf");
    for command in &commands[..6] {
        for model in [&[][..], &["-m", "org/model"][..]] {
            let args = [command, model, &["-f", &missing_file][..]].concat();
            let (log, requests) = hub.run(dir.path(), &args);
            assert!(requests.is_empty(), "{args:?}: {requests:?}");
            assert!(log.contains("missing.gguf"), "{args:?}: {log}");
        }
    }

    let (_, requests) = hub.run(dir.path(), &["bench", "-m", "org/model"]);
    assert!(
        requests.iter().any(|request| request.contains("org/model")),
        "a repository id is asked of the endpoint: {requests:?}"
    );
}
