use crate::Fail;
use clap::Args;
use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Args)]
pub(crate) struct Options {
    #[arg(
        long,
        value_name = "PATH",
        help = "Executable llama.cpp benchmark binary (default: llama-bench on PATH)"
    )]
    binary: Option<PathBuf>,
    #[arg(
        long,
        conflicts_with = "local",
        help = "Path to the queue runner's inbox directory"
    )]
    queue_dir: Option<PathBuf>,
    #[arg(long, help = "Check this host without a queue")]
    local: bool,
    #[arg(
        long,
        value_name = "GGUF",
        help = "Model file to inspect (repeat for each file or shard)"
    )]
    model: Vec<PathBuf>,
    #[arg(
        long,
        value_name = "EXE",
        help = "Python interpreter with oref_py installed"
    )]
    python: Option<PathBuf>,
}

fn executable(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(windows)]
    {
        path.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("exe"))
    }
}

fn probe(program: &Path, args: &[&str]) -> Result<String, String> {
    let output = Command::new(program)
        .args(args)
        .output()
        .map_err(|e| format!("{}: {e}", program.display()))?;
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let reason = stderr.lines().rev().find(|line| !line.trim().is_empty());
        Err(match reason {
            Some(line) => format!(
                "{} returned {}: {}",
                program.display(),
                output.status,
                line.trim()
            ),
            None => format!("{} returned {}", program.display(), output.status),
        })
    }
}

fn bench_version(path: &Path) -> Result<String, String> {
    let output = Command::new(path)
        .arg("--version")
        .output()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if !output.status.success() {
        return Err(format!(
            "{} --version returned {}",
            path.display(),
            output.status
        ));
    }
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    text.lines()
        .find(|line| line.starts_with("version:"))
        .map(|line| format!("{} ({line})", path.display()))
        .ok_or_else(|| format!("{} --version printed no version line", path.display()))
}

fn model_header(path: &Path) -> Result<String, String> {
    let check = || -> std::io::Result<bool> {
        if !fs::metadata(path)?.is_file() {
            return Ok(false);
        }
        let mut magic = [0; 4];
        File::open(path)?.read_exact(&mut magic)?;
        Ok(&magic == b"GGUF")
    };
    match check() {
        Ok(true) => Ok(path.display().to_string()),
        Ok(false) => Err(format!("{} is not a GGUF file", path.display())),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

pub(crate) fn run(options: Options) -> Result<(), Fail> {
    let mut failures = 0;
    let mut check = |name: &str, result: Result<String, String>, hint: &str| match result {
        Ok(detail) => println!("PASS {name}: {detail}"),
        Err(detail) => {
            println!("FAIL {name}: {detail}. Fix: {hint}");
            failures += 1;
        }
    };
    let gpu = probe(Path::new("nvidia-smi"), &["-L"]).and_then(|output| {
        output
            .lines()
            .find(|line| line.starts_with("GPU "))
            .map(str::to_owned)
            .ok_or_else(|| "no NVIDIA GPU listed".to_owned())
    });
    check(
        "GPU",
        gpu,
        "Install the NVIDIA driver and verify nvidia-smi -L lists a GPU.",
    );
    let binary = match options.binary {
        Some(path) => {
            if executable(&path) {
                bench_version(&path)
            } else {
                Err(format!("{} is missing or not executable", path.display()))
            }
        }
        None => env::var_os("PATH")
            .and_then(|paths| {
                env::split_paths(&paths)
                    .map(|dir| dir.join(format!("llama-bench{}", env::consts::EXE_SUFFIX)))
                    .find(|path| executable(path))
            })
            .ok_or_else(|| "llama-bench missing on PATH".to_owned())
            .and_then(|path| bench_version(&path)),
    };
    check(
        "llama.cpp",
        binary,
        "Build or install llama-bench and pass its executable path with --binary.",
    );
    let queue = match options.queue_dir {
        Some(dir) => fs::read_dir(&dir)
            .map(|_| dir.display().to_string())
            .map_err(|e| format!("{}: {e}", dir.display())),
        None if options.local => Ok("local mode".into()),
        None => Err("no queue selected".into()),
    };
    check(
        "queue",
        queue,
        "Pass --queue-dir with a readable queue inbox, or select --local.",
    );
    let model_hint = "Pass --model with the path of a readable GGUF model.";
    if options.model.is_empty() {
        check("model", Err("no files supplied".into()), model_hint);
    }
    for path in options.model {
        check("model", model_header(&path), model_hint);
    }
    let python = options
        .python
        .as_deref()
        .unwrap_or(Path::new(if cfg!(windows) { "python" } else { "python3" }));
    let version = probe(
        python,
        &[
            "-c",
            "import sys, oref_py; print(sys.version.split()[0]); sys.exit(sys.version_info < (3, 10))",
        ],
    );
    check(
        "Python",
        version,
        "Run uv sync --locked in python/ using Python 3.10+ and pass its virtual environment interpreter with --python.",
    );
    if failures == 0 {
        Ok(())
    } else {
        Err(Fail::Io(format!("{failures} doctor checks failed")))
    }
}
