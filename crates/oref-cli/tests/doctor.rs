use std::process::Command;

fn doctor() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_oref"));
    cmd.arg("doctor");
    cmd
}

#[test]
fn reports_all_missing_requirements_and_fixes() {
    let missing = std::env::temp_dir().join(format!("oref-missing-{}", std::process::id()));
    let output = doctor()
        .env("PATH", &missing)
        .arg("--binary")
        .arg(&missing)
        .arg("--python")
        .arg(&missing)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let stdout = String::from_utf8(output.stdout).unwrap();
    for (name, hint) in [
        ("GPU", "nvidia-smi -L"),
        ("llama.cpp", "--binary"),
        ("queue", "--local"),
        ("model", "--model"),
        ("Python", "--python"),
    ] {
        assert!(
            stdout
                .lines()
                .any(|line| line.starts_with(&format!("FAIL {name}:"))
                    && line.contains("Fix:")
                    && line.contains(hint)),
            "{stdout}"
        );
    }
}

#[cfg(unix)]
#[test]
fn checks_queue_and_local_modes_and_each_model() {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;

    let dir = std::env::temp_dir().join(format!("oref-doctor-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let smi = dir.join("nvidia-smi");
    fs::write(
        &smi,
        "#!/bin/sh\n[ \"$1\" = -L ] && echo 'GPU 0: fixture'\n",
    )
    .unwrap();
    fs::set_permissions(&smi, fs::Permissions::from_mode(0o755)).unwrap();
    let bench = dir.join("llama-bench");
    fs::write(
        &bench,
        "#!/bin/sh\n[ \"$1\" = --version ] && echo 'version: 1 (build 12977, commit fixture)'\n",
    )
    .unwrap();
    fs::set_permissions(&bench, fs::Permissions::from_mode(0o755)).unwrap();
    let paths = std::env::join_paths(
        std::iter::once(dir.clone())
            .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
    )
    .unwrap();
    let model = dir.join("model.gguf");
    fs::write(&model, b"GGUF").unwrap();
    let run = |extra: &[&str]| {
        doctor()
            .env("PATH", &paths)
            .env(
                "PYTHONPATH",
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python"),
            )
            .arg("--model")
            .arg(&model)
            .args(extra)
            .output()
            .unwrap()
    };
    for mode in [vec!["--queue-dir", dir.to_str().unwrap()], vec!["--local"]] {
        let output = run(&mode);
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(output.status.success(), "{stdout}");
        assert_eq!(
            stdout
                .lines()
                .filter(|line| line.starts_with("PASS "))
                .count(),
            5
        );
    }
    let bad = dir.join("bad.gguf");
    fs::write(&bad, "HTML").unwrap();
    let output = run(&[
        "--queue-dir",
        bad.to_str().unwrap(),
        "--model",
        bad.to_str().unwrap(),
    ]);
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(output.status.code(), Some(1));
    for label in ["PASS GPU:", "FAIL queue:", "PASS model:", "FAIL model:"] {
        assert!(stdout.contains(label), "{stdout}");
    }
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(unix)]
#[test]
fn rejects_an_executable_that_is_not_llama_bench() {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    let dir = std::env::temp_dir().join(format!("oref-doctor-fake-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let fake = dir.join("llama-bench");
    fs::write(&fake, "#!/bin/sh\nexit 0\n").unwrap();
    fs::set_permissions(&fake, fs::Permissions::from_mode(0o755)).unwrap();
    let output = doctor()
        .arg("--local")
        .arg("--binary")
        .arg(&fake)
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        stdout
            .lines()
            .any(|l| l.starts_with("FAIL llama.cpp:") && l.contains("no version line")),
        "{stdout}"
    );
}
