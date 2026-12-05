use crate::canon;
use crate::types::Manifest;
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::path::Path;

pub fn read_manifest(path: &Path) -> Result<(Manifest, String), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let sha = canon::sha256_hex(&bytes);
    let m = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((m, sha))
}

pub fn parse_jsonl<T: DeserializeOwned>(text: &str, name: &str) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        out.push(serde_json::from_str(line).map_err(|e| format!("{name} line {}: {e}", i + 1))?);
    }
    Ok(out)
}

pub fn read_jsonl<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_jsonl(&text, &path.display().to_string())
}

pub fn to_jsonl<T: Serialize>(rows: &[T]) -> String {
    canon::jsonl(rows)
}
