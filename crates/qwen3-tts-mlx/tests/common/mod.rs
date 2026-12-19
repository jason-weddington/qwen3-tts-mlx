use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;

pub fn fixture(path: impl AsRef<Path>) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(path)
}

pub fn read<T: DeserializeOwned>(path: impl AsRef<Path>) -> T {
    serde_json::from_reader(std::fs::File::open(fixture(path)).unwrap()).unwrap()
}
