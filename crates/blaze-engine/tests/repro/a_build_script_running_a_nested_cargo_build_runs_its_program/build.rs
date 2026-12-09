use std::{env, fs, path::Path, process::Command};

fn main() {
    let out = env::var("OUT_DIR").unwrap();
    let nested = Path::new(&out).join("nested");
    fs::create_dir_all(nested.join("src")).unwrap();
    fs::copy("nested/Cargo.toml.in", nested.join("Cargo.toml")).unwrap();
    fs::copy("nested/src/main.rs", nested.join("src/main.rs")).unwrap();
    let target_dir = Path::new(&out).join("nested-target");
    let target = env::var("TARGET").unwrap();
    let status = Command::new("cargo")
        .args(["build", "--release"])
        .current_dir(&nested)
        .env("CARGO_TARGET_DIR", &target_dir)
        .env("CARGO_BUILD_TARGET", &target)
        .status()
        .unwrap();
    assert!(status.success(), "the nested `cargo build` failed: {status}");
    let program = target_dir.join(&target).join("release").join("nested");
    let said = Command::new(&program).output().unwrap();
    assert!(said.status.success(), "{} failed: {}", program.display(), said.status);
    let said = String::from_utf8(said.stdout).unwrap();
    println!("cargo:rustc-env=NESTED_SAID={}", said.trim());
}
