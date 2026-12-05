//! Windows resources for `rustrag.exe`: version information and a manifest.
//!
//! An executable without them is what antivirus heuristics distrust most. On an
//! MSVC Windows target this writes a resource script from the package version,
//! compiles it with `rc.exe` (the Windows SDK; `RC` overrides the lookup) and
//! links it into the binary. Other targets are left alone. Without `rc.exe` the
//! build goes on with a warning; `RUSTRAG_REQUIRE_RESOURCES=1` (release builds)
//! makes that an error. No dependencies.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "packaging/windows_resources.rs"]
mod windows_resources;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=packaging/windows_resources.rs");
    println!("cargo:rerun-if-env-changed=RC");
    println!("cargo:rerun-if-env-changed=RUSTRAG_REQUIRE_RESOURCES");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let required = env::var("RUSTRAG_REQUIRE_RESOURCES").as_deref() == Ok("1");
    if let Err(message) = embed() {
        if required {
            panic!("{message}");
        }
        println!("cargo:warning=rustrag.exe gets no version information: {message}");
    }
}

fn embed() -> Result<(), String> {
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc") {
        return Err("only the MSVC target is supported (needs rc.exe)".into());
    }
    let rc = find_rc().ok_or("rc.exe not found (install the Windows SDK or set RC)")?;
    let out = PathBuf::from(env::var("OUT_DIR").map_err(|error| error.to_string())?);
    let manifest = out.join("rustrag.manifest");
    fs::write(&manifest, windows_resources::manifest()).map_err(|error| error.to_string())?;
    let version = env::var("CARGO_PKG_VERSION").map_err(|error| error.to_string())?;
    let description = env::var("CARGO_PKG_DESCRIPTION").unwrap_or_default();
    let script = out.join("rustrag.rc");
    fs::write(
        &script,
        windows_resources::resource_script(
            &windows_resources::Identity {
                version: &version,
                description: &description,
            },
            &manifest.display().to_string(),
        ),
    )
    .map_err(|error| error.to_string())?;
    let compiled = out.join("rustrag.res");
    let output = Command::new(&rc)
        .args(["/nologo", "/fo"])
        .arg(&compiled)
        .arg(&script)
        .output()
        .map_err(|error| format!("{}: {error}", rc.display()))?;
    if !output.status.success() {
        return Err(format!(
            "{} failed: {}{}",
            rc.display(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    // The resource carries the manifest, so the linker must not add its own.
    println!("cargo:rustc-link-arg-bins=/MANIFEST:NO");
    println!("cargo:rustc-link-arg-bins={}", compiled.display());
    Ok(())
}

/// `rc.exe`: `RC`, then `PATH`, then the newest Windows SDK.
fn find_rc() -> Option<PathBuf> {
    if let Some(path) = env::var_os("RC").map(PathBuf::from) {
        return path.is_file().then_some(path);
    }
    if let Some(path) = env::var_os("PATH").and_then(|paths| {
        env::split_paths(&paths)
            .map(|directory| directory.join("rc.exe"))
            .find(|candidate| candidate.is_file())
    }) {
        return Some(path);
    }
    let kits = env::var_os("ProgramFiles(x86)")
        .or_else(|| env::var_os("ProgramFiles"))
        .map(|root| Path::new(&root).join("Windows Kits").join("10").join("bin"))?;
    let mut versions: Vec<(Vec<u32>, PathBuf)> = fs::read_dir(kits)
        .ok()?
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            let numbers: Vec<u32> = name
                .split('.')
                .filter_map(|part| part.parse().ok())
                .collect();
            (numbers.len() == 4).then(|| (numbers, entry.path()))
        })
        .collect();
    versions.sort();
    let architecture = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("x86") => "x86",
        Ok("aarch64") => "arm64",
        _ => "x64",
    };
    versions
        .into_iter()
        .rev()
        .map(|(_, directory)| directory.join(architecture).join("rc.exe"))
        .find(|candidate| candidate.is_file())
}
