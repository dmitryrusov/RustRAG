//! The text of the Windows resources (`build.rs` compiles it on Windows; the
//! text itself is checked on every platform).

#[path = "../packaging/windows_resources.rs"]
mod windows_resources;

use windows_resources::{manifest, numeric_version, resource_script, Identity};

#[test]
fn the_cargo_version_becomes_four_numbers() {
    assert_eq!(numeric_version("0.65.0"), [0, 65, 0, 0]);
    assert_eq!(numeric_version("1.2.3-rc.1"), [1, 2, 3, 0]);
    assert_eq!(numeric_version("2.0.1+build5"), [2, 0, 1, 0]);
    assert_eq!(numeric_version("7"), [7, 0, 0, 0]);
    assert_eq!(numeric_version("x.y"), [0, 0, 0, 0]);
}

#[test]
fn the_script_names_the_product_and_the_version() {
    let script = resource_script(
        &Identity {
            version: "0.65.0",
            description: "A \"quoted\" description",
        },
        "C:\\target\\out\\rustrag.manifest",
    );
    assert!(
        script.starts_with("1 24 \"C:/target/out/rustrag.manifest\"\n"),
        "{script}"
    );
    assert!(script.contains("FILEVERSION 0,65,0,0"));
    assert!(script.contains("PRODUCTVERSION 0,65,0,0"));
    assert!(script.contains("VALUE \"FileVersion\", \"0.65.0.0\""));
    assert!(script.contains("VALUE \"ProductVersion\", \"0.65.0\""));
    assert!(script.contains("VALUE \"ProductName\", \"RustRAG\""));
    assert!(script.contains("VALUE \"CompanyName\", \"RustRAG\""));
    assert!(script.contains("VALUE \"OriginalFilename\", \"rustrag.exe\""));
    assert!(script.contains("VALUE \"LegalCopyright\""));
    assert!(
        script.contains("VALUE \"FileDescription\", \"A \"\"quoted\"\" description\""),
        "quotes are doubled for rc.exe: {script}"
    );
    assert!(script.contains("VALUE \"Translation\", 0x409, 1200"));
    assert_eq!(
        script.matches("BEGIN").count(),
        script.matches("END").count(),
        "balanced blocks: {script}"
    );
    assert!(!script.contains("#include"), "rc.exe needs no include path");
}

#[test]
fn the_manifest_asks_for_no_elevation_and_lists_the_systems() {
    let text = manifest();
    assert!(text.contains("level=\"asInvoker\""));
    assert!(text.contains("<longPathAware"));
    assert_eq!(
        text.matches("<supportedOS").count(),
        5,
        "Vista to Windows 10 and 11"
    );
    assert!(
        text.contains("{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}"),
        "Windows 10 and 11"
    );
    assert!(text.starts_with("<?xml"));
    assert_eq!(text.matches('<').count(), text.matches('>').count());
}
