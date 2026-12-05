//! Text of the Windows resources of `rustrag.exe`: version information and the
//! application manifest.
//!
//! Shared by `build.rs` (which compiles them) and `tests/windows_resources.rs`
//! (which checks the text on every platform), so it has no dependencies.

/// Identity shown in the file properties.
pub struct Identity<'a> {
    pub version: &'a str,
    pub description: &'a str,
}

/// `major.minor.patch` of a Cargo version as four 16-bit numbers; a
/// pre-release or build suffix is ignored and a missing part is `0`.
pub fn numeric_version(version: &str) -> [u16; 4] {
    let core = version.split(['-', '+']).next().unwrap_or("");
    let mut parts = [0u16; 4];
    for (slot, text) in parts.iter_mut().zip(core.split('.')) {
        *slot = text.parse().unwrap_or(0);
    }
    parts
}

fn quoted(text: &str) -> String {
    format!("\"{}\"", text.replace('"', "\"\""))
}

/// The resource script: `VERSIONINFO` plus the manifest at `manifest_path`.
///
/// Written without `#include <winver.h>`, so `rc.exe` needs no include path:
/// the numeric values are those of the header.
pub fn resource_script(identity: &Identity<'_>, manifest_path: &str) -> String {
    let [major, minor, patch, build] = numeric_version(identity.version);
    let numeric = format!("{major},{minor},{patch},{build}");
    let text = format!("{major}.{minor}.{patch}.{build}");
    let strings = [
        ("CompanyName", "RustRAG"),
        ("FileDescription", identity.description),
        ("FileVersion", text.as_str()),
        ("InternalName", "rustrag"),
        (
            "LegalCopyright",
            "Copyright (c) RustRAG contributors. MIT License.",
        ),
        ("OriginalFilename", "rustrag.exe"),
        ("ProductName", "RustRAG"),
        ("ProductVersion", identity.version),
    ];
    let mut block = String::new();
    for (key, value) in strings {
        block.push_str(&format!("            VALUE \"{key}\", {}\n", quoted(value)));
    }
    format!(
        "1 24 {manifest}\n\
         \n\
         1 VERSIONINFO\n\
         FILEVERSION {numeric}\n\
         PRODUCTVERSION {numeric}\n\
         FILEFLAGSMASK 0x3fL\n\
         FILEFLAGS 0x0L\n\
         FILEOS 0x40004L\n\
         FILETYPE 0x1L\n\
         FILESUBTYPE 0x0L\n\
         BEGIN\n\
         \x20   BLOCK \"StringFileInfo\"\n\
         \x20   BEGIN\n\
         \x20       BLOCK \"040904b0\"\n\
         \x20       BEGIN\n\
         {block}\
         \x20       END\n\
         \x20   END\n\
         \x20   BLOCK \"VarFileInfo\"\n\
         \x20   BEGIN\n\
         \x20       VALUE \"Translation\", 0x409, 1200\n\
         \x20   END\n\
         END\n",
        manifest = quoted(&manifest_path.replace('\\', "/")),
    )
}

/// The application manifest: no elevation, the Windows versions the program
/// was written for, and paths longer than 260 characters.
pub fn manifest() -> String {
    "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
     <assembly xmlns=\"urn:schemas-microsoft-com:asm.v1\" manifestVersion=\"1.0\">\n\
     \x20 <trustInfo xmlns=\"urn:schemas-microsoft-com:asm.v3\">\n\
     \x20   <security>\n\
     \x20     <requestedPrivileges>\n\
     \x20       <requestedExecutionLevel level=\"asInvoker\" uiAccess=\"false\"/>\n\
     \x20     </requestedPrivileges>\n\
     \x20   </security>\n\
     \x20 </trustInfo>\n\
     \x20 <compatibility xmlns=\"urn:schemas-microsoft-com:compatibility.v1\">\n\
     \x20   <application>\n\
     \x20     <supportedOS Id=\"{e2011457-1546-43c5-a5fe-008deee3d3f0}\"/>\n\
     \x20     <supportedOS Id=\"{35138b9a-5d96-4fbd-8e2d-a2440225f93a}\"/>\n\
     \x20     <supportedOS Id=\"{4a2f28e3-53b9-4441-ba9c-d69d4a4a6e38}\"/>\n\
     \x20     <supportedOS Id=\"{1f676c76-80e1-4239-95bb-83d0f6d0da78}\"/>\n\
     \x20     <supportedOS Id=\"{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}\"/>\n\
     \x20   </application>\n\
     \x20 </compatibility>\n\
     \x20 <application xmlns=\"urn:schemas-microsoft-com:asm.v3\">\n\
     \x20   <windowsSettings>\n\
     \x20     <longPathAware xmlns=\"http://schemas.microsoft.com/SMI/2016/WindowsSettings\">true</longPathAware>\n\
     \x20   </windowsSettings>\n\
     \x20 </application>\n\
     </assembly>\n"
        .to_string()
}
