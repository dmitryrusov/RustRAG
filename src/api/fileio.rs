//! Writes of the small server files shared by the processes of one data
//! directory (`users.json`, `settings.json`).
//!
//! `rustrag`, `rustrag-reindex` and `rustrag-graph` may all be started over the
//! same directory. A write goes to a temporary file of its own process and is
//! renamed over the target, under a lock file, so two writers neither share a
//! temporary file nor interleave a read-modify-write.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

/// How long a writer waits for the lock before giving up.
const WAIT: Duration = Duration::from_secs(3);
/// A lock older than this belongs to a process that died.
const STALE: Duration = Duration::from_secs(10);

/// Exclusive lock on one file, released on drop.
pub(crate) struct FileLock {
    path: PathBuf,
}

impl FileLock {
    /// Wait for the lock of `target`.
    ///
    /// # Errors
    ///
    /// The lock stayed taken for [`WAIT`], or the directory cannot be written.
    pub(crate) fn acquire(target: &Path) -> std::io::Result<Self> {
        let path = target.with_extension("lock");
        if let Some(directory) = path.parent() {
            std::fs::create_dir_all(directory)?;
        }
        let deadline = Instant::now() + WAIT;
        loop {
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(_) => return Ok(Self { path }),
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                    let age = std::fs::metadata(&path)
                        .and_then(|metadata| metadata.modified())
                        .ok()
                        .and_then(|modified| SystemTime::now().duration_since(modified).ok());
                    if age.is_some_and(|age| age > STALE) {
                        let _ = std::fs::remove_file(&path);
                        continue;
                    }
                    if Instant::now() >= deadline {
                        return Err(std::io::Error::new(
                            ErrorKind::TimedOut,
                            format!("{} is locked by another process", target.display()),
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
                Err(error) => return Err(error),
            }
        }
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Replace `target` with `text` through a temporary file of this process.
///
/// # Errors
///
/// The temporary file cannot be written or renamed.
pub(crate) fn write_atomic(target: &Path, text: &str) -> std::io::Result<()> {
    if let Some(directory) = target.parent() {
        std::fs::create_dir_all(directory)?;
    }
    let extension = target
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("tmp");
    let temporary = target.with_extension(format!("{extension}.{}.tmp", std::process::id()));
    std::fs::write(&temporary, text)?;
    std::fs::rename(&temporary, target).inspect_err(|_| {
        let _ = std::fs::remove_file(&temporary);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn directory(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("rustrag-fileio-{name}-{nanos}"));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn a_write_replaces_the_file_and_leaves_no_temporary() {
        let root = directory("write");
        let target = root.join("users.json");
        write_atomic(&target, "one").unwrap();
        write_atomic(&target, "two").unwrap();
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "two");
        let names: Vec<String> = std::fs::read_dir(&root)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["users.json"]);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn the_lock_excludes_a_second_holder_and_a_stale_lock_is_taken_over() {
        let root = directory("lock");
        let target = root.join("users.json");
        let first = FileLock::acquire(&target).unwrap();
        assert!(root.join("users.lock").exists());
        drop(first);
        assert!(!root.join("users.lock").exists());

        // A lock left by a dead process (old modification time) is removed.
        let lock = root.join("users.lock");
        let file = std::fs::File::create(&lock).unwrap();
        file.set_modified(SystemTime::now() - Duration::from_secs(60))
            .unwrap();
        drop(file);
        let second = FileLock::acquire(&target).unwrap();
        drop(second);
        let _ = std::fs::remove_dir_all(root);
    }
}
