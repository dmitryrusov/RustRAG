//! Users for the admin page.
//!
//! The user list lives in `<data dir>/.rustrag/users.json`. Passwords are stored as
//! PBKDF2-HMAC-SHA256 hashes (120 000 iterations, 16-byte salt) and are never
//! serialized back to a client. A user is only accepted for login while it
//! exists and is not disabled.

use std::path::{Path, PathBuf};

use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;

use crate::error::{Error, Result};

/// PBKDF2 iterations. Chosen for a login that stays under ~100 ms on a server
/// CPU while making an offline dictionary attack expensive.
const ITERATIONS: u32 = 120_000;
/// Salt size in bytes.
const SALT: usize = 16;
/// Derived key size in bytes.
const KEY: usize = 32;
/// Prefix of a stored hash line.
const PREFIX: &str = "pbkdf2-sha256";

/// What a user may do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// May change settings and manage users.
    Admin,
    /// May query and browse.
    Viewer,
}

impl Role {
    /// Parse the wire spelling.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "admin" => Some(Self::Admin),
            "viewer" => Some(Self::Viewer),
            _ => None,
        }
    }

    /// Wire spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Admin => "admin",
            Self::Viewer => "viewer",
        }
    }
}

/// Where the password of an account is checked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// The hash in the user list.
    #[default]
    Local,
    /// The LDAP or Active Directory server; the list keeps only the name, the
    /// role of the last sign-in and the disabled flag.
    Ldap,
}

/// One stored user.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct User {
    /// Login name.
    pub username: String,
    /// PBKDF2 hash line.
    #[serde(default)]
    pub password: String,
    /// Role.
    pub role: Role,
    /// Disabled accounts cannot log in and lose their sessions.
    #[serde(default)]
    pub disabled: bool,
    /// Creation time, Unix seconds.
    #[serde(default)]
    pub created_at: u64,
    /// Where the password is checked.
    #[serde(default)]
    pub source: Source,
}

/// A user as the admin page sees it (no hash).
#[derive(Clone, Debug, Serialize)]
pub struct UserView {
    /// Login name.
    pub username: String,
    /// Role.
    pub role: Role,
    /// Disabled flag.
    pub disabled: bool,
    /// Creation time.
    pub created_at: u64,
    /// Where the password is checked.
    pub source: Source,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct UsersFile {
    #[serde(default)]
    users: Vec<User>,
}

/// The users whose names the API could have created. A name from a hand-edited
/// file is ignored: the admin page shows names, and one with markup in it must
/// not reach the page.
fn named_users(users: Vec<User>) -> Vec<User> {
    users
        .into_iter()
        .filter(|user| {
            let valid = validate_username(&user.username).is_ok();
            if !valid {
                eprintln!("rustrag: ignoring a user with an invalid name in the user list");
            }
            valid
        })
        .collect()
}

/// File-backed user list, atomically written.
pub struct UserStore {
    path: PathBuf,
    users: Vec<User>,
}

impl UserStore {
    /// Load the user list, falling back to an empty one.
    pub fn load(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let users = std::fs::read_to_string(&path)
            .ok()
            .and_then(|text| serde_json::from_str::<UsersFile>(&text).ok())
            .map(|file| named_users(file.users))
            .unwrap_or_default();
        Self { path, users }
    }

    /// Storage location.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Users without password hashes, sorted by name.
    pub fn list(&self) -> Vec<UserView> {
        let mut views: Vec<UserView> = self
            .users
            .iter()
            .map(|user| UserView {
                username: user.username.clone(),
                role: user.role,
                disabled: user.disabled,
                created_at: user.created_at,
                source: user.source,
            })
            .collect();
        views.sort_by(|left, right| left.username.cmp(&right.username));
        views
    }

    /// Whether the list has no users.
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.users.is_empty()
    }

    /// Create a user and persist the list.
    #[cfg(test)]
    pub fn create(&mut self, username: &str, password: &str, role: Role) -> Result<()> {
        validate_password(password)?;
        self.create_hashed(username, hash_password(password)?, role)
    }

    /// Create a user from a hash made by [`hash_new_password`] and persist.
    pub fn create_hashed(&mut self, username: &str, hash: String, role: Role) -> Result<()> {
        validate_username(username)?;
        self.mutate(|users| {
            if users.iter().any(|user| user.username == username) {
                return Err(Error::Message(format!("user {username} already exists")));
            }
            users.push(User {
                username: username.to_string(),
                password: hash,
                role,
                disabled: false,
                created_at: now(),
                source: Source::Local,
            });
            Ok(())
        })
    }

    /// Where an account's password is checked and whether it is disabled;
    /// `None` for a name the list does not know.
    pub fn lookup(&self, username: &str) -> Option<(Source, bool)> {
        self.users
            .iter()
            .find(|user| user.username == username)
            .map(|user| (user.source, user.disabled))
    }

    /// Record a person the directory accepted: add the account on the first
    /// sign-in and keep its role as the groups give it now.
    ///
    /// Returns `Ok(false)` without changing anything when the name belongs to a
    /// local account or the account is disabled; an administrator's decision
    /// outlasts the directory's answer.
    pub fn upsert_directory_user(&mut self, username: &str, role: Role) -> Result<bool> {
        validate_username(username)?;
        self.mutate(
            |users| match users.iter_mut().find(|user| user.username == username) {
                Some(user) if user.source != Source::Ldap || user.disabled => Ok(false),
                Some(user) => {
                    user.role = role;
                    Ok(true)
                }
                None => {
                    users.push(User {
                        username: username.to_string(),
                        password: String::new(),
                        role,
                        disabled: false,
                        created_at: now(),
                        source: Source::Ldap,
                    });
                    Ok(true)
                }
            },
        )
    }

    /// Remove a user and persist.
    pub fn delete(&mut self, username: &str) -> Result<bool> {
        self.mutate(|users| {
            let before = users.len();
            users.retain(|user| user.username != username);
            Ok(users.len() != before)
        })
    }

    /// Enable or disable a user and persist.
    pub fn set_disabled(&mut self, username: &str, disabled: bool) -> Result<bool> {
        self.mutate(|users| {
            let Some(user) = users.iter_mut().find(|user| user.username == username) else {
                return Ok(false);
            };
            user.disabled = disabled;
            Ok(true)
        })
    }

    /// Replace a password with a hash made by [`hash_new_password`] and persist.
    pub fn set_password_hash(&mut self, username: &str, hash: String) -> Result<bool> {
        self.mutate(|users| {
            let Some(user) = users.iter_mut().find(|user| user.username == username) else {
                return Ok(false);
            };
            if user.source == Source::Ldap {
                return Err(Error::Message(
                    "the password of a directory account is changed in the directory".into(),
                ));
            }
            user.password = hash;
            Ok(true)
        })
    }

    /// Role of an enabled user with a matching password.
    #[cfg(test)]
    pub fn verify(&self, username: &str, password: &str) -> Option<Role> {
        let (role, hash) = self.login_material(username);
        role.filter(|_| verify_password(password, &hash))
    }

    /// What a login needs, taken under the lock so the hash can be computed
    /// outside it: the role of an enabled user and the stored hash. For an
    /// unknown or disabled name the hash is a fixed dummy of the same cost, so
    /// the answer does not take less time for a name that does not exist.
    pub fn login_material(&self, username: &str) -> (Option<Role>, String) {
        match self
            .users
            .iter()
            .find(|user| user.username == username && !user.disabled)
        {
            Some(user) => (Some(user.role), user.password.clone()),
            None => (None, dummy_hash().to_string()),
        }
    }

    /// Role of an enabled user, without a password.
    pub fn role_of(&self, username: &str) -> Option<Role> {
        self.users
            .iter()
            .find(|user| user.username == username && !user.disabled)
            .map(|user| user.role)
    }

    /// Apply `change` to the list as it is on disk and write the result.
    ///
    /// Other processes over the same data directory may have added or removed
    /// users since this one loaded the file; writing the list from memory
    /// would undo that. The memory follows only once the file is written.
    fn mutate<R>(&mut self, change: impl FnOnce(&mut Vec<User>) -> Result<R>) -> Result<R> {
        let _lock = super::fileio::FileLock::acquire(&self.path)?;
        let mut users = std::fs::read_to_string(&self.path)
            .ok()
            .and_then(|text| serde_json::from_str::<UsersFile>(&text).ok())
            .map_or_else(|| self.users.clone(), |file| named_users(file.users));
        let result = change(&mut users)?;
        let mut text = serde_json::to_string_pretty(&UsersFile {
            users: users.clone(),
        })?;
        text.push('\n');
        super::fileio::write_atomic(&self.path, &text)?;
        self.users = users;
        Ok(result)
    }
}

/// Shared user list; writes are rare, reads run per authenticated request.
pub type SharedUsers = std::sync::Arc<std::sync::RwLock<UserStore>>;

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

pub(crate) fn validate_username(username: &str) -> Result<()> {
    let valid = (3..=32).contains(&username.len())
        && username.chars().all(|ch| {
            ch.is_ascii_lowercase() || ch.is_ascii_digit() || matches!(ch, '.' | '_' | '-')
        });
    if !valid {
        return Err(Error::Message(
            "username must be 3-32 characters of a-z, 0-9, '.', '_' or '-'".into(),
        ));
    }
    Ok(())
}

fn validate_password(password: &str) -> Result<()> {
    if password.chars().count() < 8 {
        return Err(Error::Message(
            "password must be at least 8 characters".into(),
        ));
    }
    Ok(())
}

fn dummy_hash() -> &'static str {
    static HASH: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    HASH.get_or_init(|| hash_password("rustrag dummy password").unwrap_or_default())
}

/// Validate a new password and hash it. Costs ~100 ms: run it on the blocking
/// pool, outside the user-list lock.
pub(crate) fn hash_new_password(password: &str) -> Result<String> {
    validate_password(password)?;
    hash_password(password)
}

/// [`hash_new_password`] on the blocking pool.
pub(crate) async fn hash_blocking(password: String) -> Result<String> {
    tokio::task::spawn_blocking(move || hash_new_password(&password))
        .await
        .map_err(|error| Error::Message(format!("password hashing failed: {error}")))?
}

pub(crate) fn hash_password(password: &str) -> Result<String> {
    let mut salt = [0u8; SALT];
    getrandom::getrandom(&mut salt)
        .map_err(|error| Error::Message(format!("cannot read random bytes: {error}")))?;
    let key = pbkdf2(password.as_bytes(), &salt, ITERATIONS);
    Ok(format!(
        "{PREFIX}${ITERATIONS}${}${}",
        hex(&salt),
        hex(&key)
    ))
}

pub(crate) fn verify_password(password: &str, stored: &str) -> bool {
    let mut parts = stored.split('$');
    let (Some(prefix), Some(iterations), Some(salt), Some(hash), None) = (
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
    ) else {
        return false;
    };
    if prefix != PREFIX {
        return false;
    }
    let Ok(iterations) = iterations.parse::<u32>() else {
        return false;
    };
    let (Some(salt), Some(expected)) = (unhex(salt), unhex(hash)) else {
        return false;
    };
    let actual = pbkdf2(password.as_bytes(), &salt, iterations);
    constant_time_eq(&actual, &expected)
}

/// PBKDF2-HMAC-SHA256, one block (the key is 32 bytes).
fn pbkdf2(password: &[u8], salt: &[u8], iterations: u32) -> [u8; KEY] {
    let mut mac = Hmac::<Sha256>::new_from_slice(password).expect("HMAC accepts any key length");
    mac.update(salt);
    mac.update(&1u32.to_be_bytes());
    let first = mac.finalize().into_bytes();
    let mut block = [0u8; KEY];
    block.copy_from_slice(&first);
    let mut previous = block;
    for _ in 1..iterations.max(1) {
        let mut mac =
            Hmac::<Sha256>::new_from_slice(password).expect("HMAC accepts any key length");
        mac.update(&previous);
        previous.copy_from_slice(&mac.finalize().into_bytes());
        for (target, value) in block.iter_mut().zip(previous.iter()) {
            *target ^= value;
        }
    }
    block
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut difference = 0u8;
    for (a, b) in left.iter().zip(right) {
        difference |= a ^ b;
    }
    difference == 0
}

fn hex(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        text.push_str(&format!("{byte:02x}"));
    }
    text
}

fn unhex(text: &str) -> Option<Vec<u8>> {
    if text.len() % 2 != 0 {
        return None;
    }
    let mut bytes = Vec::with_capacity(text.len() / 2);
    let mut chars = text.chars();
    while let (Some(high), Some(low)) = (chars.next(), chars.next()) {
        let value = u8::from_str_radix(&format!("{high}{low}"), 16).ok()?;
        bytes.push(value);
    }
    Some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(label: &str) -> UserStore {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        UserStore::load(std::env::temp_dir().join(format!("rustrag-users-{label}-{nanos}.json")))
    }

    #[test]
    fn password_round_trip() {
        let hash = hash_password("correct horse").unwrap();
        assert!(verify_password("correct horse", &hash));
        assert!(!verify_password("wrong horse", &hash));
        assert!(!verify_password("correct horse", "garbage"));
    }

    #[test]
    fn create_verify_disable_delete() {
        let mut store = store("crud");
        store.create("alice", "secret123", Role::Admin).unwrap();
        assert_eq!(store.verify("alice", "secret123"), Some(Role::Admin));
        assert_eq!(store.verify("alice", "nope"), None);
        assert!(store.create("alice", "secret123", Role::Viewer).is_err());
        assert!(store.set_disabled("alice", true).unwrap());
        assert_eq!(store.verify("alice", "secret123"), None);
        assert!(store.delete("alice").unwrap());
        assert!(store.is_empty());
        let _ = std::fs::remove_file(store.path());
    }

    #[test]
    fn weak_inputs_are_refused() {
        let mut store = store("weak");
        assert!(store.create("ab", "secret123", Role::Viewer).is_err());
        assert!(store.create("alice", "short", Role::Viewer).is_err());
        assert!(store.create("ALICE", "secret123", Role::Viewer).is_err());
    }

    #[test]
    fn list_hides_the_hash() {
        let mut store = store("list");
        store.create("bob", "secret123", Role::Viewer).unwrap();
        let json = serde_json::to_string(&store.list()).unwrap();
        assert!(json.contains("\"bob\""));
        assert!(!json.contains("pbkdf2"));
    }

    #[test]
    fn a_change_keeps_what_another_process_wrote() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir()
            .join(format!("rustrag-users-share-{nanos}"))
            .join("users.json");
        let mut first = UserStore::load(&path);
        let mut second = UserStore::load(&path);
        first.create("alice", "secret123", Role::Admin).unwrap();
        // `second` loaded an empty file: it must not erase alice.
        second.create("bobby", "secret123", Role::Viewer).unwrap();
        let reloaded = UserStore::load(&path);
        let names: Vec<String> = reloaded
            .list()
            .into_iter()
            .map(|user| user.username)
            .collect();
        assert_eq!(names, ["alice", "bobby"]);
        assert!(second.delete("alice").unwrap());
        assert_eq!(UserStore::load(&path).list().len(), 1);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_name_from_a_hand_edited_file_is_ignored() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!("rustrag-users-name-{nanos}"));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("users.json");
        std::fs::write(
            &path,
            r#"{"users":[
                {"username":"<img src=x onerror=alert(1)>","password":"x","role":"admin","disabled":false,"created_at":0},
                {"username":"carol","password":"x","role":"viewer","disabled":false,"created_at":0}
            ]}"#,
        )
        .unwrap();
        let store = UserStore::load(&path);
        let names: Vec<String> = store.list().into_iter().map(|user| user.username).collect();
        assert_eq!(names, ["carol"]);
        let _ = std::fs::remove_dir_all(directory);
    }
}
