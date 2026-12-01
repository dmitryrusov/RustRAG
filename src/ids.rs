//! Content identifiers, byte-compatible with the reference implementation.
//!
//! `compute_mdhash_id(content, prefix)` is the identity of every document,
//! chunk, entity and relation in the reference implementation. Reproducing it exactly is what makes
//! a migration possible: the same text must produce the same id, or a migrated
//! store and a freshly ingested one describe the same object twice.
//!
//! # Algorithm (must not change)
//!
//! ```text
//! single argument:  md5(utf8(content)).hexdigest()
//! several arguments: md5(utf8("<len>:<arg>" for each)).hexdigest()
//! id:               prefix + that hex digest
//! ```
//!
//! `len` is the number of **code points**, not bytes — `str(arg)` in Python and
//! `chars().count()` here agree. The multi-argument form is length-prefixed so
//! that `("abc", "x")` and `("ab", "cx")` cannot collide; the single-argument
//! form deliberately keeps the older delimitless behaviour so document ids stay
//! stable across upgrades.
//!
//! # Prefixes
//!
//! the reference implementation uses four: [`PREFIX_DOC`], [`PREFIX_CHUNK`], [`PREFIX_ENTITY`],
//! [`PREFIX_RELATION`]. They are part of the stored id, so they are constants
//! rather than call-site literals.

use md5::{Digest, Md5};

/// Document id prefix (`doc-`).
pub const PREFIX_DOC: &str = "doc-";
/// Chunk id prefix (`chunk-`).
pub const PREFIX_CHUNK: &str = "chunk-";
/// Entity id prefix (`ent-`).
pub const PREFIX_ENTITY: &str = "ent-";
/// Relation id prefix (`rel-`).
pub const PREFIX_RELATION: &str = "rel-";

/// Lowercase hex MD5 of `bytes`.
pub fn md5_hex(bytes: &[u8]) -> String {
    let digest = Md5::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Python's `compute_args_hash` for string arguments.
///
/// One argument (or none) hashes the concatenation of the arguments; two or more
/// use the length-prefixed encoding.
pub fn args_hash<S: AsRef<str>>(args: &[S]) -> String {
    let mut input = String::new();
    if args.len() <= 1 {
        for arg in args {
            input.push_str(arg.as_ref());
        }
    } else {
        for arg in args {
            let arg = arg.as_ref();
            use std::fmt::Write;
            let _ = write!(input, "{}:{}", arg.chars().count(), arg);
        }
    }
    md5_hex(input.as_bytes())
}

/// Python's `compute_mdhash_id(content, prefix)`.
pub fn content_id(content: &str, prefix: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + 32);
    out.push_str(prefix);
    out.push_str(&args_hash(&[content]));
    out
}

/// Id of a document (`doc-`).
pub fn document_id(content: &str) -> String {
    content_id(content, PREFIX_DOC)
}

/// Id of a chunk (`chunk-`).
pub fn chunk_id(content: &str) -> String {
    content_id(content, PREFIX_CHUNK)
}

/// Id of an entity (`ent-`).
pub fn entity_id(name: &str) -> String {
    content_id(name, PREFIX_ENTITY)
}

/// Id of a relation (`rel-`), from the source and target names already joined.
///
/// Callers that want the direction-independent id try both `src+tgt` and
/// `tgt+src`, exactly as the Python implementation does.
pub fn relation_id(src_tgt: &str) -> String {
    content_id(src_tgt, PREFIX_RELATION)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_vectors_match_python_hashlib() {
        // hashlib.md5(b"hello").hexdigest()
        assert_eq!(md5_hex(b"hello"), "5d41402abc4b2a76b9719d911017c592");
        assert_eq!(md5_hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
        // hashlib.md5("привет".encode("utf-8")).hexdigest()
        assert_eq!(
            md5_hex("привет".as_bytes()),
            "608333adc72f545078ede3aad71bfe74"
        );
    }

    #[test]
    fn single_argument_hash_is_plain_md5() {
        assert_eq!(args_hash(&["hello"]), md5_hex(b"hello"));
        assert_eq!(args_hash::<&str>(&[]), md5_hex(b""));
    }

    #[test]
    fn multi_argument_is_length_prefixed() {
        let joined = args_hash(&["abc", "x"]);
        let other = args_hash(&["ab", "cx"]);
        assert_ne!(
            joined, other,
            "length prefix must defeat boundary collisions"
        );
        assert_eq!(joined, md5_hex(b"3:abc1:x"));
        assert_eq!(joined, "801e9806abaeca2d17ceb9d291f7b77a");
    }

    #[test]
    fn ids_carry_their_prefix() {
        assert!(document_id("text").starts_with(PREFIX_DOC));
        assert!(chunk_id("text").starts_with(PREFIX_CHUNK));
        assert!(entity_id("Москва").starts_with(PREFIX_ENTITY));
        assert!(relation_id("a b").starts_with(PREFIX_RELATION));
        assert_eq!(document_id("x").len(), PREFIX_DOC.len() + 32);
    }

    #[test]
    fn length_is_counted_in_code_points() {
        // "ёж" is 2 code points but 4 UTF-8 bytes; the prefix must say 2.
        let hashed = args_hash(&["ёж", "x"]);
        assert_eq!(hashed, md5_hex("2:ёж1:x".as_bytes()));
        assert_eq!(hashed, "95cfc3fc2f04bb4301da799eb1dc8500");
    }
}
