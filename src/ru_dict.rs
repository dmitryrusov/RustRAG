//! On-disk lemma dictionary: format, reader and importers.
//!
//! # Sources
//!
//! [`DictBuilder::import_opencorpora`] reads the OpenCorpora
//! `dict.opcorpora.xml` dump (optionally gzip-compressed) and follows the
//! `<links>` graph so that finite verbs, participles, gerunds, short
//! adjectives and superlatives resolve to their base lemma: `представляет` →
//! `представлять`, `изображающую` → `изображать`, `ёжист` → `ёжистый`. Without
//! that pass the dump's lemma for a finite verb is its first person singular,
//! which is not what callers mean by a lemma.
//!
//! [`DictBuilder::import_conllu`] reads Universal Dependencies CoNLL-U files
//! (a file or a directory tree). UD already stores a lemma per token, so this
//! importer makes the same dictionary format usable for any language, and it
//! can be merged with the OpenCorpora import in one build.
//!
//! # Format `.lrdict` v1
//!
//! Little-endian, all offsets absolute in the file:
//!
//! ```text
//! header   magic "LRD1" | entries u32 | lemmas u32 | blocks u32 | arena_len u32
//! offsets  (lemmas + 1) x u32          — start of each lemma in the arena
//! arena    UTF-8 lemma strings
//! index    blocks x { first_len u16, first bytes, data_off u32, count u16 }
//! data     blocks x { shared u8, suffix_len u8, suffix, lemma_id u32, pos u8 }
//! ```
//!
//! Entries are sorted by the **UTF-8 bytes** of the normalized form and packed
//! front-coded inside blocks of [`BLOCK_ENTRIES`]. A lookup binary-searches the
//! block index (comparing the query with each block's first form) and then
//! decodes at most one block linearly. That keeps a multi-million-form
//! dictionary compact with a handful of comparisons per query, and needs no
//! memory map (which would require `unsafe`).
//!
//! Front coding shares **bytes**, not characters: two forms can share a partial
//! byte prefix (`а` = `D0 B0`, `б` = `D0 B1` share `D0`), so the
//! decoder concatenates bytes and validates UTF-8 once, never by character
//! count.
//!
//! # Why not a real FST
//!
//! A finite-state transducer would be smaller, but the crates that implement one
//! are not available in the offline build environment, and the block index is
//! simple enough to audit. The format is versioned so a future FST writer can
//! replace it without touching callers.

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::Path;

use quick_xml::events::Event;

use crate::error::{Error, Result};
use crate::ru_lemma::Pos;

/// Magic bytes of a `.lrdict` file.
pub const MAGIC: &[u8; 4] = b"LRD1";
/// Format version.
pub const VERSION: u32 = 1;
/// Entries per front-coded block.
pub const BLOCK_ENTRIES: usize = 64;

/// One dictionary entry being built.
#[derive(Clone, Debug)]
pub struct Entry {
    /// Surface form (normalized on build).
    pub form: String,
    /// Lemma (normalized on build).
    pub lemma: String,
    /// Part of speech.
    pub pos: Pos,
}

/// Collects entries and serializes them into the `.lrdict` format.
pub struct DictBuilder {
    entries: Vec<Entry>,
    /// `(form, lemma) -> count`; orders homonyms by corpus frequency.
    frequencies: HashMap<(String, String), u64>,
}

impl DictBuilder {
    /// Start from an empty builder.
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            frequencies: HashMap::new(),
        }
    }

    /// Add one entry. Duplicates are dropped at [`DictBuilder::build`] time.
    pub fn push(&mut self, entry: Entry) {
        self.entries.push(entry);
    }

    /// Number of collected entries before de-duplication.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when nothing was collected.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Parse a frequency TSV: `form<TAB>lemma<TAB>count`; `#` starts a comment.
    ///
    /// The count is only a tie-breaker for homonyms: when one surface form
    /// maps to several lemmas, [`DictBuilder::build`] stores the most frequent
    /// reading first, so `Франции` prefers `франция` over the chemical
    /// `франций`. Absent pairs rank as 0 and keep their source order.
    pub fn import_frequencies(&mut self, text: &str) -> Result<usize> {
        let mut added = 0usize;
        for (line_no, line) in text.lines().enumerate() {
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut cols = line.split('\t');
            let form = cols.next().unwrap_or("").trim();
            let lemma = cols.next().unwrap_or("").trim();
            let count = cols.next().unwrap_or("").trim();
            let Ok(count) = count.parse::<u64>() else {
                return Err(Error::Message(format!(
                    "frequencies line {}: expected form<TAB>lemma<TAB>count",
                    line_no + 1
                )));
            };
            if form.is_empty() || lemma.is_empty() {
                continue;
            }
            self.frequencies
                .insert((normalize_form(form), normalize_form(lemma)), count);
            added += 1;
        }
        Ok(added)
    }

    /// Read a frequency TSV from disk (plain or `.gz`).
    pub fn import_frequencies_file(&mut self, path: &Path) -> Result<usize> {
        let data = fs::read(path)?;
        let text = if data.starts_with(&[0x1f, 0x8b]) {
            let mut decoded = String::new();
            flate2::read::MultiGzDecoder::new(&data[..]).read_to_string(&mut decoded)?;
            decoded
        } else {
            String::from_utf8(data)
                .map_err(|error| Error::Message(format!("frequencies are not UTF-8: {error}")))?
        };
        self.import_frequencies(&text)
    }

    /// Parse a TSV stream: `form<TAB>lemma<TAB>POS`; `#` starts a comment.
    ///
    /// Extra columns are ignored, so a paradigm dump can be fed directly once
    /// its first three columns are ordered this way.
    pub fn import_tsv(&mut self, text: &str) -> Result<usize> {
        let mut added = 0usize;
        for (line_no, line) in text.lines().enumerate() {
            let line = line.trim_end_matches(['\r', '\n']);
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut cols = line.split('\t');
            let form = cols.next().unwrap_or("").trim();
            let lemma = cols.next().unwrap_or("").trim();
            let pos = cols.next().unwrap_or("").trim();
            if form.is_empty() || lemma.is_empty() {
                return Err(Error::Message(format!(
                    "tsv line {}: expected form<TAB>lemma<TAB>POS",
                    line_no + 1
                )));
            }
            self.push(Entry {
                form: form.to_string(),
                lemma: lemma.to_string(),
                pos: Pos::from_tag(pos),
            });
            added += 1;
        }
        Ok(added)
    }

    /// Parse an OpenCorpora `dict.opcorpora.xml` dump (plain or `.gz`).
    ///
    /// The dump is streamed with quick-xml, so a 400 MB file never has to fit in
    /// memory. `dict.opcorpora.xml` stores each word form under a *lexeme*
    /// whose head is not the linguistic lemma for verbs and participles
    /// (`представляю`, not `представлять`), so the `<links>` graph at the end
    /// of the file is applied before the entries are pushed: reverse
    /// `INFN-VERB`/`INFN-PRTF`/`INFN-GRND` links, `ADJF-ADJS`/`ADJF-COMP`,
    /// `PRTF-PRTS`, superlative adjectives and the surname gender/plural links.
    /// Homonymous lexemes that are not linked stay separate.
    pub fn import_opencorpora(&mut self, path: &Path) -> Result<usize> {
        let mut reader = quick_xml::Reader::from_reader(open_xml(path)?);
        reader.trim_text(false);
        let mut parser = OpenCorporaParser::default();
        let mut buf = Vec::new();
        loop {
            match reader.read_event_into(&mut buf).map_err(xml_error)? {
                Event::Start(start) => parser.start(&start, false)?,
                Event::Empty(start) => parser.start(&start, true)?,
                Event::Text(text) => {
                    if parser.type_id.is_some() {
                        let value = text.unescape().map_err(xml_error)?;
                        parser.text(&value);
                    }
                }
                Event::End(end) => parser.end(end.name().as_ref()),
                Event::Eof => break,
                _ => {}
            }
            buf.clear();
        }

        let lemmas = parser.finish();
        let mut index: HashMap<u32, usize> = HashMap::with_capacity(lemmas.len());
        for (position, lemma) in lemmas.iter().enumerate() {
            index.insert(lemma.id, position);
        }
        let mut canonical: HashMap<u32, u32> = HashMap::new();
        for (from, to, kind) in &parser.links {
            let Some(name) = parser.link_types.get(kind) else {
                continue;
            };
            if CANONICAL_LINKS.contains(&name.as_str()) {
                canonical.insert(*to, *from);
            }
        }

        let mut added = 0usize;
        for lemma in &lemmas {
            let (head, pos) = resolve_head(lemma.id, &canonical, &index, &lemmas);
            if head.is_empty() {
                continue;
            }
            self.push(Entry {
                form: head.clone(),
                lemma: head.clone(),
                pos,
            });
            for form in lemma.forms.split('\n').filter(|form| !form.is_empty()) {
                self.push(Entry {
                    form: form.to_string(),
                    lemma: head.clone(),
                    pos,
                });
                added += 1;
            }
        }
        Ok(added)
    }

    /// Parse Universal Dependencies CoNLL-U files (a file or a directory tree).
    ///
    /// UD carries a gold lemma for every token, so the same `.lrdict` format
    /// works for any language and can be merged with the OpenCorpora import in
    /// one build. Multi-word tokens (`1-2`) and empty nodes (`5.1`) are skipped;
    /// punctuation and symbols are skipped because the tokenizer never asks for
    /// them. A directory is read in sorted order, which keeps the output stable.
    pub fn import_conllu(&mut self, path: &Path) -> Result<usize> {
        let mut files = Vec::new();
        collect_conllu(path, &mut files)?;
        if files.is_empty() {
            return Err(Error::Message(format!(
                "no .conllu files under {}",
                path.display()
            )));
        }
        files.sort();
        let mut added = 0usize;
        for file in files {
            let text = fs::read_to_string(&file)?;
            for line in text.lines() {
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let mut cols = line.split('\t');
                let id = cols.next().unwrap_or("");
                if id.is_empty() || id.contains('-') || id.contains('.') {
                    continue;
                }
                let form = cols.next().unwrap_or("");
                let lemma = cols.next().unwrap_or("");
                let upos = cols.next().unwrap_or("");
                if form.is_empty() || lemma.is_empty() || form == "_" || lemma == "_" {
                    continue;
                }
                let pos = Pos::from_upos(upos);
                if pos == Pos::Unknown {
                    continue;
                }
                self.push(Entry {
                    form: form.to_string(),
                    lemma: lemma.to_string(),
                    pos,
                });
                added += 1;
            }
        }
        Ok(added)
    }

    /// Serialize the dictionary.
    ///
    /// Duplicate `(form, lemma, pos)` triples are dropped; when one form maps to
    /// several lemmas all of them are kept, because homonymy is real
    /// (`стали` → `стать` / `сталь`).
    pub fn build(&mut self) -> Result<Vec<u8>> {
        if self.entries.is_empty() {
            return Err(Error::Message("dictionary has no entries".into()));
        }

        let mut seen: HashMap<(String, String, u8), ()> = HashMap::new();
        let mut unique: Vec<(String, String, Pos)> = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            let form = normalize_form(&entry.form);
            let lemma = normalize_form(&entry.lemma);
            if form.is_empty() || lemma.is_empty() {
                continue;
            }
            let key = (form.clone(), lemma.clone(), entry.pos as u8);
            if seen.insert(key, ()).is_none() {
                unique.push((form, lemma, entry.pos));
            }
        }
        if unique.is_empty() {
            return Err(Error::Message("dictionary has no usable entries".into()));
        }

        // Rank homonyms by corpus frequency before assigning ids. The sort is
        // stable, so equal-frequency pairs keep the source (lexeme) order.
        let mut ranked: Vec<(u64, String, String, Pos)> = unique
            .into_iter()
            .map(|(form, lemma, pos)| {
                let frequency = self
                    .frequencies
                    .get(&(form.clone(), lemma.clone()))
                    .copied()
                    .unwrap_or(0);
                (frequency, form, lemma, pos)
            })
            .collect();
        ranked.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));

        let mut lemma_ids: HashMap<String, u32> = HashMap::new();
        let mut lemma_list: Vec<String> = Vec::new();
        let mut records: Vec<(String, u32, Pos)> = Vec::with_capacity(ranked.len());
        for (_, form, lemma, pos) in ranked {
            let id = *lemma_ids.entry(lemma.clone()).or_insert_with(|| {
                let id = lemma_list.len() as u32;
                lemma_list.push(lemma);
                id
            });
            records.push((form, id, pos));
        }

        records.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

        let mut arena: Vec<u8> = Vec::new();
        let mut offsets: Vec<u32> = Vec::with_capacity(lemma_list.len() + 1);
        for lemma in &lemma_list {
            offsets.push(arena.len() as u32);
            arena.extend_from_slice(lemma.as_bytes());
        }
        offsets.push(arena.len() as u32);

        let block_count = records.len().div_ceil(BLOCK_ENTRIES);
        let mut index: Vec<(String, u32, u16)> = Vec::with_capacity(block_count);
        let mut data: Vec<u8> = Vec::with_capacity(records.len() * 14);

        for chunk in records.chunks(BLOCK_ENTRIES) {
            index.push((chunk[0].0.clone(), data.len() as u32, chunk.len() as u16));
            let mut previous = String::new();
            for (form, lemma_id, pos) in chunk {
                let shared = common_prefix(previous.as_bytes(), form.as_bytes()).min(255);
                let suffix = &form.as_bytes()[shared..];
                let suffix_len = u8::try_from(suffix.len())
                    .map_err(|_| Error::Message(format!("form too long for format v1: {form}")))?;
                data.push(shared as u8);
                data.push(suffix_len);
                data.extend_from_slice(suffix);
                data.extend_from_slice(&lemma_id.to_le_bytes());
                data.push(*pos as u8);
                previous = form.clone();
            }
        }

        let mut out = Vec::with_capacity(
            24 + offsets.len() * 4 + arena.len() + index.len() * 16 + data.len(),
        );
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(records.len() as u32).to_le_bytes());
        out.extend_from_slice(&(lemma_list.len() as u32).to_le_bytes());
        out.extend_from_slice(&(block_count as u32).to_le_bytes());
        out.extend_from_slice(&(arena.len() as u32).to_le_bytes());
        for offset in &offsets {
            out.extend_from_slice(&offset.to_le_bytes());
        }
        out.extend_from_slice(&arena);
        for (first, data_off, count) in &index {
            let bytes = first.as_bytes();
            let len = u16::try_from(bytes.len())
                .map_err(|_| Error::Message("block key too long".into()))?;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(bytes);
            out.extend_from_slice(&data_off.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
        }
        out.extend_from_slice(&data);
        Ok(out)
    }
}

impl Default for DictBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Reverse link names whose `to` lexeme is the inflected surface of the `from`
/// head: `представляю` (VERB) → `представлять` (INFN), `изображающий` (PRTF)
/// → `изображать` (INFN), `ёжист` (ADJS) → `ёжистый` (ADJF).
const CANONICAL_LINKS: &[&str] = &[
    "ADJF-ADJS",
    "ADJF-COMP",
    "INFN-VERB",
    "INFN-PRTF",
    "INFN-GRND",
    "PRTF-PRTS",
    "SURN_MASC-SURN_FEMN",
    "SURN_MASC-SURN_PLUR",
    "ADJF-SUPR_ejsh",
    "ADJF_eish-SUPR_nai_eish",
    "ADJF-SUPR_ajsh",
    "ADJF_aish-SUPR_nai_aish",
    "ADJF-SUPR_suppl",
    "ADJF-SUPR_nai",
    "ADJF-SUPR_slng",
];

/// One `<lemma>` element before the link graph is applied.
#[derive(Default)]
struct RawLemma {
    id: u32,
    text: String,
    pos: Pos,
    /// All `<f>` forms joined with `\n`; forms never contain a newline.
    forms: String,
}

/// Streaming OpenCorpora `dict.opcorpora.xml` state.
#[derive(Default)]
struct OpenCorporaParser {
    lemmas: Vec<RawLemma>,
    current: Option<RawLemma>,
    /// Inside the `<l>` head, where the first `<g>` is the POS.
    in_head: bool,
    link_types: HashMap<u32, String>,
    links: Vec<(u32, u32, u32)>,
    type_id: Option<u32>,
}

impl OpenCorporaParser {
    fn start(&mut self, start: &quick_xml::events::BytesStart<'_>, empty: bool) -> Result<()> {
        match start.name().as_ref() {
            b"lemma" => {
                let id = attribute(start, "id")?
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(0);
                let lemma = RawLemma {
                    id,
                    ..RawLemma::default()
                };
                if empty {
                    self.lemmas.push(lemma);
                } else {
                    self.current = Some(lemma);
                }
            }
            b"l" => {
                if let Some(current) = self.current.as_mut() {
                    if let Some(text) = attribute(start, "t")? {
                        current.text = text;
                    }
                    self.in_head = !empty;
                }
            }
            b"g" if self.in_head => {
                if let Some(current) = self.current.as_mut() {
                    if current.pos == Pos::Unknown {
                        if let Some(value) = attribute(start, "v")? {
                            current.pos = Pos::from_tag(&value);
                        }
                    }
                }
            }
            b"f" => {
                if let Some(current) = self.current.as_mut() {
                    if let Some(text) = attribute(start, "t")? {
                        if !text.is_empty() {
                            if !current.forms.is_empty() {
                                current.forms.push('\n');
                            }
                            current.forms.push_str(&text);
                        }
                    }
                }
            }
            b"link" => {
                let from = attribute(start, "from")?.and_then(|value| value.parse().ok());
                let to = attribute(start, "to")?.and_then(|value| value.parse().ok());
                let kind = attribute(start, "type")?.and_then(|value| value.parse().ok());
                if let (Some(from), Some(to), Some(kind)) = (from, to, kind) {
                    self.links.push((from, to, kind));
                }
            }
            b"type" => {
                self.type_id = attribute(start, "id")?.and_then(|value| value.parse().ok());
            }
            _ => {}
        }
        Ok(())
    }

    fn text(&mut self, text: &str) {
        if let Some(id) = self.type_id {
            self.link_types.insert(id, text.trim().to_string());
        }
    }

    fn end(&mut self, name: &[u8]) {
        match name {
            b"l" => self.in_head = false,
            b"lemma" => {
                if let Some(lemma) = self.current.take() {
                    self.lemmas.push(lemma);
                }
            }
            b"type" => self.type_id = None,
            _ => {}
        }
    }

    fn finish(&mut self) -> Vec<RawLemma> {
        std::mem::take(&mut self.lemmas)
    }
}

/// Follow reverse links to the lexical head, with a cycle guard.
fn resolve_head(
    id: u32,
    canonical: &HashMap<u32, u32>,
    index: &HashMap<u32, usize>,
    lemmas: &[RawLemma],
) -> (String, Pos) {
    let mut current = id;
    let mut seen = Vec::with_capacity(4);
    while !seen.contains(&current) {
        seen.push(current);
        match canonical.get(&current) {
            Some(next) if *next != current && index.contains_key(next) => current = *next,
            _ => break,
        }
        if seen.len() >= 8 {
            break;
        }
    }
    index
        .get(&current)
        .map(|&position| (lemmas[position].text.clone(), lemmas[position].pos))
        .unwrap_or_else(|| (String::new(), Pos::Unknown))
}

fn attribute(start: &quick_xml::events::BytesStart<'_>, name: &str) -> Result<Option<String>> {
    for attr in start.attributes().with_checks(false) {
        let attr = attr.map_err(xml_error)?;
        if attr.key.as_ref() == name.as_bytes() {
            return attr
                .unescape_value()
                .map(|value| Some(value.into_owned()))
                .map_err(xml_error);
        }
    }
    Ok(None)
}

fn xml_error(error: impl std::fmt::Display) -> Error {
    Error::Message(format!("opencorpora xml: {error}"))
}

fn open_xml(path: &Path) -> Result<Box<dyn std::io::BufRead>> {
    let file = fs::File::open(path)?;
    let gzip = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gz"));
    if gzip {
        Ok(Box::new(std::io::BufReader::new(
            flate2::read::MultiGzDecoder::new(file),
        )))
    } else {
        Ok(Box::new(std::io::BufReader::new(file)))
    }
}

fn collect_conllu(path: &Path, out: &mut Vec<std::path::PathBuf>) -> Result<()> {
    if fs::metadata(path)?.is_dir() {
        for entry in fs::read_dir(path)? {
            let child = entry?.path();
            if child.is_dir() {
                collect_conllu(&child, out)?;
            } else if child.extension().and_then(|extension| extension.to_str()) == Some("conllu") {
                out.push(child);
            }
        }
    } else {
        out.push(path.to_path_buf());
    }
    Ok(())
}

/// Normalize a form or lemma for storage: NFC, lowercase, `ё`→`е`, punctuation
/// stripped, whitespace collapsed.
pub fn normalize_form(text: &str) -> String {
    crate::normalize::Normalizer {
        fold_yo: true,
        strip_invisible: true,
        nbsp_to_space: true,
        collapse_spaces: true,
    }
    .key(text)
}

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let mut i = 0;
    while i < a.len() && i < b.len() && a[i] == b[i] {
        i += 1;
    }
    i
}

/// A loaded dictionary.
pub struct LemmaDb {
    data: Vec<u8>,
    offsets: Vec<u32>,
    index: Vec<BlockRef>,
    data_start: usize,
    arena_start: usize,
    count: usize,
}

struct BlockRef {
    first: String,
    offset: usize,
    count: usize,
}

impl LemmaDb {
    /// Read and validate a `.lrdict` file.
    ///
    /// A gzip-compressed dictionary (`.lrdict.gz`, detected by the gzip magic
    /// bytes) is decompressed transparently, which is how the compiled
    /// dictionary ships as a compressed asset without bloating git.
    pub fn open(path: &Path) -> Result<Self> {
        let data = fs::read(path)?;
        if data.starts_with(&[0x1f, 0x8b]) {
            let mut decoded = Vec::new();
            flate2::read::MultiGzDecoder::new(&data[..]).read_to_end(&mut decoded)?;
            Self::from_bytes(decoded)
        } else {
            Self::from_bytes(data)
        }
    }

    /// Parse a dictionary held in memory.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self> {
        if data.len() < 24 || &data[0..4] != MAGIC {
            return Err(Error::Message("not a .lrdict file (bad magic)".into()));
        }
        let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
        if version != VERSION {
            return Err(Error::Message(format!(
                "unsupported .lrdict version {version} (expected {VERSION})"
            )));
        }
        let count = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let lemma_count = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        let block_count = u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
        let arena_len = u32::from_le_bytes(data[20..24].try_into().unwrap()) as usize;

        let mut cursor = 24usize;
        let mut offsets = Vec::with_capacity(lemma_count + 1);
        for _ in 0..=lemma_count {
            let bytes = data
                .get(cursor..cursor + 4)
                .ok_or_else(|| Error::Message("truncated lemma offsets".into()))?;
            offsets.push(u32::from_le_bytes(bytes.try_into().unwrap()));
            cursor += 4;
        }
        let arena_start = cursor;
        cursor = cursor
            .checked_add(arena_len)
            .filter(|end| *end <= data.len())
            .ok_or_else(|| Error::Message("truncated lemma arena".into()))?;

        let mut index = Vec::with_capacity(block_count);
        for _ in 0..block_count {
            let len_bytes = data
                .get(cursor..cursor + 2)
                .ok_or_else(|| Error::Message("truncated block index".into()))?;
            let len = u16::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
            cursor += 2;
            let first = data
                .get(cursor..cursor + len)
                .ok_or_else(|| Error::Message("truncated block key".into()))?;
            let first = String::from_utf8(first.to_vec())
                .map_err(|_| Error::Message("block key is not UTF-8".into()))?;
            cursor += len;
            let offset = u32::from_le_bytes(
                data.get(cursor..cursor + 4)
                    .ok_or_else(|| Error::Message("truncated block offset".into()))?
                    .try_into()
                    .unwrap(),
            ) as usize;
            cursor += 4;
            let count = u16::from_le_bytes(
                data.get(cursor..cursor + 2)
                    .ok_or_else(|| Error::Message("truncated block count".into()))?
                    .try_into()
                    .unwrap(),
            ) as usize;
            cursor += 2;
            index.push(BlockRef {
                first,
                offset,
                count,
            });
        }

        Ok(Self {
            data,
            offsets,
            index,
            data_start: cursor,
            arena_start,
            count,
        })
    }

    /// Number of entries.
    pub fn entries(&self) -> usize {
        self.count
    }

    /// Number of distinct lemmas.
    pub fn lemmas(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// All lemmas of `word`, in stored order.
    pub fn lookup(&self, word: &str) -> Vec<(String, Pos)> {
        let key = normalize_form(word);
        if key.is_empty() {
            return Vec::new();
        }
        let Some(block) = self.find_block(&key) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let mut previous = String::new();
        let mut offset = block.offset;
        for _ in 0..block.count {
            let Some((form, lemma_id, pos, next)) = self.decode(offset, &previous) else {
                break;
            };
            match form.as_str().cmp(key.as_str()) {
                std::cmp::Ordering::Equal => out.push((self.lemma_at(lemma_id), pos)),
                std::cmp::Ordering::Greater => break,
                std::cmp::Ordering::Less => {}
            }
            previous = form;
            offset = next;
        }
        out
    }

    fn find_block(&self, key: &str) -> Option<&BlockRef> {
        let mut lo = 0usize;
        let mut hi = self.index.len();
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.index[mid].first.as_str() <= key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let pos = lo.checked_sub(1)?;
        Some(&self.index[pos])
    }

    fn decode(&self, offset: usize, previous: &str) -> Option<(String, u32, Pos, usize)> {
        let base = self.data_start + offset;
        let shared = *self.data.get(base)? as usize;
        let suffix_len = *self.data.get(base + 1)? as usize;
        let suffix = self.data.get(base + 2..base + 2 + suffix_len)?;
        let lemma_at = base + 2 + suffix_len;
        let lemma_id = u32::from_le_bytes(self.data.get(lemma_at..lemma_at + 4)?.try_into().ok()?);
        let pos = Pos::from_u8(*self.data.get(lemma_at + 4)?);

        let previous = previous.as_bytes();
        if shared > previous.len() {
            return None;
        }
        let mut bytes = previous[..shared].to_vec();
        bytes.extend_from_slice(suffix);
        let form = String::from_utf8(bytes).ok()?;
        Some((form, lemma_id, pos, offset + 2 + suffix_len + 5))
    }

    fn lemma_at(&self, id: u32) -> String {
        let id = id as usize;
        let (Some(&start), Some(&end)) = (self.offsets.get(id), self.offsets.get(id + 1)) else {
            return String::new();
        };
        let from = self.arena_start + start as usize;
        let to = self.arena_start + end as usize;
        self.data
            .get(from..to)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> DictBuilder {
        let mut builder = DictBuilder::new();
        builder
            .import_tsv(
                "москва\tмосква\tNOUN\nмосквы\tмосква\tNOUN\nмоскве\tмосква\tNOUN\n\
                 документ\tдокумент\tNOUN\nдокумента\tдокумент\tNOUN\n\
                 документы\tдокумент\tNOUN\nстали\tстать\tVERB\nстали\tсталь\tNOUN\n",
            )
            .unwrap();
        builder
    }

    #[test]
    fn roundtrip_preserves_entries_and_homonyms() {
        let bytes = sample().build().unwrap();
        let db = LemmaDb::from_bytes(bytes).unwrap();
        assert_eq!(db.entries(), 8);
        assert_eq!(db.lemmas(), 4);

        let moscow = db.lookup("Москвы");
        assert_eq!(moscow.len(), 1);
        assert_eq!(moscow[0].0, "москва");
        assert_eq!(moscow[0].1, Pos::Noun);

        let stali = db.lookup("стали");
        assert_eq!(stali.len(), 2, "homonymy must survive: {stali:?}");
        let lemmas: Vec<&str> = stali.iter().map(|(l, _)| l.as_str()).collect();
        assert!(lemmas.contains(&"стать"));
        assert!(lemmas.contains(&"сталь"));

        assert!(db.lookup("неизвестное").is_empty());
    }

    #[test]
    fn yo_is_folded_on_both_sides() {
        let mut builder = DictBuilder::new();
        builder
            .import_tsv("ёлка\tёлка\tNOUN\nелки\tёлка\tNOUN\n")
            .unwrap();
        let db = LemmaDb::from_bytes(builder.build().unwrap()).unwrap();
        assert_eq!(db.lookup("ЁЛКИ")[0].0, "елка");
        assert_eq!(db.lookup("елка")[0].0, "елка");
    }

    #[test]
    fn shared_byte_prefix_survives_decoding() {
        // `а` = D0 B0, `б` = D0 B1: the pair shares one byte, which is not a
        // character boundary. Front coding must still round-trip.
        let mut builder = DictBuilder::new();
        builder
            .import_tsv("аб\tаб\tNOUN\nба\tба\tNOUN\nав\tав\tNOUN\n")
            .unwrap();
        let db = LemmaDb::from_bytes(builder.build().unwrap()).unwrap();
        assert_eq!(db.lookup("аб")[0].0, "аб");
        assert_eq!(db.lookup("ба")[0].0, "ба");
        assert_eq!(db.lookup("ав")[0].0, "ав");
    }

    #[test]
    fn rejects_foreign_files() {
        assert!(LemmaDb::from_bytes(b"nope".to_vec()).is_err());
    }

    #[test]
    fn many_entries_span_multiple_blocks() {
        let mut builder = DictBuilder::new();
        let mut lines = String::new();
        for i in 0..500 {
            lines.push_str(&format!("слово{i:04}\tслово{i:04}\tNOUN\n"));
        }
        builder.import_tsv(&lines).unwrap();
        let db = LemmaDb::from_bytes(builder.build().unwrap()).unwrap();
        assert_eq!(db.entries(), 500);
        assert_eq!(db.lookup("слово0499")[0].0, "слово0499");
        assert_eq!(db.lookup("слово0000")[0].0, "слово0000");
    }

    fn temp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("rustrag-dict-{}-{name}", std::process::id()))
    }

    const OPEN_CORPORA_FIXTURE: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<dictionary>
<lemmata>
<lemma id="1"><l t="представляю"><g v="VERB"/></l><f t="представляю"/><f t="представляет"/></lemma>
<lemma id="2"><l t="представлять"><g v="INFN"/></l><f t="представлять"/></lemma>
<lemma id="3"><l t="изображающий"><g v="PRTF"/></l><f t="изображающего"/><f t="изображающий"/></lemma>
<lemma id="4"><l t="изображать"><g v="INFN"/></l><f t="изображать"/></lemma>
<lemma id="5"><l t="ёжист"><g v="ADJS"/></l><f t="ёжист"/><f t="ёжиста"/></lemma>
<lemma id="6"><l t="ёжистый"><g v="ADJF"/></l><f t="ёжистый"/><f t="ёжистого"/></lemma>
</lemmata>
<link_types>
<type id="3">INFN-VERB</type>
<type id="4">INFN-PRTF</type>
<type id="1">ADJF-ADJS</type>
</link_types>
<links>
<link id="1" from="2" to="1" type="3"/>
<link id="2" from="4" to="3" type="4"/>
<link id="3" from="6" to="5" type="1"/>
</links>
</dictionary>
"#;

    #[test]
    fn opencorpora_links_resolve_inflected_forms_to_the_base_lemma() {
        let path = temp_path("links.xml");
        std::fs::write(&path, OPEN_CORPORA_FIXTURE).unwrap();
        let mut builder = DictBuilder::new();
        builder.import_opencorpora(&path).unwrap();
        std::fs::remove_file(&path).ok();

        let db = LemmaDb::from_bytes(builder.build().unwrap()).unwrap();
        let verb = db.lookup("представляет");
        assert_eq!(verb[0].0, "представлять", "{verb:?}");
        assert_eq!(verb[0].1, Pos::Infinitive);

        let participle = db.lookup("изображающего");
        assert_eq!(participle[0].0, "изображать", "{participle:?}");

        // `ё` is folded on both sides, so the stored lemma is `ежистый`.
        let short = db.lookup("ёжиста");
        assert_eq!(short[0].0, "ежистый", "{short:?}");
        assert_eq!(short[0].1, Pos::Adjective);
    }

    #[test]
    fn conllu_import_keeps_gold_lemmas_and_skips_punctuation() {
        let path = temp_path("sample.conllu");
        std::fs::write(
            &path,
            "# sent_id = 1\n\
             1\tдокументами\tдокумент\tNOUN\t_\t_\t_\t_\t_\t_\n\
             2-3\tпо-прежнему\t_\t_\t_\t_\t_\t_\t_\t_\n\
             4\tработает\tработать\tVERB\t_\t_\t_\t_\t_\t_\n\
             5\t.\t.\tPUNCT\t_\t_\t_\t_\t_\t_\n",
        )
        .unwrap();
        let mut builder = DictBuilder::new();
        let added = builder.import_conllu(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(added, 2);

        let db = LemmaDb::from_bytes(builder.build().unwrap()).unwrap();
        assert_eq!(db.lookup("документами")[0].0, "документ");
        assert_eq!(db.lookup("работает")[0].0, "работать");
    }

    #[test]
    fn gzip_dictionary_opens_transparently() {
        use std::io::Write;

        let bytes = sample().build().unwrap();
        let path = temp_path("sample.lrdict.gz");
        let file = std::fs::File::create(&path).unwrap();
        let mut encoder = flate2::write::GzEncoder::new(file, flate2::Compression::fast());
        encoder.write_all(&bytes).unwrap();
        encoder.finish().unwrap();

        let db = LemmaDb::open(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(db.entries(), 8);
        assert_eq!(db.lookup("Москвы")[0].0, "москва");
    }
}
