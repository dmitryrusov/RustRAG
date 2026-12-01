//! Surname heuristics.
//!
//! A dictionary answers "is this a surname" better than any suffix table, but
//! surnames are exactly the words a general dictionary often lacks. The
//! heuristic here is shallow and conservative: a capitalised word of at
//! least four letters with a surname-like ending, minus a stop list of
//! capitalised legal terms (`Гражданский`, `Трудовой`, …).
//!
//! The keyword term is the *stem*, not the surface form: `Иванов`, `Иванова`,
//! `Ивановой` and `Ивановым` all become `surname_иванов`. Without that, the
//! morphology guesser would reduce `Иванов` to `иван` and the exact-match channel
//! would lose the name entirely.

/// Capitalised words that look like surnames but are not.
const NOT_SURNAMES: &[&str] = &[
    "гражданский",
    "гражданская",
    "гражданское",
    "гражданского",
    "трудовой",
    "трудовая",
    "трудового",
    "налоговый",
    "налоговая",
    "налогового",
    "уголовный",
    "уголовная",
    "уголовного",
    "семейный",
    "семейная",
    "семейного",
    "жилищный",
    "жилищная",
    "жилищного",
    "земельный",
    "земельная",
    "земельного",
    "бюджетный",
    "бюджетная",
    "бюджетного",
    "воздушный",
    "воздушная",
    "воздушного",
    "водный",
    "водная",
    "водного",
    "лесной",
    "лесная",
    "лесного",
    "арбитражный",
    "арбитражная",
    "арбитражного",
    "процессуальный",
    "процессуальная",
    "процессуального",
    "российский",
    "российская",
    "российской",
    "федерация",
    "федерации",
    "конституция",
    "конституции",
    "кодекс",
    "кодекса",
    "закон",
    "закона",
    "статья",
    "статьи",
    "настоящий",
    "настоящая",
    "настоящего",
    "согласно",
    "если",
    "при",
    "для",
    "правительство",
    "президент",
    "минфин",
    "минюст",
    "фнс",
    "росстандарт",
    "суд",
    "верховный",
    "конституционный",
    "москва",
    "москвы",
    "россия",
    "россии",
    "правовой",
    "правовая",
    "правового",
    "правовым",
    "правовых",
];

const SURNAME_SUFFIXES: &[&str] = &[
    "ов",
    "ев",
    "ин",
    "ын",
    "ск",
    "цк",
    "енко",
    "ук",
    "юк",
    "ич",
    "ян",
    "дзе",
    "швили",
    "ых",
    "их",
];

/// Heuristic: is this token a capitalised surname?
///
/// The check is intentionally shallow. A full dictionary would answer better,
/// but surnames are exactly the words it often lacks, so the suffix table is
/// the dependable part.
pub fn is_surname_like(word: &str) -> bool {
    let mut chars = word.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_uppercase() {
        return false;
    }
    if word.chars().count() < 4 {
        return false;
    }
    if !word.chars().all(|c| c.is_alphabetic() || c == '-') {
        return false;
    }
    let lower = word.to_lowercase().replace('ё', "е");
    if NOT_SURNAMES.contains(&lower.as_str()) {
        return false;
    }
    let key = surname_key(word);
    if key.chars().count() < 4 {
        return false;
    }
    SURNAME_SUFFIXES.iter().any(|suffix| key.ends_with(suffix))
}

/// Collapse the inflected forms of a surname to one key.
///
/// The endings cover the cases that actually occur in case files:
/// `Иванов`/`Иванова`/`Иванову`/`Ивановой`/`Ивановым`/`Ивановых` all become
/// `иванов`; `Достоевский`/`Достоевская`/`Достоевской` become `достоевск`.
pub fn surname_key(word: &str) -> String {
    let mut key = word.to_lowercase().replace('ё', "е");
    const ENDINGS: &[(&str, &str)] = &[
        ("ский", "ск"),
        ("цкий", "цк"),
        ("ская", "ск"),
        ("цкая", "цк"),
        ("ских", "ск"),
        ("цких", "цк"),
        ("ой", ""),
        ("ою", ""),
        ("ым", ""),
        ("ом", ""),
        ("ых", ""),
        ("их", ""),
        ("ова", "ов"),
        ("ева", "ев"),
        ("ина", "ин"),
        ("ына", "ын"),
        ("у", ""),
        ("ю", ""),
        ("а", ""),
        ("я", ""),
        ("е", ""),
        ("ы", ""),
        ("и", ""),
    ];
    for (ending, replacement) in ENDINGS {
        if key.ends_with(ending) {
            let keep = key.len() - ending.len();
            key.truncate(keep);
            key.push_str(replacement);
            break;
        }
    }
    key
}

/// Surname keyword terms: `surname_иванов` for `Иванов` and `Иванова`.
pub fn surname_terms(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for word in text.split(|c: char| !c.is_alphabetic() && c != '-') {
        if is_surname_like(word) {
            out.push(format!("surname_{}", surname_key(word)));
        }
    }
    out.sort();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surname_forms_collapse_to_one_key() {
        assert_eq!(surname_key("Иванов"), "иванов");
        assert_eq!(surname_key("Иванова"), "иванов");
        assert_eq!(surname_key("Ивановой"), "иванов");
        assert_eq!(surname_key("Достоевский"), "достоевск");
        assert_eq!(surname_key("Достоевская"), "достоевск");
        assert!(is_surname_like("Иванов"));
        assert!(!is_surname_like("Гражданский"));
        assert!(!is_surname_like("Минфин"));
        assert!(!is_surname_like("Ян"));
    }
}
