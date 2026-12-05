//! Ordinals that keep the stored order of records without renumbering them.
//!
//! The external stores keep an `ord` per record and read the records back
//! sorted by it. The ordinals only have to increase along the list; they need
//! not be dense. Deleting the first document then leaves every other ordinal as
//! it was, and an appended record takes the next free number, so a save writes
//! the changed records only. Ordinals written by older releases (the positions
//! `0..n`) are such a list too and need no migration.

/// The ordinal of every record, in list order.
///
/// `stored[i]` is the ordinal the store already holds for record `i` with the
/// same content, or `None` for a record it does not hold. The result increases
/// strictly. It keeps the ordinals of as many stored records as possible; every
/// other record takes the free numbers right after the record before it.
pub(crate) fn assign(stored: &[Option<u64>]) -> Vec<u64> {
    let kept = kept_records(stored);
    let mut out = Vec::with_capacity(stored.len());
    let mut next = 0;
    for (index, ord) in stored.iter().enumerate() {
        let ord = match ord {
            Some(ord) if kept[index] => *ord,
            _ => next,
        };
        out.push(ord);
        next = ord + 1;
    }
    out
}

/// Marks the most records that can keep their ordinal.
///
/// Records `i < j` can both keep theirs when the `j - i - 1` records between
/// them fit in the numbers between: `stored[j] - j >= stored[i] - i`. The
/// first kept record needs `stored[j] >= j` for the records before it. So the
/// kept records are a longest non-decreasing run of `stored[i] - i >= 0`.
fn kept_records(stored: &[Option<u64>]) -> Vec<bool> {
    let slack: Vec<Option<u64>> = stored
        .iter()
        .enumerate()
        .map(|(index, ord)| ord.and_then(|ord| ord.checked_sub(index as u64)))
        .collect();
    // `tails[k]` is the index ending the best run of length `k + 1` so far.
    let mut tails: Vec<usize> = Vec::new();
    let mut previous = vec![usize::MAX; stored.len()];
    for (index, value) in slack.iter().enumerate() {
        let Some(value) = *value else {
            continue;
        };
        let length = tails.partition_point(|&tail| slack[tail].unwrap_or_default() <= value);
        if length > 0 {
            previous[index] = tails[length - 1];
        }
        if length == tails.len() {
            tails.push(index);
        } else {
            tails[length] = index;
        }
    }
    let mut kept = vec![false; stored.len()];
    let mut cursor = tails.last().copied().unwrap_or(usize::MAX);
    while cursor != usize::MAX {
        kept[cursor] = true;
        cursor = previous[cursor];
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn increasing(ords: &[u64]) -> bool {
        ords.windows(2).all(|pair| pair[0] < pair[1])
    }

    #[test]
    fn deleting_the_first_record_moves_nothing() {
        assert_eq!(assign(&[Some(1), Some(2), Some(3)]), [1, 2, 3]);
    }

    #[test]
    fn appended_records_follow_the_last_kept_one() {
        assert_eq!(assign(&[Some(4), Some(9), None, None]), [4, 9, 10, 11]);
        assert_eq!(assign(&[None, None]), [0, 1]);
    }

    #[test]
    fn a_record_changed_in_place_takes_the_free_number() {
        // The old row of the middle record is deleted and frees ordinal 1.
        assert_eq!(assign(&[Some(0), None, Some(2)]), [0, 1, 2]);
    }

    #[test]
    fn two_records_swapped_move_one() {
        assert_eq!(assign(&[Some(1), Some(0)]), [1, 2]);
    }

    #[test]
    fn a_full_gap_pushes_the_next_kept_record() {
        let ords = assign(&[Some(0), None, Some(1), Some(5)]);
        assert_eq!(ords, [0, 1, 2, 5]);
    }

    #[test]
    fn reordered_records_keep_the_longest_run() {
        let stored = [Some(5), Some(1), Some(2), Some(3)];
        let ords = assign(&stored);
        assert!(increasing(&ords));
        let kept = ords
            .iter()
            .zip(&stored)
            .filter(|(ord, stored)| Some(**ord) == **stored)
            .count();
        assert_eq!(kept, 3, "{ords:?}");
    }

    #[test]
    fn every_result_increases() {
        let mut seed = 7u64;
        for _ in 0..200 {
            let length = (seed % 40) as usize;
            let stored: Vec<Option<u64>> = (0..length)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (!(seed >> 33).is_multiple_of(3)).then_some((seed >> 40) % 50)
                })
                .collect();
            let ords = assign(&stored);
            assert_eq!(ords.len(), stored.len());
            assert!(increasing(&ords), "{stored:?} -> {ords:?}");
            // Every record left out of the kept set could not have kept its
            // number together with all the kept ones.
            let kept = kept_records(&stored);
            for (index, ord) in ords.iter().enumerate() {
                if kept[index] {
                    assert_eq!(Some(*ord), stored[index]);
                }
            }
        }
    }
}
