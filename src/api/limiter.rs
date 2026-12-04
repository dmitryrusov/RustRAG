//! Limit of login attempts.
//!
//! Every attempt takes a token from the bucket of its username and from the
//! bucket of its client address, and gives it back when the login succeeds, so
//! only failures are limited and a burst of parallel guesses is bounded by the
//! capacity, not by how fast the hash can be computed.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Number of tracked keys above which idle buckets are dropped.
const MAX_KEYS: usize = 10_000;

struct Bucket {
    tokens: f64,
    updated: Instant,
}

/// Token buckets by key.
pub(crate) struct AttemptLimiter {
    capacity: f64,
    refill_per_second: f64,
    buckets: Mutex<HashMap<String, Bucket>>,
}

impl AttemptLimiter {
    /// `capacity` attempts at once, one more every `refill`.
    pub(crate) fn new(capacity: u32, refill: Duration) -> Self {
        Self {
            capacity: f64::from(capacity),
            refill_per_second: 1.0 / refill.as_secs_f64().max(0.001),
            buckets: Mutex::new(HashMap::new()),
        }
    }

    /// Take one token from each key, or report how long to wait.
    ///
    /// Nothing is taken when any key is empty.
    pub(crate) fn acquire(&self, keys: &[String], now: Instant) -> Result<(), Duration> {
        let mut buckets = self
            .buckets
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if buckets.len() > MAX_KEYS {
            let (capacity, rate) = (self.capacity, self.refill_per_second);
            buckets.retain(|_, bucket| {
                let elapsed = now.saturating_duration_since(bucket.updated).as_secs_f64();
                bucket.tokens + elapsed * rate < capacity
            });
        }
        let mut wait = Duration::ZERO;
        for key in keys {
            let tokens = match buckets.get(key) {
                Some(bucket) => {
                    let elapsed = now.saturating_duration_since(bucket.updated).as_secs_f64();
                    (bucket.tokens + elapsed * self.refill_per_second).min(self.capacity)
                }
                None => self.capacity,
            };
            if tokens < 1.0 {
                let seconds = (1.0 - tokens) / self.refill_per_second;
                wait = wait.max(Duration::from_secs_f64(seconds));
            }
        }
        if !wait.is_zero() {
            return Err(wait);
        }
        for key in keys {
            let bucket = buckets.entry(key.clone()).or_insert(Bucket {
                tokens: self.capacity,
                updated: now,
            });
            let elapsed = now.saturating_duration_since(bucket.updated).as_secs_f64();
            bucket.tokens =
                (bucket.tokens + elapsed * self.refill_per_second).min(self.capacity) - 1.0;
            bucket.updated = now;
        }
        Ok(())
    }

    /// Give back the tokens of a successful attempt.
    pub(crate) fn refund(&self, keys: &[String]) {
        let mut buckets = self
            .buckets
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        for key in keys {
            if let Some(bucket) = buckets.get_mut(key) {
                bucket.tokens = (bucket.tokens + 1.0).min(self.capacity);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    #[test]
    fn failures_are_limited_and_refill_over_time() {
        let limiter = AttemptLimiter::new(3, Duration::from_secs(10));
        let start = Instant::now();
        let alice = keys(&["user:alice"]);
        for _ in 0..3 {
            assert!(limiter.acquire(&alice, start).is_ok());
        }
        let wait = limiter.acquire(&alice, start).unwrap_err();
        assert!(
            wait > Duration::from_secs(9) && wait <= Duration::from_secs(10),
            "{wait:?}"
        );
        // Another user is not affected.
        assert!(limiter.acquire(&keys(&["user:bob"]), start).is_ok());
        // One token comes back after the refill time.
        assert!(limiter
            .acquire(&alice, start + Duration::from_secs(10))
            .is_ok());
        assert!(limiter
            .acquire(&alice, start + Duration::from_secs(10))
            .is_err());
    }

    #[test]
    fn a_success_gives_the_token_back() {
        let limiter = AttemptLimiter::new(1, Duration::from_secs(60));
        let start = Instant::now();
        let key = keys(&["user:alice"]);
        assert!(limiter.acquire(&key, start).is_ok());
        limiter.refund(&key);
        assert!(limiter.acquire(&key, start).is_ok());
        assert!(limiter.acquire(&key, start).is_err());
    }

    #[test]
    fn a_refused_attempt_takes_nothing_from_the_other_keys() {
        let limiter = AttemptLimiter::new(1, Duration::from_secs(60));
        let start = Instant::now();
        assert!(limiter.acquire(&keys(&["ip:1"]), start).is_ok());
        assert!(limiter.acquire(&keys(&["user:a", "ip:1"]), start).is_err());
        assert!(limiter.acquire(&keys(&["user:a"]), start).is_ok());
    }

    #[test]
    fn idle_buckets_are_dropped_when_there_are_too_many() {
        let limiter = AttemptLimiter::new(2, Duration::from_secs(1));
        let start = Instant::now();
        for index in 0..=MAX_KEYS {
            limiter.acquire(&[format!("user:{index}")], start).unwrap();
        }
        limiter
            .acquire(&keys(&["user:new"]), start + Duration::from_secs(5))
            .unwrap();
        assert!(limiter.buckets.lock().unwrap().len() < 10);
    }
}
