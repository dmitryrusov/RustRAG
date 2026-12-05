//! Keeps long synchronous work off the async workers.
//!
//! The server runs on a multi-thread runtime, but chunking a large document,
//! unpacking a DOCX, writing a workspace generation or a retrieval that makes
//! database round trips each take longer than a request should wait. A worker
//! that runs one of them stops serving every other task queued on it, `/health`
//! included.

use tokio::runtime::{Handle, RuntimeFlavor};

/// Run `work` so the other tasks of the runtime keep running meanwhile.
///
/// On a multi-thread runtime the worker hands its queue to another thread for
/// the duration (`block_in_place`), so `work` may borrow from the caller, which
/// `spawn_blocking` does not allow. On a current-thread runtime, or outside a
/// runtime, there is no other thread to give the queue to and `work` runs in
/// place.
pub(crate) fn off_worker<T>(work: impl FnOnce() -> T) -> T {
    match Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(work)
        }
        _ => work(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::*;

    /// A task keeps running while another one blocks its worker thread.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn other_tasks_run_while_work_blocks_the_worker() {
        let done = Arc::new(AtomicBool::new(false));
        let ticks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let ticker = tokio::spawn({
            let done = done.clone();
            let ticks = ticks.clone();
            async move {
                while !done.load(Ordering::Relaxed) {
                    ticks.fetch_add(1, Ordering::Relaxed);
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            }
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        let before = ticks.load(Ordering::Relaxed);
        let started = Instant::now();
        off_worker(|| std::thread::sleep(Duration::from_millis(300)));
        assert!(started.elapsed() >= Duration::from_millis(300));
        let during = ticks.load(Ordering::Relaxed) - before;
        done.store(true, Ordering::Relaxed);
        ticker.await.unwrap();
        assert!(during >= 10, "the ticker ran {during} times in 300 ms");
    }

    #[tokio::test]
    async fn a_current_thread_runtime_runs_the_work_in_place() {
        let mut value = 0;
        off_worker(|| value += 1);
        assert_eq!(value, 1);
    }

    #[test]
    fn it_runs_without_a_runtime() {
        assert_eq!(off_worker(|| 7), 7);
    }
}
