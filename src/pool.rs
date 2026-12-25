//! A small thread pool for data-parallel loops.
//!
//! The model's work is a long series of matrix products, each of which splits cleanly into
//! independent chunks of output rows. [`Pool::run`] hands chunk numbers to a fixed set of
//! worker threads (and to the calling thread) and returns when all are done. Workers spin
//! briefly between jobs, because matrix products arrive a few microseconds apart, and sleep
//! on a condition variable when idle.
//!
//! One job runs at a time. If a second caller (another thread, or a job that calls the pool
//! again) arrives while a job is running, it does its work serially on its own thread instead
//! of waiting or sharing the pool's counters.
//!
//! This is one of the three modules in the crate that contain `unsafe`. The job closure
//! borrows from the caller's stack, so its lifetime is erased while workers hold it; `run`
//! does not return until every worker that took the job has finished with it.
#![allow(unsafe_code)]

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

type Job = dyn Fn(usize) + Sync;

#[derive(Clone, Copy)]
struct JobPtr(*const Job);
// SAFETY: the pointee is `Sync`, and `Pool::run` keeps it alive while any worker can see it.
unsafe impl Send for JobPtr {}

struct Shared {
    /// The current job, or `None` between jobs. Workers register themselves while holding this
    /// lock, so clearing it under the lock fences off late arrivals.
    job: Mutex<Option<JobPtr>>,
    generation: AtomicUsize,
    next: AtomicUsize,
    n_chunks: AtomicUsize,
    running: AtomicUsize,
    sleepers: AtomicUsize,
    shutdown: AtomicBool,
    /// Set while a job is published; see [`Pool::run`].
    busy: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    wake: Mutex<()>,
    wake_cv: Condvar,
}

/// A fixed-size pool.
pub struct Pool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for Pool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Pool({} threads)", self.threads())
    }
}

/// Spins before the caller starts yielding while it waits for a worker to finish a chunk, and
/// before an idle worker starts yielding. Each spin is a `pause`, tens of cycles.
const CALLER_SPINS: u32 = 2_000;
const WORKER_SPINS: u32 = 4_000;
/// Rounds of `yield_now` before an idle worker sleeps on the condition variable.
const WORKER_YIELDS: u32 = 50;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Pool {
    /// A pool that runs jobs on `threads` threads in total, counting the caller.
    /// Fewer than one means one.
    pub fn new(threads: usize) -> Self {
        let shared = Arc::new(Shared {
            job: Mutex::new(None),
            generation: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            n_chunks: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            busy: AtomicBool::new(false),
            panic: Mutex::new(None),
            wake: Mutex::new(()),
            wake_cv: Condvar::new(),
        });
        let mut handles = Vec::new();
        for i in 1..threads.max(1) {
            let sh = Arc::clone(&shared);
            // If the OS refuses a thread, run with fewer rather than fail.
            if let Ok(h) = std::thread::Builder::new().name(format!("protostar-{i}")).spawn(move || worker(&sh)) {
                handles.push(h);
            }
        }
        Self { shared, handles }
    }

    /// Total threads that work on a job, including the caller.
    pub fn threads(&self) -> usize {
        self.handles.len() + 1
    }

    /// Calls `f(i)` once for every `i` in `0..n_chunks`, spread over the pool.
    ///
    /// If `f` panics on any thread, the panic is re-raised on the caller after all threads have
    /// stopped working on the job.
    ///
    /// The pool runs one job at a time. A call that finds it busy (from another thread, or from
    /// inside `f`) runs all its chunks on the calling thread.
    pub fn run(&self, n_chunks: usize, f: &(dyn Fn(usize) + Sync)) {
        if n_chunks == 0 {
            return;
        }
        if self.handles.is_empty() || n_chunks == 1 {
            (0..n_chunks).for_each(f);
            return;
        }
        let sh = &*self.shared;
        if sh.busy.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            (0..n_chunks).for_each(f);
            return;
        }
        // Released on every exit from here on, including a panic re-raised below.
        struct Release<'a>(&'a AtomicBool);
        impl Drop for Release<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _release = Release(&sh.busy);
        // SAFETY: only the lifetime is changed. The pointer is removed from `sh.job` and
        // `sh.running` has dropped to zero before this function returns, so no worker touches
        // `f` after it goes out of scope.
        let erased: *const Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), *const Job>(f) };
        sh.next.store(0, Ordering::Relaxed);
        sh.n_chunks.store(n_chunks, Ordering::Relaxed);
        *lock(&sh.job) = Some(JobPtr(erased));
        sh.generation.fetch_add(1, Ordering::SeqCst);
        if sh.sleepers.load(Ordering::SeqCst) > 0 {
            let _g = lock(&sh.wake);
            sh.wake_cv.notify_all();
        }
        let own = catch_unwind(AssertUnwindSafe(|| drain(sh, f)));
        // Fence off workers that have not started, then wait for those that have.
        *lock(&sh.job) = None;
        let mut spins = 0u32;
        while sh.running.load(Ordering::SeqCst) != 0 {
            // A worker is still inside its last chunk. Spin briefly, then give up the CPU: with
            // fewer free CPUs than threads, spinning would burn the time slice of the very
            // thread being waited for.
            if spins < CALLER_SPINS {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        let theirs = lock(&sh.panic).take();
        if let Err(p) = own {
            std::panic::resume_unwind(p);
        }
        if let Some(p) = theirs {
            std::panic::resume_unwind(p);
        }
    }

    /// Splits `data` into chunks of `chunk` elements and calls `f(index, chunk)` on each, in
    /// parallel. The last chunk may be shorter.
    pub fn for_each_chunk<T: Send>(&self, data: &mut [T], chunk: usize, f: impl Fn(usize, &mut [T]) + Sync) {
        let chunk = chunk.max(1);
        let len = data.len();
        let n = len.div_ceil(chunk);
        struct Base<T>(*mut T);
        // SAFETY: each chunk index is handed out exactly once (see `drain`), so the slices
        // built from the pointer below never overlap, and `T: Send` allows using them on
        // other threads.
        unsafe impl<T: Send> Sync for Base<T> {}
        impl<T> Base<T> {
            // A method, so that closures capture the whole `Base` (which is `Sync`) and not
            // the bare pointer inside it.
            fn at(&self, i: usize) -> *mut T {
                self.0.wrapping_add(i)
            }
        }
        let base = Base(data.as_mut_ptr());
        self.run(n, &|i| {
            // Clamped, so that the slice below is inside `data` whatever index arrives.
            let start = i.saturating_mul(chunk).min(len);
            let end = start.saturating_add(chunk).min(len);
            // SAFETY: `start <= end <= len`, so the range lies inside `data`, which is
            // exclusively borrowed for the duration of `run`. Each index reaches this closure
            // once, so no two calls receive overlapping ranges.
            let part = unsafe { std::slice::from_raw_parts_mut(base.at(start), end - start) };
            f(i, part);
        });
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _g = lock(&self.shared.wake);
            self.shared.wake_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Takes chunk numbers until none are left.
fn drain(sh: &Shared, f: &(dyn Fn(usize) + Sync)) {
    let n = sh.n_chunks.load(Ordering::Relaxed);
    loop {
        let i = sh.next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            return;
        }
        f(i);
    }
}

fn worker(sh: &Shared) {
    let mut seen = 0;
    loop {
        // Spin for a short while, then sleep.
        let mut spins = 0u32;
        loop {
            if sh.shutdown.load(Ordering::SeqCst) {
                return;
            }
            let g = sh.generation.load(Ordering::SeqCst);
            if g != seen {
                seen = g;
                break;
            }
            if spins < WORKER_SPINS {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            if spins < WORKER_SPINS + WORKER_YIELDS {
                spins += 1;
                std::thread::yield_now();
                continue;
            }
            let mut guard = lock(&sh.wake);
            sh.sleepers.fetch_add(1, Ordering::SeqCst);
            while sh.generation.load(Ordering::SeqCst) == seen && !sh.shutdown.load(Ordering::SeqCst) {
                guard = sh.wake_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            sh.sleepers.fetch_sub(1, Ordering::SeqCst);
            drop(guard);
            spins = 0;
        }
        let job = {
            let slot = lock(&sh.job);
            if slot.is_some() {
                sh.running.fetch_add(1, Ordering::SeqCst);
            }
            *slot
        };
        let Some(JobPtr(ptr)) = job else { continue };
        // SAFETY: `running` was incremented while the job was still published, so `run` is
        // waiting for us and the closure is alive until we decrement it below.
        let f: &Job = unsafe { &*ptr };
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| drain(sh, f))) {
            *lock(&sh.panic) = Some(p);
        }
        sh.running.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn every_chunk_runs_exactly_once() {
        for threads in [1, 2, 5, 8] {
            let pool = Pool::new(threads);
            for n in [0, 1, 2, 7, 100, 1000] {
                let hits: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
                pool.run(n, &|i| {
                    hits[i].fetch_add(1, Ordering::SeqCst);
                });
                assert!(hits.iter().all(|h| h.load(Ordering::SeqCst) == 1), "threads={threads} n={n}");
            }
        }
    }

    #[test]
    fn chunks_are_disjoint_and_complete() {
        let pool = Pool::new(4);
        for len in [0usize, 1, 5, 64, 1000, 4097] {
            for chunk in [1usize, 3, 64, 5000] {
                let mut v = vec![0u32; len];
                pool.for_each_chunk(&mut v, chunk, |i, part| {
                    for (k, x) in part.iter_mut().enumerate() {
                        *x = (i * chunk + k) as u32 + 1;
                    }
                });
                assert!(v.iter().enumerate().all(|(k, &x)| x == k as u32 + 1), "len={len} chunk={chunk}");
            }
        }
    }

    #[test]
    fn many_back_to_back_jobs() {
        let pool = Pool::new(6);
        let total = AtomicU64::new(0);
        for _ in 0..2000 {
            pool.run(13, &|i| {
                total.fetch_add(i as u64, Ordering::Relaxed);
            });
        }
        assert_eq!(total.load(Ordering::SeqCst), 2000 * 78);
    }

    #[test]
    fn idle_workers_wake_up_again() {
        let pool = Pool::new(3);
        std::thread::sleep(std::time::Duration::from_millis(100));
        let total = AtomicU64::new(0);
        pool.run(50, &|_| {
            total.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(total.load(Ordering::SeqCst), 50);
    }

    #[test]
    #[allow(clippy::panic)] // The panic is the point of the test.
    fn a_panicking_job_is_reported_and_the_pool_survives() {
        let pool = Pool::new(4);
        let r = catch_unwind(AssertUnwindSafe(|| {
            pool.run(100, &|i| {
                if i == 37 {
                    std::panic::panic_any("boom");
                }
            });
        }));
        assert!(r.is_err());
        let total = AtomicU64::new(0);
        pool.run(10, &|_| {
            total.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(total.load(Ordering::SeqCst), 10);
    }

    #[test]
    fn two_threads_can_share_one_pool() {
        let pool = Arc::new(Pool::new(4));
        let callers: Vec<_> = (0..4u32)
            .map(|c| {
                let pool = Arc::clone(&pool);
                std::thread::spawn(move || {
                    for round in 0..300u32 {
                        let len = 50 + (round as usize * 7 + c as usize) % 200;
                        let mut v = vec![0u32; len];
                        pool.for_each_chunk(&mut v, 3 + c as usize, |i, part| {
                            for (k, x) in part.iter_mut().enumerate() {
                                *x = (i * (3 + c as usize) + k) as u32 + c * 1000;
                            }
                        });
                        assert!(
                            v.iter().enumerate().all(|(k, &x)| x == k as u32 + c * 1000),
                            "caller {c} round {round}"
                        );
                    }
                })
            })
            .collect();
        for h in callers {
            h.join().expect("a caller finished without panicking");
        }
    }

    #[test]
    fn a_job_may_call_the_pool_again() {
        let pool = Pool::new(4);
        let mut outer = vec![0u64; 40];
        pool.for_each_chunk(&mut outer, 5, |i, part| {
            // Each outer chunk runs an inner job; the inner one runs on this thread.
            let mut inner = vec![0u64; 17];
            pool.for_each_chunk(&mut inner, 2, |j, p| {
                for (k, x) in p.iter_mut().enumerate() {
                    *x = (j * 2 + k) as u64;
                }
            });
            let sum: u64 = inner.iter().sum();
            for x in part.iter_mut() {
                *x = sum + i as u64;
            }
        });
        let sum: u64 = (0..17).sum();
        assert!(outer.iter().enumerate().all(|(k, &x)| x == sum + (k / 5) as u64));
        // The pool still works afterwards.
        let total = AtomicU64::new(0);
        pool.run(10, &|_| {
            total.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(total.load(Ordering::SeqCst), 10);
    }

    #[test]
    fn a_panic_in_a_job_releases_the_pool() {
        let pool = Pool::new(3);
        let r = catch_unwind(AssertUnwindSafe(|| pool.run(20, &|i| assert_ne!(i, 7))));
        assert!(r.is_err());
        let total = AtomicU64::new(0);
        pool.run(20, &|_| {
            total.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(total.load(Ordering::SeqCst), 20);
    }
}
