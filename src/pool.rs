//! A small thread pool for data-parallel loops.
//!
//! The model's work is a long series of matrix products, each of which splits cleanly into
//! independent chunks of output rows. [`Pool::run`] hands chunk numbers to a fixed set of
//! worker threads (and to the calling thread) and returns when all are done. Workers spin
//! briefly between jobs, because matrix products arrive a few microseconds apart, and sleep
//! on a condition variable when idle.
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
    pub fn run(&self, n_chunks: usize, f: &(dyn Fn(usize) + Sync)) {
        if n_chunks == 0 {
            return;
        }
        if self.handles.is_empty() || n_chunks == 1 {
            (0..n_chunks).for_each(f);
            return;
        }
        let sh = &*self.shared;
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
        while sh.running.load(Ordering::SeqCst) != 0 {
            std::hint::spin_loop();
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
            let start = i * chunk;
            let end = (start + chunk).min(len);
            // SAFETY: `start..end` lies inside `data`, which is exclusively borrowed for the
            // duration of `run`, and no other call receives an overlapping range.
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
            if spins < 20_000 {
                spins += 1;
                std::hint::spin_loop();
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
}
