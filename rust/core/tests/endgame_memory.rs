//! The Endgame Solver stays under its promised 50 MB on endings that hit the limit.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use tichu_core::cards::{Cards, ALL_CARDS};
use tichu_core::endgame::{Solver, LIMIT};
use tichu_core::engine::{Action, Game, Pending, Public};

struct Counting;
static NOW: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        PEAK.fetch_max(NOW.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        NOW.fetch_sub(l.size(), Relaxed);
        System.dealloc(p, l)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

#[test]
fn a_solve_past_the_limit_stays_under_50_mb() {
    let set = |cards: &[u8]| cards.iter().fold(0, |m: Cards, c| m | 1 << c);
    let a = set(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    let b = set(&[13, 15, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 54]);
    let mut public = Public::new(0, [13, 0, 0, 13], [0, 0], Pending::None);
    public.out_order.push(1);
    public.out_order.push(2);
    public.played_by[1] = ALL_CARDS & !a & !b;
    let game = Game { hands: [a, 0, 0, b], public, received: [[255; 3]; 4] };
    let mut solver = Solver::default();
    let before = NOW.load(Relaxed);
    PEAK.store(before, Relaxed);
    assert_eq!(solver.choose(&game.view(0), Action::Pass, &[]), None);
    let peak = (PEAK.load(Relaxed) - before) as f64 / 1e6;
    assert!(solver.work().0 > LIMIT && peak < 50.0, "{peak} MB");
    // Other threads of the test runner allocate too, so look at the table, not the total.
    assert_eq!(solver.work().1, 0, "a solver that gave up keeps nothing");
}
