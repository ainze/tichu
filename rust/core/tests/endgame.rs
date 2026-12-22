//! The Endgame Solver against plain minimax, on endings of random Rounds.
use std::collections::HashSet;
use tichu_core::cards::{Cards, NO_CARD};
use tichu_core::endgame::{is_solvable, moves, Solver};
use tichu_core::engine::{Action, Game, Pending, Round};
use tichu_core::search::Rng;

fn diff(r: &Round) -> i32 {
    r.game.public.scores[0] - r.game.public.scores[1]
}

/// Every legal action, suits and all.
fn every_move(r: &Round) -> Vec<Action> {
    let (actor, _) = r.next_actor();
    let v = r.game.view(actor);
    match v.public.pending {
        Pending::Wish(_) => std::iter::once(0).chain(2..=14).map(Action::Wish).collect(),
        Pending::None => {
            let mut plays = Vec::new();
            let pass = v.legal_plays(&mut plays);
            let window = v.public.is_bomb_window_seat(actor);
            let play = |c| if window { Action::Bomb(actor, c) } else { Action::Play(c) };
            plays.into_iter().map(play).chain(pass.then_some(Action::Pass)).collect()
        }
        _ => moves(r),
    }
}

/// Points still to come, without table, pruning or merging of equal moves.
fn minimax(r: &Round, budget: &mut u32) -> Option<i32> {
    *budget = budget.checked_sub(1)?;
    let maximise = r.next_actor().0 % 2 == 0;
    let mut best: Option<i32> = None;
    for a in every_move(r) {
        let mut next = r.clone();
        let done = next.apply(a);
        let v = diff(&next) - diff(r) + if done { 0 } else { minimax(&next, budget)? };
        best = Some(best.map_or(v, |b| if maximise { b.max(v) } else { b.min(v) }));
    }
    best
}

/// Random play until two seats hold at most `cards` cards and one is on turn.
fn random_ending(rng: &mut Rng, cards: u32) -> Option<Round> {
    let mut deck: Vec<u8> = (0..56).collect();
    rng.shuffle(&mut deck);
    let hands = [0, 1, 2, 3].map(|s| deck[s * 14..s * 14 + 14].iter().fold(0, |m: Cards, c| m | 1 << c));
    let mut game = Game::at_schupfen(hands, [0, 0], 0);
    game.public.pending = Pending::None;
    game.received = [[NO_CARD; 3]; 4];
    let mut r = Round::new(game);
    loop {
        let options = moves(&r);
        if r.apply(options[rng.below(options.len())]) {
            return None;
        }
        let left: u32 = r.game.hands.iter().map(|h| h.count_ones()).sum();
        if left <= cards && is_solvable(&r.game.view(r.next_actor().0)) {
            return Some(r);
        }
    }
}

#[test]
fn values_equal_plain_minimax_and_chosen_moves_keep_them() {
    let mut rng = Rng(7);
    let (mut checked, mut seen) = (0, HashSet::new());
    while checked < 1500 {
        let Some(r) = random_ending(&mut rng, 9) else { continue };
        let Some(truth) = minimax(&r, &mut 60_000) else { continue };
        let mut solver = Solver::default();
        assert_eq!(solver.value(&r), Some(truth), "{:?}", r.game);
        // Whatever it is asked to prefer, the move must be worth the value.
        let v = r.game.view(r.next_actor().0);
        for preferred in every_move(&r) {
            let a = solver.choose(&v, preferred, &[]).unwrap();
            let mut next = r.clone();
            let done = next.apply(a);
            let rest = if done { 0 } else { minimax(&next, &mut u32::MAX.clone()).unwrap() };
            assert_eq!(diff(&next) - diff(&r) + rest, truth, "{a:?} in {:?}", r.game);
            let mut next = r.clone();
            let done = next.apply(preferred);
            let rest = if done { 0 } else { minimax(&next, &mut u32::MAX.clone()).unwrap() };
            if diff(&next) - diff(&r) + rest == truth {
                assert_eq!(a, preferred, "an exactly best preferred move is kept");
            }
        }
        seen.insert(std::mem::discriminant(&r.game.public.pending));
        checked += 1;
    }
    assert!(seen.len() >= 2, "endings with a Dragon give or a Wish among them");
}

#[test]
fn past_the_limit_there_is_no_answer() {
    let mut rng = Rng(1);
    let r = std::iter::repeat_with(|| random_ending(&mut rng, 28)).flatten()
        .find(|r| Solver::new(50).value(r).is_none())
        .expect("a hard ending");
    let mut s = Solver::new(50);
    let v = r.game.view(r.next_actor().0);
    assert_eq!(s.choose(&v, Action::Pass, &[]), None);
    assert!(s.work().0 <= 51 && s.work().1 == 0);
}
