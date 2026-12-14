//! The Easy bot: a port of `tichu_ml.rule_agent`. Also answers when a net fails.

use crate::cards::*;
use crate::engine::{Action, Pending, View};

/// None when there is no legal move.
pub fn act(v: &View) -> Option<Action> {
    let p = v.public;
    match p.pending {
        Pending::Schupfen(_) => {
            let mut hand: Vec<u8> = iter(v.hand).collect();
            hand.sort_by_key(|c| low_key(*c));
            let cards = hand.get(..3)?;
            return Some(Action::Schupfen([cards[0], cards[1], cards[2]]));
        }
        Pending::Dragon { winner, .. } => {
            // To the opponent with the fewest cards.
            let to = [(winner + 1) % 4, (winner + 3) % 4];
            return to.into_iter().min_by_key(|s| p.hand_sizes[*s as usize]).map(Action::Dragon);
        }
        Pending::Wish(_) => return Some(Action::Wish(0)),
        Pending::None => {}
    }
    let mut plays = Vec::new();
    let pass = v.legal_plays(&mut plays);
    let cheapest = |plays: &[Combo]| plays.iter().copied().min_by_key(|c| (cost(c), *c));
    let window = p.is_bomb_window_seat(v.seat);
    if pass {
        plays.retain(|c| !c.is_bomb());
        return Some(cheapest(&plays).map_or(Action::Pass, Action::Play));
    }
    cheapest(&plays).map(|c| if window { Action::Bomb(v.seat, c) } else { Action::Play(c) })
}

/// Twice a card's height, specials where they fit.
fn low_key(card: u8) -> u8 {
    match card {
        MAHJONG => 2,
        DOG => 3,
        PHOENIX => 29,
        DRAGON => 30,
        c => 2 * rank_of(c),
    }
}

/// Simple combinations first, then low ones; bombs last.
fn cost(c: &Combo) -> (u8, u8) {
    let kind = match c.kind {
        Kind::Single => 0,
        Kind::Pair => 1,
        Kind::Straight | Kind::PairStep => 2,
        Kind::Triple => 3,
        Kind::FullHouse => 4,
        _ => 100,
    };
    (kind, if c.is_single(DOG) { 3 } else { c.rank })
}
