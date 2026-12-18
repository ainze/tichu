//! The 14-byte action format and state checksum input, shared with the retired
//! Python engine's `rust/parity/trace.py` (tag `pre-phase-6`): how the frozen
//! fixtures name a move and compare a position.
use crate::cards::*;
use crate::engine::*;

pub const KINDS: [Kind; 8] = [
    Kind::Single, Kind::Pair, Kind::Triple, Kind::FullHouse,
    Kind::PairStep, Kind::Straight, Kind::FourBomb, Kind::StraightFlush,
];

pub fn combo_bytes(c: &Combo, bomb: bool) -> [u8; 14] {
    let mut b = [0; 14];
    b[..5].copy_from_slice(&[c.kind as u8, c.rank, c.len, c.aux, bomb as u8]);
    b[6..].copy_from_slice(&c.cards.to_le_bytes());
    b
}

pub fn plain(kind: u8, a: [u8; 3]) -> [u8; 14] {
    let mut b = [0; 14];
    b[..4].copy_from_slice(&[kind, a[0], a[1], a[2]]);
    b
}

pub fn decode(b: &[u8], seat: u8) -> Action {
    match b[0] {
        8 => Action::Pass,
        9 => Action::Wish(b[1]),
        10 => Action::Dragon(b[1]),
        11 => Action::Schupfen([b[1], b[2], b[3]]),
        k => {
            let cards = u64::from_le_bytes(b[6..14].try_into().unwrap());
            let c = Combo { kind: KINDS[k as usize], rank: b[1], len: b[2], aux: b[3], cards };
            if b[4] == 1 { Action::Bomb(seat, c) } else { Action::Play(c) }
        }
    }
}

pub fn state_bytes(g: &Game) -> Vec<u8> {
    let (p, t, h) = (&g.public, &g.public.trick, &g.public.history);
    let mut v: Vec<i64> = vec![p.current as i64];
    v.extend(p.hand_sizes.map(i64::from));
    v.extend(p.scores.map(i64::from));
    v.extend([t.leader.map_or(-1, i64::from), t.passes as i64, t.points as i64, p.wish as i64]);
    v.extend(match p.pending {
        Pending::None => [0, 0, 0],
        Pending::Schupfen(s) => [1, s.iter().filter(|s| s[0] != NO_CARD).count() as i64, 0],
        Pending::Dragon { winner, points } => [2, winner as i64, points as i64],
        Pending::Wish(s) => [3, s as i64, 0],
    });
    v.extend(p.round_points.map(i64::from));
    let order = p.out_order.get();
    v.extend((0..4).map(|i| order.get(i).map_or(-1, |s| *s as i64)));
    v.extend([p.tichu as i64, p.grand as i64]);
    v.extend(p.played_by.iter().chain(&g.hands).map(|c| *c as i64));
    v.extend(g.received.iter().flatten().map(|c| *c as i64));
    v.extend(h.declined_ctx.iter().flatten().map(|x| *x as i64));
    v.extend(h.declined_counts.iter().flatten().map(|x| *x as i64));
    for rows in [&h.declined_lengths, &h.lead_summary, &h.pass_stats] {
        v.extend(rows.iter().flatten().map(|x| *x as i64));
    }
    for row in [&h.declined_stake, &h.declined_bomb, &h.lead_high_single] {
        v.extend(row.map(i64::from));
    }
    v.extend(h.card_play_order.map(i64::from));
    v.push(h.plays_so_far as i64);
    v.extend(h.wish_void.iter().chain(&h.wish_soft).map(|x| *x as i64));
    let mut out: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    out.extend(t.top.map_or([255; 14], |c| combo_bytes(&c, false)));
    out
}


/// Any Action in the 14-byte format.
pub fn encode(a: &Action) -> [u8; 14] {
    match *a {
        Action::Pass => plain(8, [0; 3]),
        Action::Wish(r) => plain(9, [r, 0, 0]),
        Action::Dragon(t) => plain(10, [t, 0, 0]),
        Action::Schupfen(c) => plain(11, c),
        Action::Play(c) => combo_bytes(&c, false),
        Action::Bomb(_, c) => combo_bytes(&c, true),
    }
}
