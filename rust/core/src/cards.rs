//! Cards, hands and combinations.
//!
//! A card is its slot: suit * 13 + (rank - 2) for the 52 natural cards (suits Jade,
//! Sword, Pagoda, Star), then Mahjong 52, Dog 53, Phoenix 54, Dragon 55. These are
//! also the card ids on the wire. A set of cards is a bit per slot.

pub type Cards = u64;

pub const MAHJONG: u8 = 52;
pub const DOG: u8 = 53;
pub const PHOENIX: u8 = 54;
pub const DRAGON: u8 = 55;
pub const NO_CARD: u8 = 255;
pub const ALL_CARDS: Cards = (1 << 56) - 1;
const PHOENIX_BIT: Cards = 1 << PHOENIX;
const MAHJONG_BIT: Cards = 1 << MAHJONG;
const SUITS: Cards = 1 | 1 << 13 | 1 << 26 | 1 << 39;
/// Every natural card that has a next rank in its suit.
const BELOW_ACE: Cards = ((1 << 52) - 1) & !(SUITS << 12);

/// The natural cards of `rank` (2..=14) in `hand`.
#[inline]
pub fn of_rank(hand: Cards, rank: u8) -> Cards {
    hand & (SUITS << (rank - 2))
}

#[inline]
pub fn rank_of(card: u8) -> u8 {
    card % 13 + 2
}

pub fn iter(mut cards: Cards) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        (cards != 0).then(|| {
            let c = cards.trailing_zeros() as u8;
            cards &= cards - 1;
            c
        })
    })
}

/// Card points: 5 -> 5, 10 and K -> 10, Dragon 25, Phoenix -25.
pub fn points(cards: Cards) -> i32 {
    let n = |r| of_rank(cards, r).count_ones() as i32;
    let has = |c: u8| (cards >> c & 1) as i32;
    5 * n(5) + 10 * (n(10) + n(13)) + 25 * (has(DRAGON) - has(PHOENIX))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
#[repr(u8)]
pub enum Kind {
    Single,
    Pair,
    Triple,
    FullHouse,
    PairStep,
    Straight,
    FourBomb,
    StraightFlush,
}

/// `rank` is the lowest rank (the triple's for a full house). A Single stores twice
/// its rank, so the Phoenix's halves fit: Mahjong 2, Phoenix led 3, Phoenix on a
/// single of rank r 2r + 1, Dragon 50, and the Dog 0, which compares with nothing.
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub struct Combo {
    pub kind: Kind,
    pub rank: u8,
    /// Pairs in a pair step, cards in a straight or straight flush, else 0.
    pub len: u8,
    /// Full house: the pair's rank. Straight: the rank the Phoenix stands for (0 =
    /// none). Single: 1 for a Phoenix played onto another single.
    pub aux: u8,
    pub cards: Cards,
}

impl Combo {
    pub fn single(card: u8) -> Self {
        let rank = match card {
            MAHJONG => 2,
            DOG => 0,
            PHOENIX => 3,
            DRAGON => 50,
            c => 2 * rank_of(c),
        };
        Combo { kind: Kind::Single, rank, len: 0, aux: 0, cards: 1 << card }
    }
    pub fn phoenix_on(top: &Combo) -> Self {
        Combo { kind: Kind::Single, rank: top.rank + 1, len: 0, aux: 1, cards: PHOENIX_BIT }
    }
    pub fn is_bomb(&self) -> bool {
        self.kind >= Kind::FourBomb
    }
    pub fn is_single(&self, card: u8) -> bool {
        self.kind == Kind::Single && self.cards == 1 << card
    }
    pub fn has_phoenix(&self) -> bool {
        self.cards & PHOENIX_BIT != 0
    }
    /// Whether it holds a natural card of the wished rank.
    pub fn fulfils(&self, wish: u8) -> bool {
        of_rank(self.cards, wish) != 0
    }
    /// 0 = no Phoenix, 1 = in the triple, 2 = in the pair of this full house.
    pub fn full_house_phoenix(&self) -> u8 {
        match (self.has_phoenix(), of_rank(self.cards, self.rank).count_ones()) {
            (false, _) => 0,
            (true, 2) => 1,
            _ => 2,
        }
    }
    /// Which pair of this pair step holds the Phoenix.
    pub fn step_phoenix(&self) -> Option<u8> {
        self.has_phoenix().then(|| {
            (0..self.len)
                .find(|i| of_rank(self.cards, self.rank + i).count_ones() == 1)
                .unwrap_or(0)
        })
    }

    pub fn beats(&self, top: &Combo) -> bool {
        if self.kind == top.kind {
            return match self.kind {
                Kind::Single => self.rank != 0 && top.rank != 0 && self.rank > top.rank,
                Kind::PairStep | Kind::Straight => self.len == top.len && self.rank > top.rank,
                Kind::StraightFlush => (self.len, self.rank) > (top.len, top.rank),
                _ => self.rank > top.rank,
            };
        }
        match self.kind {
            Kind::StraightFlush => true,
            Kind::FourBomb => top.kind != Kind::StraightFlush,
            _ => false,
        }
    }
}

/// Bombs in `hand`: four of a kind plus every straight flush of 5 or more.
pub fn bomb_count(hand: Cards) -> u32 {
    // A rank is complete when all four suits hold it.
    let four = hand & (hand >> 13) & (hand >> 26) & (hand >> 39) & 0x1fff;
    let mut n = four.count_ones();
    for s in 0..4 {
        let suit = (hand >> (13 * s)) & 0x1fff;
        // Starts of runs of at least 5, then 6, ...: each is one bomb.
        let mut runs = suit & (suit >> 1) & (suit >> 2) & (suit >> 3) & (suit >> 4);
        let mut len = 5;
        while runs != 0 {
            n += runs.count_ones();
            runs &= suit >> len;
            len += 1;
        }
    }
    n
}

/// Same-suit neighbours in `hand`.
pub fn flush_edges(hand: Cards) -> u32 {
    (hand & BELOW_ACE & (hand >> 1)).count_ones()
}

/// What spending `cards` costs a hand, as (bombs broken, suit neighbours broken):
/// the tie-break between the ways to play one Intent.
pub fn resolution_cost(hand: Cards, cards: Cards) -> (u32, u32) {
    let after = hand & !cards;
    (bomb_count(hand) - bomb_count(after), flush_edges(hand) - flush_edges(after))
}

/// The cards of `hand` that are part of a straight flush of 5 or more.
fn flush_cards(hand: Cards) -> Cards {
    let mut out = 0;
    for shift in [0, 13, 26, 39] {
        let suit = (hand >> shift) & 0x1fff;
        for run in (0..9).map(|start| 0x1fu64 << start) {
            if suit & run == run {
                out |= run << shift;
            }
        }
    }
    out
}

/// What the rules see of playing `c` from `hand`: the combination, and of the cards
/// left the number per rank and those in a straight flush. Plays with equal outcomes
/// differ only in suits that no longer matter to the hand.
pub fn outcome(hand: Cards, c: &Combo) -> (Kind, [u8; 3], u64, Cards) {
    let rest = hand & !c.cards;
    let counts = (2..=14).fold(rest >> 52, |k, r| k << 3 | of_rank(rest, r).count_ones() as u64);
    (c.kind, [c.rank, c.len, c.aux], counts, flush_cards(rest))
}

pub fn bombs(hand: Cards, out: &mut Vec<Combo>) {
    if bomb_count(hand) == 0 {
        return;
    }
    for rank in 2..=14 {
        let cards = of_rank(hand, rank);
        if cards.count_ones() == 4 {
            out.push(Combo { kind: Kind::FourBomb, rank, len: 0, aux: 0, cards });
        }
    }
    for suit in 0..4u8 {
        let held = (hand >> (13 * suit)) & 0x1fff;
        for start in 0..9u8 {
            for len in 5..=13 - start {
                let run = ((1u64 << len) - 1) << start;
                if held & run != run {
                    break;
                }
                let cards = run << (13 * suit);
                out.push(Combo { kind: Kind::StraightFlush, rank: start + 2, len, aux: 0, cards });
            }
        }
    }
}

/// A few card sets (the pairs of one rank are at most 6).
#[derive(Clone, Copy, Default)]
struct Sets {
    n: usize,
    set: [Cards; 10],
}

impl Sets {
    fn push(&mut self, c: Cards) {
        self.set[self.n] = c;
        self.n += 1;
    }
    fn get(&self) -> &[Cards] {
        &self.set[..self.n]
    }
}

/// Natural pairs among the cards of one rank.
fn pairs_of(cards: Cards) -> Sets {
    let mut out = Sets::default();
    for a in iter(cards) {
        for b in iter(cards & !((2u64 << a) - 1)) {
            out.push(1 << a | 1 << b);
        }
    }
    out
}

/// Each natural card of one rank with the Phoenix.
fn phoenix_pairs_of(cards: Cards) -> Sets {
    let mut out = Sets::default();
    for a in iter(cards) {
        out.push(1 << a | PHOENIX_BIT);
    }
    out
}

fn triples_of(cards: Cards, phoenix: bool) -> Sets {
    let mut out = Sets::default();
    match cards.count_ones() {
        3 => out.push(cards),
        4 => iter(cards).for_each(|a| out.push(cards & !(1 << a))),
        _ => {}
    }
    if phoenix {
        pairs_of(cards).get().iter().for_each(|p| out.push(p | PHOENIX_BIT));
    }
    out
}

/// Every way to take one set from each list.
fn product(lists: &[Sets], taken: Cards, f: &mut dyn FnMut(Cards)) {
    match lists.split_first() {
        None => f(taken),
        Some((first, rest)) => first.get().iter().for_each(|s| product(rest, taken | s, f)),
    }
}

/// Every combination in `hand`, or with a `top` only those of its type and length,
/// plus all bombs.
pub fn combos(hand: Cards, top: Option<&Combo>, out: &mut Vec<Combo>) {
    let want = |k: Kind| top.is_none_or(|t| t.kind == k);
    let want_len = |len: u8| top.is_none_or(|t| t.len == len);
    let phoenix = hand & PHOENIX_BIT != 0;
    let mahjong = hand & MAHJONG_BIT != 0;
    if want(Kind::Single) {
        out.extend(iter(hand).map(Combo::single));
    }
    let add = |out: &mut Vec<Combo>, kind, rank, len, aux, cards| {
        out.push(Combo { kind, rank, len, aux, cards })
    };
    let mut pairs = [Sets::default(); 15];
    let mut phoenix_pairs = [Sets::default(); 15];
    if want(Kind::Pair) || want(Kind::FullHouse) || want(Kind::PairStep) {
        for rank in 2..=14u8 {
            let cards = of_rank(hand, rank);
            pairs[rank as usize] = pairs_of(cards);
            if phoenix {
                phoenix_pairs[rank as usize] = phoenix_pairs_of(cards);
            }
        }
    }
    if want(Kind::Pair) {
        for rank in 2..=14u8 {
            for set in [&pairs[rank as usize], &phoenix_pairs[rank as usize]] {
                set.get().iter().for_each(|c| add(out, Kind::Pair, rank, 0, 0, *c));
            }
        }
    }
    if want(Kind::Triple) || want(Kind::FullHouse) {
        for rank in 2..=14u8 {
            for t in triples_of(of_rank(hand, rank), phoenix).get() {
                if want(Kind::Triple) {
                    add(out, Kind::Triple, rank, 0, 0, *t);
                }
                if !want(Kind::FullHouse) {
                    continue;
                }
                for other in (2..=14u8).filter(|o| *o != rank) {
                    for p in pairs[other as usize].get() {
                        add(out, Kind::FullHouse, rank, 0, other, t | p);
                    }
                    if t & PHOENIX_BIT == 0 {
                        for p in phoenix_pairs[other as usize].get() {
                            add(out, Kind::FullHouse, rank, 0, other, t | p);
                        }
                    }
                }
            }
        }
    }
    if want(Kind::PairStep) {
        for start in 2..=13u8 {
            for len in 2..=15 - start {
                let ranks = start as usize..(start + len) as usize;
                let missing = ranks.clone().filter(|r| pairs[*r].n == 0).count();
                if missing > phoenix as usize {
                    break;
                }
                if !want_len(len) {
                    continue;
                }
                let mut lists = [Sets::default(); 13];
                let lists = &mut lists[..len as usize];
                lists.copy_from_slice(&pairs[ranks.clone()]);
                let mut found = |c| add(out, Kind::PairStep, start, len, 0, c);
                if missing == 0 {
                    product(lists, 0, &mut found);
                }
                // The Phoenix in one of the pairs: the missing one if there is one.
                for (i, r) in ranks.enumerate() {
                    if phoenix_pairs[r].n == 0 || missing == 1 && pairs[r].n != 0 {
                        continue;
                    }
                    let natural = std::mem::replace(&mut lists[i], phoenix_pairs[r]);
                    product(lists, 0, &mut found);
                    lists[i] = natural;
                }
            }
        }
    }
    if want(Kind::Straight) {
        let mut cards_at = [Sets::default(); 15];
        for rank in 2..=14u8 {
            iter(of_rank(hand, rank)).for_each(|c| cards_at[rank as usize].push(1 << c));
        }
        if mahjong {
            cards_at[1].push(MAHJONG_BIT);
        }
        let mut only_phoenix = Sets::default();
        only_phoenix.push(PHOENIX_BIT);
        for start in if mahjong { 1 } else { 2 }..=10u8 {
            for len in 5..=15 - start {
                let ranks = start as usize..(start + len) as usize;
                let missing = ranks.clone().filter(|r| cards_at[*r].n == 0).count();
                if missing > phoenix as usize {
                    break;
                }
                if !want_len(len) {
                    continue;
                }
                let mut lists = [Sets::default(); 14];
                let lists = &mut lists[..len as usize];
                lists.copy_from_slice(&cards_at[ranks.clone()]);
                if missing == 0 {
                    product(lists, 0, &mut |c| {
                        // One suit is a bomb, not a straight.
                        if !(0..4).any(|s| c & !(0x1fffu64 << (13 * s)) == 0) {
                            add(out, Kind::Straight, start, len, 0, c);
                        }
                    });
                }
                if !phoenix {
                    continue;
                }
                for (i, r) in ranks.enumerate() {
                    if r == 1 || missing == 1 && cards_at[r].n != 0 {
                        continue;
                    }
                    let natural = std::mem::replace(&mut lists[i], only_phoenix);
                    product(lists, 0, &mut |c| add(out, Kind::Straight, start, len, r as u8, c));
                    lists[i] = natural;
                }
            }
        }
    }
    bombs(hand, out);
}

/// The plays a hand has on `top` (None = it leads) under `wish` (0 = none).
/// Returns whether passing is legal too.
pub fn legal_plays(hand: Cards, top: Option<&Combo>, wish: u8, out: &mut Vec<Combo>) -> bool {
    out.clear();
    combos(hand, top, out);
    if let Some(top) = top {
        // The led Phoenix (1.5) never follows; following, it is the top plus a half.
        out.retain(|c| c.beats(top) && !c.is_single(PHOENIX));
        if top.kind == Kind::Single && !top.is_single(DRAGON) && hand & PHOENIX_BIT != 0 {
            out.push(Combo::phoenix_on(top));
        }
    }
    if wish != 0 && out.iter().any(|c| c.fulfils(wish)) {
        out.retain(|c| c.fulfils(wish));
        return false;
    }
    top.is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cards by rank and suit.
    fn cards(list: &[(u8, u8)]) -> Cards {
        list.iter().fold(0, |m, (rank, suit)| m | 1 << (suit * 13 + rank - 2))
    }

    fn pairs(hand: Cards, rank: u8) -> Vec<Combo> {
        let mut out = Vec::new();
        combos(hand, None, &mut out);
        out.retain(|c| c.kind == Kind::Pair && c.rank == rank && !c.has_phoenix());
        out
    }

    #[test]
    fn suits_matter_only_for_a_straight_flush() {
        // Three 10s next to nothing: every pair is the same play.
        let hand = cards(&[(10, 0), (10, 1), (10, 2), (4, 0), (7, 3)]);
        let p = pairs(hand, 10);
        assert_eq!(p.len(), 3);
        assert!(p.iter().all(|c| outcome(hand, c) == outcome(hand, &p[0])));

        // One of the 10s ends a straight flush: the pair that spares it is another play.
        let hand = cards(&[(6, 0), (7, 0), (8, 0), (9, 0), (10, 0), (10, 1), (10, 2)]);
        let p = pairs(hand, 10);
        let spares = |c: &&Combo| c.cards & cards(&[(10, 0)]) == 0;
        let keep: Vec<_> = p.iter().filter(spares).collect();
        let breaks: Vec<_> = p.iter().filter(|c| !spares(c)).collect();
        assert_eq!((keep.len(), breaks.len()), (1, 2));
        assert_eq!(outcome(hand, breaks[0]), outcome(hand, breaks[1]));
        assert_ne!(outcome(hand, keep[0]), outcome(hand, breaks[0]));

        // A longer run stays a bomb without its end, but a shorter one.
        let hand = hand | cards(&[(5, 0)]);
        let p = pairs(hand, 10);
        assert_eq!(p.iter().filter(|c| outcome(hand, c) == outcome(hand, &p[0])).count(), 2);
    }

    #[test]
    fn the_phoenix_is_not_a_suit() {
        let hand = cards(&[(10, 0), (10, 1), (4, 0)]) | PHOENIX_BIT;
        let mut all = Vec::new();
        combos(hand, None, &mut all);
        let p: Vec<_> = all.iter().filter(|c| c.kind == Kind::Pair && c.rank == 10).collect();
        assert_eq!(p.len(), 3);
        let with: Vec<_> = p.iter().filter(|c| c.has_phoenix()).collect();
        assert_eq!(outcome(hand, with[0]), outcome(hand, with[1]));
        let without = p.iter().find(|c| !c.has_phoenix()).unwrap();
        assert_ne!(outcome(hand, with[0]), outcome(hand, without));
    }
}
