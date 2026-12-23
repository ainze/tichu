//! Search labels for the distillation retest (exploration, 2026-12-17): self-play of the
//! net, up to K searched Decisions a deal; per Decision the net's move and its next two
//! (distinct logits), each played out in the same W deals of the ranges net (no early
//! dropping) and once in the real hidden hands.
//!
//!     labels --weights W --ranges R --deals N [--start 0] [--per-deal 6] [--worlds 32]
//!            [--threads 4] [--seed S] [--int8] --out FILE
//!
//! Row layout, little-endian: deal u32, seat u8, cards in hand u8, candidates u8,
//! features u16, legal u16, round result f32 (seat's team minus the other, as played),
//! cand 3 x u16 (0xffff pad), values 3 x W f32 (NaN pad), real 3 x f32 (NaN pad),
//! then features x (u16 index, f32 value), then legal x u16 action index.
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use tichu_service::actions::{play_index, PASS_INDEX};
use tichu_service::belief::Logged;
use tichu_service::bot::{Nets, Question};
use tichu_service::cards::*;
use tichu_service::engine::*;
use tichu_service::features::FEATURES;
use tichu_service::net::Weights;
use tichu_service::ranges::RangesNet;
use tichu_service::search::*;

const MASTER: usize = 9;

fn set(cards: &[u8]) -> Cards {
    cards.iter().fold(0, |m, c| m | 1 << c)
}

fn index_of(a: &Action) -> Option<u16> {
    match a {
        Action::Pass => Some(PASS_INDEX),
        Action::Play(c) => play_index(c),
        _ => None,
    }
}

struct Moment {
    game: Game,
    seat: u8,
    action: Action,
    ranked: Vec<Action>,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let num = |name: &str, d: usize| get(name).map_or(d, |s| s.parse().expect("a number"));
    let nets = Nets::load(&Weights::load(get("--weights").expect("--weights").as_ref()).unwrap()).unwrap();
    let ranges = RangesNet::load(&Weights::load(get("--ranges").expect("--ranges").as_ref()).unwrap()).unwrap();
    let (n, start_at, per_deal, worlds) = (num("--deals", 100), num("--start", 0), num("--per-deal", 6), num("--worlds", 32));
    let seed = num("--seed", 0) as u64;
    // --int8: the imagined deals are played out by the int8 net, as served search does;
    // the real hands always by the full net, as the match plays.
    let cfg = Config { compressed: args.iter().any(|a| a == "--int8"), ..Config::default() };
    let full = Config { compressed: false, ..Config::default() };
    let out = Mutex::new(std::io::BufWriter::new(std::fs::File::create(get("--out").expect("--out")).unwrap()));
    let next = AtomicUsize::new(start_at);
    let stats = Mutex::new((0usize, 0usize, 0usize, 0usize)); // deals, rows, skipped, real==played
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..num("--threads", 4) {
            s.spawn(|| loop {
                let deal = next.fetch_add(1, Ordering::Relaxed);
                if deal >= start_at + n {
                    break;
                }
                let mut rng = Rng((seed << 32) + deal as u64);
                let mut deck: Vec<u8> = (0..56).collect();
                rng.shuffle(&mut deck);
                let dealt = [0, 1, 2, 3].map(|s| &deck[s * 14..s * 14 + 14]);
                let mut grand = 0;
                for s in 0..4u8 {
                    let mut public = Public::new(s, [8; 4], [0, 0], Pending::None);
                    public.grand = grand;
                    let st = Game { hands: dealt.map(|d| set(&d[..8])), public, received: [[NO_CARD; 3]; 4] };
                    grand |= (nets.calls_grand(&st.view(s), MASTER) as u8) << s;
                }
                let mut table = Logged::new(Game::at_schupfen(dealt.map(set), [0, 0], grand));
                let mut moments = Vec::new();
                let result = loop {
                    let (actor, in_window) = table.round.next_actor();
                    let v = table.round.game.view(actor);
                    let mut ranked = Vec::new();
                    let action = nets.act(&v, MASTER, Some(&mut ranked)).expect("a legal move");
                    if !in_window && is_searched(&v) {
                        moments.push(Moment { game: table.round.game.clone(), seat: actor, action, ranked });
                    }
                    if table.play(action, |v| nets.calls_tichu(v, MASTER)) {
                        break table.round.game.public.scores;
                    }
                };
                rng.shuffle(&mut moments);
                let mut bytes = Vec::new();
                let (mut rows, mut skipped, mut same) = (0, 0, 0);
                for m in moments.iter().take(per_deal) {
                    let v = m.game.view(m.seat);
                    // Candidates: the move played, then the next distinct logits.
                    let mut cand = vec![m.action];
                    let mut idx = vec![index_of(&m.action).expect("the net's move has a logit")];
                    for a in &m.ranked {
                        if cand.len() == 3 {
                            break;
                        }
                        if let Some(i) = index_of(a) {
                            if !idx.contains(&i) {
                                idx.push(i);
                                cand.push(*a);
                            }
                        }
                    }
                    if cand.len() < 2 {
                        skipped += 1;
                        continue;
                    }
                    let deals = ranges.deals(&v, worlds, &mut Rng(rng.next()));
                    let values = play_out(&nets, &cfg, m.seat, &cand, &deals, None).unwrap();
                    let real = play_out(&nets, &full, m.seat, &cand, &[m.game.clone()], None).unwrap();
                    let team = m.seat as usize % 2;
                    let played = (result[team] - result[1 - team]) as f32;
                    same += (real[0][0] as f32 == played) as usize;
                    let mut q = Question::default();
                    assert!(q.ask(&v).is_none(), "a searched Decision has a choice");
                    let (mut feats, mut legal) = (Vec::new(), Vec::new());
                    for (i, x) in q.input.index.iter().zip(&q.input.value) {
                        if (*i as usize) < FEATURES {
                            feats.push((*i, *x));
                        } else {
                            legal.push(*i - FEATURES as u16);
                        }
                    }
                    bytes.extend((deal as u32).to_le_bytes());
                    bytes.push(m.seat);
                    bytes.push(v.hand.count_ones() as u8);
                    bytes.push(cand.len() as u8);
                    bytes.extend((feats.len() as u16).to_le_bytes());
                    bytes.extend((legal.len() as u16).to_le_bytes());
                    bytes.extend(played.to_le_bytes());
                    for k in 0..3 {
                        bytes.extend(idx.get(k).copied().unwrap_or(0xffff).to_le_bytes());
                    }
                    for k in 0..3 {
                        for w in 0..worlds {
                            let x = values.get(k).map_or(f32::NAN, |r| r[w] as f32);
                            bytes.extend(x.to_le_bytes());
                        }
                    }
                    for k in 0..3 {
                        bytes.extend(real.get(k).map_or(f32::NAN, |r| r[0] as f32).to_le_bytes());
                    }
                    for (i, x) in feats {
                        bytes.extend(i.to_le_bytes());
                        bytes.extend(x.to_le_bytes());
                    }
                    for i in legal {
                        bytes.extend(i.to_le_bytes());
                    }
                    rows += 1;
                }
                out.lock().unwrap().write_all(&bytes).unwrap();
                let mut st = stats.lock().unwrap();
                st.0 += 1;
                st.1 += rows;
                st.2 += skipped;
                st.3 += same;
                if st.0 % 200 == 0 {
                    eprintln!("{} deals, {} rows, {} skipped, real==played {}, {:.0} s",
                              st.0, st.1, st.2, st.3, t0.elapsed().as_secs_f64());
                }
            });
        }
    });
    out.lock().unwrap().flush().unwrap();
    let st = stats.lock().unwrap();
    println!("{{\"deals\":{},\"rows\":{},\"skipped\":{},\"real_equals_played\":{},\"secs\":{:.1}}}",
             st.0, st.1, st.2, st.3, t0.elapsed().as_secs_f64());
}
