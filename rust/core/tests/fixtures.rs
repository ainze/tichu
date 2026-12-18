//! The rules checked against answers frozen from the retired Python engine
//! (ADR-0050 phase 6). `tests/data` was written by `rust/parity/make_fixtures.py`
//! at tag `pre-phase-6`, the last commit with the Python engine. A rule change
//! that is meant to change these answers edits the fixtures by hand (or from the
//! tag) and says why in the PR.
use tichu_core::actions::PLAY_ACTIONS;
use tichu_core::bsw::{replay, Kind, Line, Recorded};
use tichu_core::features::{featurize, FEATURES};
use tichu_core::net::SparseInput;
use tichu_core::trace::{check, Report};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");

#[test]
fn recorded_rounds_replay_with_the_same_answers() {
    let raw = std::fs::read(format!("{DATA}/trace.bin")).unwrap();
    let mut report = Report::default();
    check(&raw, &mut report);
    assert!(report.rounds >= 300 && report.steps > 30_000, "{} rounds, {} steps", report.rounds, report.steps);
    assert!(report.bad.is_empty(), "{:?}\n{}", report.bad, report.examples.join("\n"));
}

struct R<'a>(&'a [u8]);

impl<'a> R<'a> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let (a, b) = self.0.split_at(N);
        self.0 = b;
        a.try_into().unwrap()
    }
    fn u8(&mut self) -> u8 {
        self.take::<1>()[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take())
    }
    fn i16(&mut self) -> i16 {
        i16::from_le_bytes(self.take())
    }
    fn i32(&mut self) -> i32 {
        i32::from_le_bytes(self.take())
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take())
    }
}

#[test]
fn bsw_games_replay_to_the_same_training_rows() {
    let raw = std::fs::read(format!("{DATA}/bsw.bin")).unwrap();
    let mut r = R(&raw);
    let (mut rounds, mut rows) = (0, 0);
    let mut x = SparseInput::default();
    let mut combos = Vec::new();
    while !r.0.is_empty() {
        let hands = [r.u64(), r.u64(), r.u64(), r.u64()];
        let scores = [r.i32(), r.i32()];
        let (grand, tichu) = (r.u8(), r.u8());
        let schupfen = (0..r.u16()).map(|_| [r.u8(), r.u8(), r.u8()]).collect();
        let lines = (0..r.u16())
            .map(|_| {
                let (code, seat, cards, arg) = (r.u8(), r.u8(), r.u64(), r.i16());
                match code {
                    0 => Line::Tichu(seat),
                    1 => Line::Grand(seat),
                    2 => Line::Pass(seat),
                    3 => Line::Play(seat, cards),
                    4 => Line::Wish(seat, arg as u8),
                    _ => Line::Dragon(seat, (arg >= 0).then_some(arg as u8)),
                }
            })
            .collect();
        let got = replay(&Recorded { hands, scores, grand, tichu, schupfen, lines });
        rounds += 1;
        if r.u8() == 0 {
            assert!(got.failed.is_some(), "round {rounds}: Python refused it");
            continue;
        }
        assert!(got.failed.is_none(), "round {rounds}: {:?}", got.failed);
        assert_eq!(got.end.as_ref().unwrap().public.scores, [r.i32(), r.i32()], "round {rounds}");
        assert_eq!(got.decisions.len(), r.u32() as usize, "round {rounds}");
        for (i, d) in got.decisions.iter().enumerate() {
            let kind = match d.kind { Kind::Play => 0, Kind::Wish => 1, Kind::Dragon => 2, Kind::Schupfen => 3 };
            assert_eq!((kind, d.seat, d.target()), (r.u8(), r.u8(), r.i32()), "round {rounds} decision {i}");
            featurize(&d.before.view(d.seat), d.before.public.current, &mut x);
            let mut dense = vec![0f32; FEATURES];
            for (k, v) in x.index.iter().zip(&x.value) {
                dense[*k as usize] += v;
            }
            let bytes: Vec<u8> = dense.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(crc32fast::hash(&bytes), r.u32(), "features, round {rounds} decision {i}");
            let mut mask = vec![0u8; PLAY_ACTIONS.div_ceil(8)];
            if d.kind == Kind::Play {
                d.play_mask(&mut combos, |k| mask[k / 8] |= 0x80 >> (k % 8));
            }
            assert_eq!(crc32fast::hash(&mask), r.u32(), "mask, round {rounds} decision {i}");
            rows += 1;
        }
    }
    assert!(rounds >= 80 && rows > 5_000, "{rounds} rounds, {rows} rows");
}
