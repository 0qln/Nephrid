#![feature(const_default)]
#![feature(const_trait_impl)]
#![feature(derive_const)]
#![allow(clippy::too_many_arguments)]

use engine::{
    core::{
        castling::CastlingRights,
        coordinates::EpCaptureSquare,
        r#move::MoveList,
        move_iter::sliding_piece::magics,
        piece::Piece,
        position::{EpdLineImport, Position},
        search::data::{ReplacementStrategy, TTKey, TranspositionTable},
        turn::Turn,
        zobrist,
    },
    uci::tokens::Tokenizer,
};
use rand::{Rng, RngCore, SeedableRng, rngs::SmallRng};
use rayon::prelude::*;
use std::{cmp::{Ordering, Reverse}, env::var, fs, io::Write, path::PathBuf};

const BATCH_SIZE: usize = 1024;
const EVAL_POSITIONS: usize = 500;
const TT_SIZE: usize = 22;
const MAX_DEPTH: usize = 10; // 2^10 = 1024 [nodes/position]

fn load_epd_lines(limit: usize) -> Vec<String> {
    let mut path = PathBuf::new();
    path.push(var("PROJECT_ROOT").expect("Set the $PROJECT_ROOT variable"));
    path.push("ccbench/in/books/popularpos_lichess_v3.epd");
    let content = fs::read_to_string(&path).expect("Couldn't read path");
    content.lines().take(limit).map(str::to_owned).collect()
}

/// Positions store their root zobrist key from the moment they are parsed, so
/// they have to be re-parsed after every `zobrist::force_init`.
fn parse_positions(epd_lines: &[String]) -> Vec<Position> {
    epd_lines
        .iter()
        .filter_map(|l| {
            let mut tok = Tokenizer::new(l);
            let (pos, _ops) = EpdLineImport(&mut tok).try_into().ok()?;
            Some(pos)
        })
        .collect()
}

fn load_seed() -> u64 {
    // Allow resuming from command-line argument, defaulting to the engine's seed
    std::env::args().nth(1).and_then(|arg| arg.parse::<u64>().ok()).unwrap_or(zobrist::SEED)
}

/// How close the XOR of any `1..=3` keys comes to zero. Two positions that
/// differ by exactly those features get hashes only `min_weight` bits apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct KeyScore {
    /// Smallest popcount of any XOR of `1..=3` distinct keys.
    min_weight: u32,
    /// Number of key combinations reaching `min_weight`.
    count_at_min: u64,
}

impl Ord for KeyScore {
    /// Greater is better: higher `min_weight`, then fewer combinations at it.
    fn cmp(&self, other: &Self) -> Ordering {
        self.min_weight.cmp(&other.min_weight).then(other.count_at_min.cmp(&self.count_at_min))
    }
}

impl PartialOrd for KeyScore {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}

fn score_keys(hasher: &zobrist::Hasher) -> KeyScore {
    let keys: Vec<u64> = hasher.keys().collect();
    let mut score = KeyScore {
        min_weight: u32::MAX,
        count_at_min: 0,
    };
    let mut record = |x: u64| {
        let w = x.count_ones();
        if w < score.min_weight {
            score = KeyScore {
                min_weight: w,
                count_at_min: 1,
            };
        }
        else if w == score.min_weight {
            score.count_at_min += 1;
        }
    };

    for (i, &a) in keys.iter().enumerate() {
        record(a);
        for (j, &b) in keys.iter().enumerate().skip(i + 1) {
            let ab = a ^ b;
            record(ab);
            for &c in &keys[j + 1..] {
                record(ab ^ c);
            }
        }
    }

    score
}

fn find_seeds() {
    magics::init();

    let epd_lines = load_epd_lines(EVAL_POSITIONS);
    println!("Loaded {} positions into memory.", epd_lines.len());

    let mut tt = TT::new(1 << TT_SIZE);

    // Sanity check on top of the heuristic: a seed must not produce any full
    // key collision in the simulated search.
    let mut passes_simulation = |seed: u64| {
        zobrist::force_init(seed);
        let moves_rng = &mut SmallRng::seed_from_u64(0x_dead_beef);
        let abort_at_first = SeedTestResult {
            total_collisions: 1,
            ..Default::default()
        };
        let r = test_seed(&mut parse_positions(&epd_lines), moves_rng, &mut tt, &abort_at_first);
        (r.total_collisions == 0, r)
    };

    let mut best_seed = zobrist::SEED;
    let mut best = score_keys(&zobrist::Hasher::new(best_seed));
    let (ok, r) = passes_simulation(best_seed);
    println!(
        "[+] base: {best_seed}, min_weight: {}, count_at_min: {}, simulation: {} ({} insertions)",
        best.min_weight,
        best.count_at_min,
        if ok { "ok" } else { "COLLISION" },
        r.total_insertions
    );

    let mut next_seed = load_seed();
    let mut tested = 0usize;

    loop {
        let batch: Vec<u64> = (0..BATCH_SIZE)
            .map(|_| {
                let seed = next_seed;
                next_seed = SmallRng::seed_from_u64(seed).next_u64();
                seed
            })
            .collect();

        let mut candidates: Vec<(KeyScore, u64)> = batch
            .par_iter()
            .map(|&seed| (score_keys(&zobrist::Hasher::new(seed)), seed))
            .filter(|&(score, _)| score > best)
            .collect();
        candidates.sort_by_key(|&(score, _)| Reverse(score));
        tested += batch.len();

        // Best first; fall back to the next candidate if the simulation fails.
        for (score, seed) in candidates {
            let (ok, r) = passes_simulation(seed);
            if !ok {
                println!("\r\x1b[2K[-] seed: {seed} beats the heuristic but collides in the simulation");
                continue;
            }
            println!(
                "\r\x1b[2K[+] seed: {seed}, min_weight: {}, count_at_min: {}, simulation: ok ({} insertions)",
                score.min_weight, score.count_at_min, r.total_insertions
            );
            best = score;
            best_seed = seed;
            break;
        }

        // Print progress on the bottom line (\r moves cursor to start, \x1b[2K
        // clears line)
        print!("\r\x1b[2KTested {tested} seeds, best: {best_seed}, resume from: {next_seed}");
        let _ = std::io::stdout().flush();
    }
}

#[derive(Default)]
struct SeedTestResult {
    total_collisions: usize,
    total_insertions: usize,
}

type TT = TranspositionTable<OccupancyIndicator, AlwaysReplace>;

#[derive(PartialEq, Eq)]
struct ZobristSource {
    pieces: [Piece; 64],
    turn: Turn,
    castling: CastlingRights,
    ep_capture_square: EpCaptureSquare,
}

impl Clone for ZobristSource {
    fn clone(&self) -> Self {
        Self {
            pieces: self.pieces,
            turn: self.turn,
            castling: self.castling,
            ep_capture_square: self.ep_capture_square,
        }
    }
}

const impl Default for ZobristSource {
    fn default() -> Self {
        Self {
            pieces: [Default::default(); 64],
            turn: Default::default(),
            castling: Default::default(),
            ep_capture_square: Default::default(),
        }
    }
}

impl From<&Position> for ZobristSource {
    fn from(pos: &Position) -> Self {
        Self {
            pieces: *pos.get_pieces(),
            turn: pos.get_turn(),
            castling: pos.get_castling(),
            ep_capture_square: pos.get_ep_capture_square(),
        }
    }
}

#[derive(Clone)]
#[derive_const(Default)]
struct OccupancyIndicator {
    src: ZobristSource,
    key: zobrist::Hash,
}

impl TTKey for OccupancyIndicator {
    fn key(&self) -> zobrist::Hash { self.key }
}

struct AlwaysReplace;

impl ReplacementStrategy for AlwaysReplace {
    type Data = OccupancyIndicator;
    fn should_replace(_existing: &Self::Data, _new: &Self::Data) -> bool { true }
}

fn test_seed(positions: &mut [Position], rng: &mut SmallRng, tt: &mut TT, max: &SeedTestResult) -> SeedTestResult {
    tt.clear();

    let mut r = SeedTestResult::default();

    for pos in positions.iter_mut() {
        if r.total_collisions >= max.total_collisions {
            break;
        }

        simulate_search(
            pos,
            0,
            MAX_DEPTH,
            rng,
            tt,
            &mut r.total_collisions,
            &mut r.total_insertions,
            max.total_collisions,
        );
    }

    r
}

fn simulate_search(
    pos: &mut Position,
    depth: usize,
    max_depth: usize,
    rng: &mut SmallRng,
    tt: &mut TT,
    collisions: &mut usize,
    insertions: &mut usize,
    max_collisions: usize,
) {
    if *collisions >= max_collisions {
        return;
    }

    let hash = pos.get_key();
    let current_source = ZobristSource::from(&*pos);

    match tt.get(hash) {
        Some(existing_source) => {
            if existing_source.src != current_source && existing_source.src != Default::default() {
                *collisions += 1;
                if *collisions >= max_collisions {
                    return;
                }
            }
        }
        None => {
            *insertions += 1;
            tt.try_insert(OccupancyIndicator { src: current_source, key: hash });
        }
    }

    if depth >= max_depth || pos.game_result().is_some() {
        return;
    }

    let moves = pos.collect_legals(MoveList::new());
    let slice = moves.as_slice();

    if moves.is_empty() {
        return;
    }

    // Pick up to 2 distinct random moves at this node
    let selected_indices: [isize; 2] = match slice.len() {
        0 => unreachable!(),
        1 => [0, -1],
        2 => [0, 1],
        n @ 3.. => {
            let idx1 = rng.random_range(0..n) as isize;
            let mut idx2 = rng.random_range(0..n - 1) as isize;
            if idx2 >= idx1 {
                idx2 += 1;
            }
            [idx1, idx2]
        }
    };

    for idx in selected_indices.iter().filter_map(|&i| usize::try_from(i).ok()) {
        let mov = slice[idx];

        pos.make_move(mov, &mut ());
        simulate_search(pos, depth + 1, max_depth, rng, tt, collisions, insertions, max_collisions);
        pos.unmake_move(mov, &mut ());

        if *collisions >= max_collisions {
            break;
        }
    }
}

fn main() { find_seeds(); }
