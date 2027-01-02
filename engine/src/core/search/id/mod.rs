use core::fmt;
use std::{
    cmp::{Reverse, max, min},
    convert::Infallible,
    ops::{ControlFlow, Deref},
    time::{Duration, Instant},
};


use crate::{
    core::{
        chrono::{ChronoParams, TimeMan},
        color::{
            Color, Perspective, colors,
            perspectives::{Black, White},
        },
        config::Configuration,
        coordinates::EpTargetSquare,
        depth::{Depth, FractionalDepth},
        eval::{
            GameResult, StaticEvaluator,
            hce::{self, TaperValue, bishop_pair, hygge_king, king_safety, material, mobility, passed_pawns},
        },
        r#move::{MAX_LEGAL_MOVES, Move, MoveList},
        move_iter::{
            fold_moves,
            opt::{AllLegal, Captures},
        },
        params::IParams,
        piece::piece_type,
        ply::Ply,
        position::{CheckState, PieceInfo, PieceInfoObserver, Position},
        search::{
            PonderToken,
            data::{
                self, CaptureHistories, HistoryScore, Line, PieceHistories, RbSet, SearchStack, THistoryScore, TTBound, TTDepth, TTKey, TTMove,
                TTScore, TTStaticEval, TranspositionTable,
            },
            limit::UciLimit,
            mcts::eval::Quality,
            ordering::{self, CaptureClass, MovePicker, MoveScore, RtStage, ScoreStage, ScoredMove, stages},
            quiesce::{self, QSearchParams, QSearcher},
            score::{AnyScore, Cp, Score, scores},
            strat::{UciArg, UciCp, UciCurrmove, UciDepth, UciNodes, UciNps, UciPondermove, UciPv, UciScore, UciSearchtime, UciSeldepth},
            tree::{NodeKind, NodeType, node_types::*},
        },
        turn::Turn,
        zobrist,
    },
    math::{self, NormalizedEntropy, interpolate_i32, lmr_u8},
    misc::{CancellationToken, DebugMode, List},
};

#[cfg(test)] pub mod test;

/// Softmax temperature applied to root-move qualities when computing the
/// normalized root entropy used as a soft stopping target. Qualities are
/// `tanh`-squashed into `[-1, 1]`, so a sub-1 temperature is needed for a
/// confident position to produce a peaked (low-entropy) distribution.
const ROOT_ENTROPY_TEMP: f32 = 0.3;

#[derive(Default)]
pub struct HceEvaluator;

impl StaticEvaluator for HceEvaluator {
    fn eval<P: Perspective>(&mut self, pos: &PieceInfo, turn: Turn, ep_sq: EpTargetSquare, phase: TaperValue) -> Score<P> {
        fn static_value<P: Perspective>(pos: &PieceInfo, ep_sq: EpTargetSquare, phase: TaperValue, turn: Turn) -> Score<P> {
            material::<P>(pos)
                + mobility::<P>(pos, phase)
                + hce::psqt::<P>(pos, phase)
                + bishop_pair::<P>(pos)
                + king_safety::<P>(pos, ep_sq, turn, phase)
                + passed_pawns::<P>(pos, ep_sq, turn)
                + hygge_king::<P>(pos, phase)
        }

        let (ep_w, ep_b) = if P::COLOR == colors::WHITE {
            (ep_sq, EpTargetSquare::none())
        }
        else {
            (EpTargetSquare::none(), ep_sq)
        };
        let w_q = static_value::<P>(pos, ep_w, phase, turn);
        let b_q = static_value::<P::Opponent>(pos, ep_b, phase, turn);
        w_q + !b_q
    }

    fn try_from_config<C: Deref<Target = Configuration>>(_cfg: C) -> Result<Self, Infallible> { Ok(Self) }
}

#[cfg(feature = "nnue")]
use std::{path::PathBuf, str::FromStr};

#[cfg(feature = "nnue")]
use crate::core::eval::nnue::{self, AccumulatorStack, EagerAccUpdates};

#[cfg(feature = "nnue")]
pub struct NnueEvaluator {
    accs: AccumulatorStack<EagerAccUpdates>,
    curr: Depth,
}

#[cfg(feature = "nnue")]
impl NnueEvaluator {
    fn new() -> Self {
        Self {
            accs: AccumulatorStack::default(),
            curr: Depth::ROOT,
        }
    }
}

#[cfg(feature = "nnue")]
impl Default for NnueEvaluator {
    fn default() -> Self { Self::new() }
}

#[cfg(feature = "nnue")]
impl StaticEvaluator for NnueEvaluator {
    fn eval<P: Perspective>(&mut self, _: &PieceInfo, _: Turn, _: EpTargetSquare, _: TaperValue) -> Score<P> {
        let nnue = nnue::get_nnue();
        let accs = self.accs.get_accs_mut(self.curr);
        let (stm_acc, nstm_acc) = accs.get_mut_for::<P>();
        let nnue_eval = nnue.forward(stm_acc, nstm_acc);
        // Safety: We picked `P` as side-to-move above.
        unsafe { nnue_eval.interpret_as() }
    }

    fn forward(&mut self) {
        let old = self.curr;
        let new = old + 1;
        self.curr = new;

        self.accs.propagate(old, new);
    }

    fn backward(&mut self) { self.curr -= 1; }

    fn observe_forward(&mut self) -> &mut impl PieceInfoObserver { self.accs.get_accs_mut(self.curr) }
    // observer backward does nothing, since we just pop to the latest state.

    #[allow(clippy::large_unopt_stack_frames, reason = "NNUE network is loaded by value; pre-existing, newly linted")]
    fn try_from_config<C: Deref<Target = Configuration>>(cfg: C) -> Result<Self, impl fmt::Display> {
        let nnue_str = cfg.nnue_path();
        let nnue_bytes = if nnue_str.is_empty() {
            nnue::DEFAULT_NNUE
        }
        else {
            let nnue_path = PathBuf::from_str(nnue_str).expect("Infallible was returned??");
            nnue::read_net_bytes(&nnue_path).map_err(|e| format!("Bad nnue file: {e}"))?
        };
        nnue::set_nnue(nnue_bytes).map_err(|e| format!("Unhealthy nnue: {e}"))?;

        Ok::<_, String>(Self::new())
    }
}

pub struct HceThreatener;

impl HceThreatener {
    /// Finds the biggest incoming threat to `P`, giving a score for
    /// `P::Opponent`.
    #[allow(dead_code)]
    pub fn threat<P: Perspective>(&self, pos: &Position) -> Score<P::Opponent> {
        // the threatener should not be called on a position that is VERY noisy (e.g.
        // it's in check).
        debug_assert!(pos.get_check_state() == CheckState::None);

        const QUEEN_SCORE: AnyScore = hce::piece_score(piece_type::QUEEN);
        const ROOK_SCORE: AnyScore = hce::piece_score(piece_type::ROOK);

        let mut max_threat = Score::<P::Opponent>::ZERO;

        if pos.while_not_being_in_check_has_legal_check_for::<P::Opponent>() {
            return unsafe { QUEEN_SCORE.interpret_as() };
        }

        // todo: or just track this in the make_move unmake_move functions.
        // todo: or use NonCheckCaptures? depends on the situation which is faster,
        // needs a sprt.
        let captures = pos.while_not_being_in_check_collect_moves_for::<P::Opponent, Captures, _>(MoveList::new());

        // pick the biggest threat.
        for &mov in captures.iter() {
            let see: AnyScore = ordering::see(pos.piece_info(), mov, P::Opponent::COLOR).into();
            let see_threat = unsafe { see.interpret_as::<P::Opponent>() };
            max_threat = max(max_threat, see_threat);
        }

        max_threat
    }
}

pub struct SearchStats {
    pub nodes: u64,
    pub iterations: u64,

    /// Time taken for last iteration.
    pub iter_time: Duration,

    /// Entropy of the last completed iteration.
    pub root_entropy: NormalizedEntropy,

    /// Number of times the best move has been the best move in a row.
    pub root_movestreak: u32,
}

impl Default for SearchStats {
    fn default() -> Self {
        Self {
            nodes: 0,
            iterations: 0,
            iter_time: Duration::ZERO,
            // Max uncertainty until a policy is computed
            root_entropy: NormalizedEntropy::one(),
            root_movestreak: 0,
        }
    }
}

pub const trait IdParams {
    fn nmp_reduction(&self) -> Depth;
    fn nmp_phase_threshold(&self) -> TaperValue;
    fn nmp_depth_factor(&self) -> u8;
    fn nmp_phase_factor(&self) -> u32;
    fn nmp_margin(&self) -> AnyScore;
    fn nmp_depth_margin(&self) -> i32;
    fn aw_margin(&self) -> AnyScore { hce::piece_score(piece_type::PAWN) / 4 }
}

#[derive(Default)]
pub struct SearchResult {
    pub best_move: Option<Move>,
    pub pv: Line,
}

pub fn go<X: IParams>(
    pos: &mut Position,
    limit: UciLimit,
    timeman: &mut TimeMan<X>,
    debug: &DebugMode,
    ct: CancellationToken,
    tt: &mut TT,
    hh: &mut HH,
    ch: &mut CH,
    eval: &mut impl StaticEvaluator,
    ponder: Option<PonderToken>,
    params: X::Ref,
) -> SearchResult
where
    X::Ref: ChronoParams + QSearchParams + ScorerParams + IdParams + Clone + fmt::Debug,
{
    let depth_lim = min(Depth::MAX, limit.depth);

    eval.observe_forward().on_init(pos.piece_info());

    if debug.get() {
        println!("info string Starting ID Search with Params: {params:?}");
    }

    let mut searcher = Searcher::<_, X>::new(pos, limit, timeman, ct, tt, hh, ch, eval, params.clone(), ponder);
    let mut stats = SearchStats::default();
    let mut result = SearchResult {
        best_move: None,
        pv: Line::default(),
    };
    let mut last_best_move;
    let root_tt_entry = searcher.tt.get(pos.get_key()).cloned();
    let mut curr_score = root_tt_entry.as_ref().map(|e| e.score).unwrap_or(scores::ZERO);

    for depth in (Depth::ROOT + 1)..=depth_lim {
        let iter_start = Instant::now();

        curr_score = if depth > Depth::new(3) {
            searcher.aspire_root(pos, &mut stats, depth, curr_score)
        }
        else {
            searcher.search_root(pos, &mut stats, depth)
        };

        // make sure to break before messing up the order of the previous iteration with
        // the incomplete results from this iteration.
        if searcher.aborted {
            break;
        }

        last_best_move = searcher.root_best_move();

        searcher.sort_root();

        result.best_move = searcher.root_best_move();
        result.pv = searcher.pv().clone();

        // uci info output
        if let Some(best_move) = result.best_move
            && let Some(search_time) = searcher.timeman.elapsed_search_time()
        {
            uci_info(depth, &stats, curr_score, best_move, search_time, &result.pv);
        }

        // update stats
        let iter_end = Instant::now();
        stats.iter_time = iter_end - iter_start;
        stats.iterations += 1;
        stats.root_entropy = {
            let root_logits = searcher.root_logits();
            let root_policy = math::softmax(root_logits, ROOT_ENTROPY_TEMP, &mut List::new());
            math::normalized_entropy(&root_policy)
        };
        stats.root_movestreak = if result.best_move == last_best_move {
            stats.root_movestreak + 1
        }
        else {
            0
        };

        let timeman = &mut searcher.timeman;

        timeman.hint_time_target(stats.iter_time);
        timeman.hint_movestreak_target(stats.root_movestreak);

        if searcher.should_stop(&stats) || searcher.timeman.reached_target() {
            break;
        }
    }

    result
}

#[derive(Debug)]
struct RootStats {
    mov: ScoredMove,
}

impl RootStats {
    #[inline]
    fn new(m: Move, score: MoveScore) -> Self { Self { mov: ScoredMove::new(m, score) } }

    #[inline]
    fn mov(&self) -> Move { self.mov.mov() }

    #[inline]
    fn scored_move(&self) -> &ScoredMove { &self.mov }

    #[inline]
    fn score(&self) -> MoveScore { self.mov.score() }

    #[inline]
    fn set_score(&mut self, score: MoveScore) { self.mov.set_score(score); }
}

struct Searcher<'a, 'b, E: StaticEvaluator, X: IParams> {
    root_stats: List<{ MAX_LEGAL_MOVES }, RootStats>,
    root_ply: Ply,
    root_turn: Turn,
    limit: UciLimit,
    timeman: &'a mut TimeMan<X>,
    ct: CancellationToken,
    aborted: bool,
    ponder: Option<PonderState>,
    ss: SS,
    tt: &'a mut TT,
    hh: &'a mut HH,
    ch: &'a mut CH,
    eval: &'b mut E,
    params: X::Ref,
    #[cfg(feature = "id-nmp")]
    in_nmp_verify: bool,
}

#[derive(Debug, Clone)]
struct PonderState {
    token: PonderToken,
    is_not_pondering: bool,
}

impl PonderState {
    fn new(token: PonderToken) -> Self { Self { token, is_not_pondering: false } }
}

impl<'a, 'b, E: StaticEvaluator, X: IParams> Searcher<'a, 'b, E, X>
where
    X::Ref: QSearchParams + IdParams + ScorerParams + ChronoParams + Clone,
{
    fn new(
        pos: &Position,
        limit: UciLimit,
        timeman: &'a mut TimeMan<X>,
        ct: CancellationToken,
        tt: &'a mut TT,
        hh: &'a mut HH,
        ch: &'a mut CH,
        eval: &'b mut E,
        params: X::Ref,
        ponder: Option<PonderToken>,
    ) -> Self {
        let mut stats = List::<{ MAX_LEGAL_MOVES }, RootStats>::new();
        _ = fold_moves::<AllLegal, _, _, _>(pos, (), |_, m| {
            stats.push(RootStats::new(m, 0));
            ControlFlow::Continue::<(), ()>(())
        });

        Self {
            root_stats: stats,
            root_ply: pos.ply(),
            root_turn: pos.get_turn(),
            limit,
            timeman,
            ct,
            aborted: false,
            ponder: ponder.map(PonderState::new),
            ss: SS::from(vec![SearchEntry {
                phase: TaperValue::from_position(pos.piece_info()),
                ..Default::default()
            }]),
            tt,
            hh,
            ch,
            eval,
            params,
            #[cfg(feature = "id-nmp")]
            in_nmp_verify: false,
        }
    }

    fn sort_root(&mut self) { self.root_stats.as_mut_slice().sort_by_key(|mov| Reverse(mov.score())); }

    fn root_best_move(&self) -> Option<Move> { self.root_stats.get(0).map(|x| x.mov()) }

    fn pv(&self) -> &Line { &self.ss.get(Depth::ROOT).line }

    fn root_logits(&self) -> List<{ MAX_LEGAL_MOVES }, f32> {
        let mut root_logits = List::<{ MAX_LEGAL_MOVES }, f32>::new();
        self.root_stats
            .iter()
            .map(|x| Quality::from(Cp::new(x.score())).v())
            .collect_into(&mut root_logits);
        root_logits
    }

    fn should_stop(&mut self, stats: &SearchStats) -> bool {
        let nodes = stats.nodes;
        let iters = stats.iterations;

        // user requested stop
        if self.ct.is_cancelled() {
            return true;
        }

        // if we are pondering: check if we should still be pondering and if not, turn
        // on the limits.
        if let Some(ponder) = &mut self.ponder
            && !ponder.is_not_pondering
        {
            if ponder.token.should_ponder() {
                return false;
            }

            self.timeman.init_limits(&self.limit, self.root_turn);
            ponder.is_not_pondering = true;
        }

        // time manager says we should stop or limit has been reached
        if self.limit.is_active() && (self.timeman.reached_limit() || self.limit.is_reached(nodes, iters)) {
            return true;
        }

        // otherwise keep searching
        false
    }

    /// returns the score relative to the current player
    #[allow(unused)]
    fn search_root(&mut self, pos: &mut Position, stats: &mut SearchStats, depth: Depth) -> AnyScore {
        fn alpha<P: Perspective>() -> Score<P> { -Score::INF }
        fn beta<P: Perspective>() -> Score<P> { Score::INF }
        match pos.get_turn() {
            colors::WHITE => self.search::<White, Root>(pos, stats, depth, alpha(), beta()).0,
            colors::BLACK => self.search::<Black, Root>(pos, stats, depth, alpha(), beta()).0,
            _ => unreachable!(),
        }
    }

    fn aspire_root(&mut self, pos: &mut Position, stats: &mut SearchStats, d: Depth, guess: AnyScore) -> AnyScore {
        match pos.get_turn() {
            colors::WHITE => self.aspire_root_for::<White>(pos, stats, d, unsafe { guess.interpret_as() }).0,
            colors::BLACK => self.aspire_root_for::<Black>(pos, stats, d, unsafe { guess.interpret_as() }).0,
            _ => unreachable!(),
        }
    }

    fn aspire_root_for<P: Perspective>(&mut self, pos: &mut Position, stats: &mut SearchStats, depth: Depth, guess: Score<P>) -> Score<P> {
        let mut curr = 1;

        let margin = self.params.aw_margin().v();
        let mut delta = margin;

        let mut alpha = guess - margin;
        let mut beta = guess + margin;

        loop {
            let score = self.search::<P, Root>(pos, stats, depth, alpha, beta);

            // make sure to break before messing up the order of the previous iteration with
            // the incomplete results from this iteration.
            if self.aborted {
                return Score::DRAW;
            }

            self.sort_root();

            if score <= alpha {
                // fail low
                alpha = score - delta;
            }
            else if score >= beta {
                // fail high
                beta = score + delta;
            }
            else {
                return score;
            }

            curr += 1;
            delta += margin * curr;
        }
    }

    fn scorer_for<P: Perspective>(&mut self, tt_move: Move, killers: Killers, phase: TaperValue) -> Scorer<'_, X> {
        Scorer {
            tt_move,
            killers,
            hh: self.hh,
            ch: self.ch,
            color: P::COLOR,
            phase,
            params: self.params.clone(),
        }
    }

    /// returns the score relative to `P`
    /// `T`: The expected [NodeType] of this node.
    fn search<P: Perspective, T: NodeType>(
        &mut self,
        pos: &mut Position,
        stats: &mut SearchStats,
        depth: Depth,
        mut alpha: Score<P>,
        beta: Score<P>,
    ) -> Score<P> {
        #[cfg(feature = "id-fhr")]
        let threatener = &HceThreatener;

        debug_assert!(alpha < beta);

        // incremment stats
        stats.nodes += 1;

        // check if stop is requested or we have reached a limit
        if stats.nodes.is_multiple_of(4096) && self.should_stop(stats) {
            self.aborted = true;
            return -Score::INF;
        }

        let rel_ply: Depth = (pos.ply() - self.root_ply).into();
        let &SearchEntry {
            phase, killers, se_excluded_move, ..
        } = self.ss.get(rel_ply);
        let line = for<'l> |ss: &'l mut SS| -> &'l mut Box<Line> { &mut ss.get_mut(rel_ply).line };
        let cline_and_line = for<'l> |ss: &'l mut SS| -> (&'l Line, &'l mut Line) {
            let [cline, line] = unsafe { ss.get_disjoint_unchecked_mut([rel_ply + 1, rel_ply]) };
            (&cline.line, &mut line.line)
        };

        // clear this ply's PV line immediately to avoid stale data leakage
        line(&mut self.ss).clear();

        // check if game is over
        if let Some(result) = pos.game_result() {
            return match result {
                GameResult::Win { .. } => -Score::mate_in(rel_ply),
                GameResult::Draw => Score::DRAW,
            };
        }

        // qsearch at the leaf nodes
        if depth == Depth::ROOT || rel_ply >= Depth::MAX {
            return QSearcher::new(pos, self.tt, &mut self.ss, self.ch, self.root_ply)
                .go::<P, T>(pos, alpha, beta, self.params.clone(), self.eval, Depth::MAX - rel_ply);
        }

        let kind = T::KIND;
        let key = pos.get_key();
        let orig_alpha = alpha;

        let tt_entry = self.tt.get(key).cloned();

        // tt-cutoff
        if kind != NodeKind::Root
            // are we in SE verification search?
            && se_excluded_move == Move::null()
            && let Some(ref entry) = tt_entry
            && entry.depth >= depth
            && ((entry.bound == Bound::Exact)
                || (entry.bound == Bound::Lower && entry.score >= beta.0)
                || (entry.bound == Bound::Upper && entry.score <= alpha.0))
        {
            // Safety: unless we've had a hash collision, this score is for the same
            // position and thus for the same player.
            return unsafe { entry.score.interpret_as() };
        }

        // todo: these 'is it already computed? if so, return it.' are not required.
        // they are just for convenience when compiling with different
        // features... find a clean way to solve this or make sure the compiler
        // can understand when they will already be computed...

        #[cfg(any(feature = "id-fhr", feature = "id-nmp"))]
        let mut static_eval = Score::NULL;
        #[cfg(not(any(feature = "id-fhr", feature = "id-nmp")))]
        let static_eval = Score::<P>::NULL;

        #[cfg(any(feature = "id-fhr", feature = "id-nmp"))]
        let mut lazy_static_eval = |this: &mut Self, pos: &Position| {
            // is it already computed? if so, return it.
            if static_eval.0.is_valid() {
                return static_eval;
            }

            let eval = tt_entry
                .as_ref()
                // Safety: unless we've had a hash collision, this score is for the same position
                .map(|e| unsafe { e.static_eval.interpret_as() })
                .unwrap_or_else(|| this.eval.eval(pos.piece_info(), P::COLOR, pos.get_ep_target_square(), phase));

            static_eval = eval;

            eval
        };

        #[cfg(feature = "id-fhr")]
        let mut threat = Score::<P::Opponent>::NULL;

        #[cfg(feature = "id-fhr")]
        let mut lazy_threat_score = |pos: &Position| {
            // is it already computed? if so, return it.
            if threat.0.is_valid() {
                return threat;
            }

            let score = tt_entry
                .as_ref()
                // Safety: unless we've had a hash collision, this score is for the same position
                .map(|e| unsafe { e.threat.interpret_as() })
                .unwrap_or_else(|| threatener.threat::<P>(pos));

            threat = score;

            score
        };

        // null move pruning
        #[cfg(feature = "id-nmp")]
        {
            let nmp_margin = unsafe { self.params.nmp_margin().interpret_as() };

            let nmp_depth_margin = unsafe { AnyScore::from(depth.v() as i32 * self.params.nmp_depth_margin()).interpret_as() };

            let nmp_r: Depth = self.params.nmp_reduction()
                // scale the reduction up based on depth
                + depth.div_floor(self.params.nmp_depth_factor());
            // todo: test this idea
            // // scale the reduction down based on phase (we want deeper searches in the
            // endgame)
            // - Depth::new(phase.v().div_floor(params.nmp_phase_factor()) as u8); // todo:
            //   honestly phase could just be a u8

            let is_in_check = pos.get_check_state() != CheckState::None;

            if kind == NodeKind::Cut
                // are we in SE verification search?
                && se_excluded_move == Move::null()
                // are we in verification search?
                && !self.in_nmp_verify
                // don't underflow depth
                && depth > nmp_r
                // don't allow nmp when node is in check
                && !is_in_check
                // don't do nmp in endgames, where zugzwang is more likely
                && phase < self.params.nmp_phase_threshold() && pos.has_non_pawn_material::<P>()
                // don't bother attempting to improve beta with a tempo down when our static eval is not
                // even better than beta
                && lazy_static_eval(self, pos) >= beta - nmp_margin - nmp_depth_margin
            {
                let nmp_depth = depth - nmp_r - 1;

                pos.make_null_move();

                let nm_score = !self.search::<P::Opponent, All>(pos, stats, nmp_depth, !beta, !beta + 1);

                pos.unmake_null_move();

                if nm_score >= beta {
                    // verification search
                    self.in_nmp_verify = true;
                    let verification_score = self.search::<P, All>(pos, stats, nmp_depth, beta - 1, beta);
                    self.in_nmp_verify = false;

                    if verification_score >= beta {
                        return verification_score;
                    }
                }
            }
        }

        // move gen
        let tt_move = tt_entry.as_ref().map(|e| e.mov).unwrap_or(Move::null());
        let mut move_picker = if kind == NodeKind::Root {
            MovePicker::from_scored(self.root_stats.iter().map(|m| m.scored_move()).cloned())
        }
        else {
            MovePicker::new(tt_move, killers)
        };

        // fail-high reductions
        let fhr_reduct: DepthExt = cfg_select! {
            feature = "id-fhr" => {{
                let in_check = pos.get_check_state() != CheckState::None;

                if kind == NodeKind::Cut && !in_check
                    // are we in SE verification search?
                    && se_excluded_move == Move::null()
                    // only in fail-high searches
                    && beta - 1 == alpha
                {
                    // the quiet score of this position is the static score minus threat score (the
                    // best threat that the opponent can do).
                    let q_score = lazy_static_eval(self, pos) + !lazy_threat_score(pos);

                    // if the quiet score
                    if q_score >= beta { FractionalDepth(4) } else { FractionalDepth(0) }
                }
                else {
                    FractionalDepth(0)
                }
            }}
            _ => FractionalDepth(0)
        };

        let mut best_score = -Score::INF;
        let mut best_move = Move::null();
        let mut curr = 0;

        let mut hh_searched_quiets = MoveList::new();
        let mut ch_searched_captures = MoveList::new();

        while let Some(sm) = move_picker.next_with_score_for::<P>(pos, &self.scorer_for::<P>(tt_move, killers, phase)) {
            let ScoredMove { mov: m, score: s } = sm;

            if m == se_excluded_move {
                continue;
            }

            let (from, to, flag) = m.into();
            let moving_piece = pos.get_piece(from);
            let moving_pt = moving_piece.piece_type();
            let is_capture = flag.is_capture();
            let is_promo = flag.is_promo();

            // singular extensions
            // if all but one move fail low, that move is singular and should be extended.
            let singular_ext: DepthExt = {
                if kind != NodeKind::Root
                    && curr == 0
                    && depth >= Depth::new(6)
                    && se_excluded_move == Move::null()
                    && let Some(tt_score) = tt_entry.as_ref().and_then(|e| e.score().validated())
                    && tt_entry.as_ref().is_some_and(|e| e.depth() >= depth - 3)
                    && tt_entry.as_ref().is_some_and(|e| matches!(e.bound(), Bound::Lower | Bound::Exact))
                {
                    let tt_score = unsafe { tt_score.interpret_as::<P>() };
                    let se_margin = tt_score - (60 + if kind != NodeKind::Pv { 70 } else { 0 }) * depth.v() as i32 / 59;
                    let se_depth = (depth - 1) / 2;

                    self.ss.get_mut(rel_ply).se_excluded_move = m;
                    let score = self.search::<P, T>(pos, stats, se_depth, se_margin - 1, se_margin);
                    self.ss.get_mut(rel_ply).se_excluded_move = Move::null();

                    if score < se_margin {
                        FractionalDepth(4)
                    }
                    else {
                        FractionalDepth(0)
                    }
                }
                else {
                    FractionalDepth(0)
                }
            };

            // make the move
            self.ss.propagate_forward(rel_ply, |s, next_s| next_s.phase = s.phase);
            self.eval.forward();
            pos.make_move_for::<P>(m, &mut (&mut self.ss.get_mut(rel_ply + 1).phase, self.eval.observe_forward()));

            let gives_check = pos.get_check_state() != CheckState::None;

            // depth
            let (depth_ext, depth_reduct) = {
                let (mut e, mut r) = (FractionalDepth(0), FractionalDepth(0));

                // check extensions
                if gives_check {
                    e += 5;
                }

                // reduce depth for bad captures. the root picker has no stages, its moves are
                // scored by the previous iteration, so there we reduce the captures that
                // scored below 0.
                let is_bad = if kind == NodeKind::Root { s < 0 } else { move_picker.slice_stage() == RtStage::YieldBadCaptures };
                if flag.is_capture() && is_bad {
                    r += 5;
                }

                // late move reductions
                if depth >= Depth::new(3) && curr > 1 {
                    r += 5 * lmr_u8(depth.v(), curr as u8) as i32;
                }

                (e, r)
            };

            // recurse
            let score = {
                let new_depth = (depth - 1).saturating_add(depth_ext + singular_ext);
                let full_depth = new_depth.saturating_sub(fhr_reduct);
                let reduced_depth = new_depth.saturating_sub(depth_reduct + fhr_reduct);

                if curr == 0 {
                    // search with a full window to get an exact score.
                    !self.search::<P::Opponent, Pv>(pos, stats, full_depth, !beta, !alpha)
                }
                else {
                    // assume that our move ordering is good the first move will be the best one.
                    // to prove that this move cannot improve our first move, perform a zero window
                    // search with [a,a+1] (~ [-(a-1),-a]). we don't care by how much this move is
                    // able to improve alpha since we assume that it cannot.
                    let mut zws_score = !self.search::<P::Opponent, Cut>(
                        pos,
                        stats,
                        // scout with a reduced depth
                        reduced_depth,
                        !(alpha + 1),
                        !alpha,
                    );

                    // if the reduced depth search fails high, we must verify that it is actually
                    // good and do a full depth re-search.
                    if zws_score > alpha && reduced_depth != full_depth {
                        zws_score = !self.search::<P::Opponent, Cut>(
                            pos,
                            stats,
                            full_depth,
                            // still zero-window.
                            !(alpha + 1),
                            !alpha,
                        );
                    }

                    // if zws_score is a lower_bound, we have to research to get an exact score.
                    if zws_score > alpha
                        // don't bother researching if this move will cause a fail-high anyway
                        && zws_score < beta
                    {
                        // new lower_bound, since it was able to beat alpha
                        let (alpha, beta) = (!beta, !zws_score);
                        !self.search::<P::Opponent, T::Next>(pos, stats, full_depth, alpha, beta)
                    }
                    else {
                        zws_score
                    }
                }
            };

            // unmake the move
            pos.unmake_move_for::<P>(m, self.eval.observe_backward());
            self.eval.backward();

            // check for cancellation
            if self.aborted {
                return -Score::INF;
            }

            // update root moves
            if kind == NodeKind::Root {
                // store the score for the root moves, such that we can use it for sorting in
                // the next iteration.
                // todo: don't just clamp, mate values will get lost etc.
                self.root_stats.as_mut_slice()[curr].set_score(score.0.v().saturating_cast());
            }

            if score > best_score {
                best_score = score;
                best_move = m;
            }

            if score > alpha {
                // update alpha
                alpha = score;

                // update pv
                let (cline, line) = cline_and_line(&mut self.ss);
                line.clear();
                line.push(m);
                line.extend_from_slice(1.., cline.as_slice());

                if score >= beta {
                    // mark quiet moves, fail-high as killer moves
                    if !is_capture && !is_promo {
                        // update killers
                        if m != tt_move {
                            self.ss.get_mut(rel_ply).killers._push(m);
                        }

                        // update hh
                        {
                            let hh_bonus = HistoryScore::new((depth.v() as THistoryScore).pow(2));

                            // penalty history heuristic that were expected but
                            // failed to cause a cutoff
                            for &searched_quiet in hh_searched_quiets.as_slice() {
                                let (from, to, _) = searched_quiet.into();
                                let moving_pt = pos.get_piece(from).piece_type();
                                self.hh.update_for::<P>(moving_pt, to, -hh_bonus);
                            }

                            // reward history heuristic
                            self.hh.update_for::<P>(moving_pt, to, hh_bonus);
                        }
                    }

                    // update ch
                    {
                        // penalize captures that were expected but failed to cause a cutoff,
                        // regardless of whether the cutoff move is a capture or a quiet
                        let ch_penalty = HistoryScore::new(
                            ScorerParams::ch_penalty_base(&self.params)
                                + ScorerParams::ch_penalty_depth_factor(&self.params) * depth.v() as THistoryScore,
                        );
                        for &searched_capture in ch_searched_captures.as_slice() {
                            let (from, to, _) = searched_capture.into();
                            let capt_sq = searched_capture
                                .get_capture_sq()
                                .expect("only captures are pushed, so there should be a capt square.");
                            let moving_pt = pos.get_piece(from).piece_type();
                            let capt_pt = pos.get_piece(capt_sq).piece_type();
                            self.ch.update_for::<P>(moving_pt, to, capt_pt, -ch_penalty);
                        }

                        // reward capture history heuristic
                        if is_capture && !is_promo {
                            let ch_bonus = HistoryScore::new(
                                ScorerParams::ch_bonus_base(&self.params)
                                    + ScorerParams::ch_bonus_depth_factor(&self.params) * depth.v() as THistoryScore,
                            );
                            let capt_sq = m
                                .get_capture_sq()
                                .expect("we only get here if its a capture, which means it should also have a capt square. ");
                            let capt_pt = pos.get_piece(capt_sq).piece_type();
                            self.ch.update_for::<P>(moving_pt, to, capt_pt, ch_bonus);
                        }
                    }

                    // fail high
                    break;
                }
            }
            else {
                // fail low
            }

            curr += 1;

            // push any move whose statistic can be used to estimate a quiet moves score.
            // that includes killers and the hashmove.
            if !is_capture && !is_promo {
                hh_searched_quiets.push(m);
            }

            // captures that were searched without causing a cutoff, penalized if a later
            // move does.
            if is_capture && !is_promo {
                ch_searched_captures.push(m);
            }
        }

        self.tt.try_insert(TTEntry {
            key,
            depth,
            score: best_score.0,
            static_eval: static_eval.0,
            #[cfg(feature = "id-fhr")]
            threat: threat.0,
            bound: Bound::from_scores(orig_alpha, beta, best_score),
            mov: best_move,
        });

        best_score
    }
}

pub type HH = PieceHistories;

pub type CH = CaptureHistories;

pub type TT = TranspositionTable<TTEntry, TTReplace>;

pub type SS = SearchStack<SearchEntry>;

pub type Killers = RbSet<Move, 2>;
impl Copy for Killers {}

#[derive(Clone)]
pub struct TTEntry {
    key: zobrist::Hash,
    depth: Depth,
    score: AnyScore,
    static_eval: AnyScore,
    #[cfg(feature = "id-fhr")]
    threat: AnyScore,
    bound: Bound,
    mov: Move,
}

impl From<quiesce::TTEntry> for TTEntry {
    fn from(e: quiesce::TTEntry) -> Self {
        // todo: make sure there is no actual moving happening here and the compiler
        // should just inline the construction in the qsearch function from the
        // quiesce::TTEntry here.
        Self {
            key: e.key(),
            depth: e.depth(),
            score: e.score(),
            static_eval: e.static_eval(),
            #[cfg(feature = "id-fhr")]
            threat: scores::NULL,
            bound: e.bound(),
            mov: e.mov(),
        }
    }
}

const impl TTKey for TTEntry {
    fn key(&self) -> zobrist::Hash { self.key }
}

const impl TTScore for TTEntry {
    fn score(&self) -> AnyScore { self.score }
}

const impl TTMove for TTEntry {
    fn mov(&self) -> Move { self.mov }
}

const impl TTDepth for TTEntry {
    fn depth(&self) -> Depth { self.depth }
}

const impl TTBound for TTEntry {
    fn bound(&self) -> Bound { self.bound }
}

const impl data::TTStaticEval for TTEntry {
    fn static_eval(&self) -> AnyScore { self.static_eval }
    fn static_eval_mut(&mut self) -> &mut AnyScore { &mut self.static_eval }
}

const impl Default for TTEntry {
    fn default() -> Self {
        Self {
            key: zobrist::Hash::default(),
            depth: Depth::NONE,
            score: scores::NULL,
            static_eval: scores::NULL,
            #[cfg(feature = "id-fhr")]
            threat: scores::NULL,
            bound: Bound::None,
            mov: Move::null(),
        }
    }
}

#[derive(Default, Clone, Copy)]
pub struct TTReplace;

impl data::ReplacementStrategy for TTReplace {
    type Data = TTEntry;

    fn should_replace(old: &TTEntry, new: &TTEntry) -> bool {
        if old.depth == Depth::NONE {
            return true;
        }

        if new.depth == Depth::NONE {
            return false;
        }

        if new.depth > old.depth {
            return true;
        }

        if new.depth < old.depth {
            return false;
        }

        if new.bound == Bound::Exact && old.bound != Bound::Exact {
            return true;
        }

        false
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Bound {
    None,
    Exact,
    Lower,
    Upper,
}

impl Bound {
    pub fn from_scores<P: Perspective>(alpha: Score<P>, beta: Score<P>, score: Score<P>) -> Self {
        if score <= alpha {
            Self::Upper
        }
        else if score >= beta {
            Self::Lower
        }
        else {
            Self::Exact
        }
    }
}

#[derive(Default, Clone, Debug)]
pub struct SearchEntry {
    pub killers: Killers,
    pub phase: TaperValue,
    pub line: Box<Line>,
    pub se_excluded_move: Move,
}

pub const trait ScorerParams {
    fn hh_weight(&self) -> i32;
    fn total_weight(&self) -> i32 { 128 }
    /// Base penalty applied to the captures searched before a beta cutoff.
    fn ch_penalty_base(&self) -> THistoryScore;
    /// Per-depth increment of the capture-history penalty.
    fn ch_penalty_depth_factor(&self) -> THistoryScore;
    /// Base bonus applied to a capture causing a beta cutoff.
    fn ch_bonus_base(&self) -> THistoryScore;
    /// Per-depth increment of the capture-history bonus.
    fn ch_bonus_depth_factor(&self) -> THistoryScore;
    /// Divisor applied to the capture-history score during move ordering.
    fn ch_ordering_divisor(&self) -> MoveScore;
}

pub struct Scorer<'a, X: IParams> {
    pub tt_move: Move,
    pub killers: Killers,
    pub hh: &'a PieceHistories,
    pub ch: &'a CaptureHistories,
    pub color: Color,
    pub phase: TaperValue,
    pub params: X::Ref,
}

// no need to score hashmove, there's only 1
impl<X: IParams> ScoreStage<stages::YieldHashMove> for Scorer<'_, X> {
    #[inline(always)]
    fn score(&self, _pos: &Position, mov: Move) -> MoveScore {
        debug_assert!(mov == self.tt_move, "hashmove stage should only yield the tt move");
        0
    }
}

// captures and promos, classified by see and ordered by see and capture
// history.
impl<X: IParams> ScoreStage<stages::GenerateCapturesAndPromos> for Scorer<'_, X>
where
    X::Ref: ScorerParams,
{
    #[inline(always)]
    fn score(&self, pos: &Position, mov: Move) -> (CaptureClass, MoveScore) {
        let (from, to, flag) = mov.into();
        let pieces = pos.piece_info();
        let is_capture = flag.is_capture();
        let is_promo = flag.is_promo();

        // todo: should we score promo captures via ch here? gotta benchmark
        // probe capture scores in the history tables
        let ch_score = if let Some(capt_sq) = mov.get_capture_sq()
            && !is_promo
            && is_capture
        {
            let moving_pt = pieces.get_piece(from).piece_type();
            let capt_pt = pieces.get_piece(capt_sq).piece_type();
            self.ch.get(self.color, moving_pt, to, capt_pt).v() / self.params.ch_ordering_divisor()
        }
        else {
            0
        };

        // todo: currently see evaluates the promo values, but we don't need a
        // whole see for quiet promos, maybe that can be optimized...
        let see_score = ordering::see(pieces, mov, self.color);
        let class = if see_score >= 0 {
            CaptureClass::Good
        }
        else {
            CaptureClass::Bad
        };

        (class, see_score + ch_score)
    }
}

// score killer moves by their age
impl<X: IParams> ScoreStage<stages::YieldKillers> for Scorer<'_, X> {
    #[inline(always)]
    fn score(&self, _pos: &Position, mov: Move) -> MoveScore {
        let age = self.killers._position(&mov);
        debug_assert!(age.is_some(), "move in killer stage should be a killer move");

        // Safety: assert above
        let age = unsafe { age.unwrap_unchecked() };

        -(age as MoveScore)
    }
}

// score quiet moves by psqt diff or history heuristic
impl<X: IParams> ScoreStage<stages::GenerateQuiets> for Scorer<'_, X>
where
    X::Ref: ScorerParams,
{
    #[inline(always)]
    fn score(&self, pos: &Position, mov: Move) -> MoveScore {
        let (from, to, flag) = mov.into();
        let pieces = pos.piece_info();
        let piece = pieces.get_piece(from);
        let piece_type = piece.piece_type();

        let hh_score = self.hh.get(self.color, piece_type, to);
        let psqt_score = ordering::psqt(self.phase, piece_type, from, to, flag, self.color);

        // todo: interpolate by depth?
        // todo: interpolate by game phase?

        let hh_weight = self.params.hh_weight();
        let total_weight = self.params.total_weight();

        interpolate_i32(psqt_score as i32, hh_score.v() as i32, hh_weight, total_weight) as MoveScore
    }
}

fn uci_score(score: AnyScore) -> UciScore {
    if let Some(mate_score) = score.plies_til_mate() {
        let plies_til_mate = Ply::new(mate_score.v() as u16);
        let moves_til_mate = plies_til_mate.to_mate_score();
        if score.v() < 0 {
            UciScore::Mate(-moves_til_mate)
        }
        else {
            UciScore::Mate(moves_til_mate)
        }
    }
    else {
        let cp = Cp::from(score);
        UciScore::Centipawns(UciCp(cp))
    }
}

fn uci_info(depth: Depth, stats: &SearchStats, best_score: AnyScore, best_move: Move, search_time: Duration, pv: &Line) {
    let depth = UciArg::Some(UciDepth(depth));
    let seldepth = UciArg::<UciSeldepth>::None; // TODO
    let score = UciArg::Some(uci_score(best_score));
    let nodes = UciArg::Some(UciNodes(stats.nodes as usize));
    let nps = UciArg::Some(UciNps::from_nodes_and_time(stats.nodes, search_time));
    let currmove = UciArg::Some(UciCurrmove(best_move));
    let time = UciArg::Some(UciSearchtime(search_time));
    let pv = UciArg::Some(UciPv(pv));
    let string = UciArg::<String>::None;

    println!("info{currmove}{score}{nodes}{nps}{depth}{seldepth}{time}{pv}{string}");
}

pub fn uci_bestmove(best_move: Move, pv: &Line) {
    let ponder_move = UciArg::from(pv.get(1).copied().map(UciPondermove));
    println!("bestmove {best_move}{ponder_move}");
}

pub type DepthExt = FractionalDepth;
