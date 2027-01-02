use crate::core::{
    color::colors,
    coordinates::squares,
    r#move::{Move, move_flags},
    move_iter::sliding_piece::magics,
    piece::{Piece, piece_type},
    position::Position,
    zobrist,
};

#[test]
fn same_position_same_key() {
    let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    magics::init();
    zobrist::init();

    let mut pos = Position::from_fen(fen).unwrap();

    use move_flags::*;
    use squares::*;

    let key_begin = pos.get_key();

    // make some moves
    pos.make_move(Move::new(G1, F3, QUIET), &mut ());
    pos.make_move(Move::new(G8, F6, QUIET), &mut ());

    // get back into the position
    pos.make_move(Move::new(F3, G1, QUIET), &mut ());
    pos.make_move(Move::new(F6, G8, QUIET), &mut ());

    let key_end = pos.get_key();

    assert_eq!(key_begin, key_end);
}

#[test]
fn move_piece_back_and_forth() {
    let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    magics::init();
    zobrist::init();

    let mut pos = Position::from_fen(fen).unwrap();

    use move_flags::*;
    use squares::*;

    let key_begin = pos.get_key();

    // make some moves
    pos.make_move(Move::new(G1, F3, QUIET), &mut ());

    // get back into the position
    pos.make_move(Move::new(F3, G1, QUIET), &mut ());

    let key_end = pos.get_key();

    assert_eq!(key_begin, key_end);
}

#[test]
fn move_piece_back_and_forth_hash_only() {
    magics::init();
    zobrist::init();

    use squares::*;

    let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    let pos = Position::from_fen(fen).unwrap();
    let key_begin = pos.get_key();

    let piece = Piece::from((colors::WHITE, piece_type::KNIGHT));
    let mut key = key_begin;
    key.move_piece_sq(G1, F3, piece);
    key.move_piece_sq(F3, G1, piece);

    let key_end = key;

    assert_eq!(key_begin, key_end);
}

#[test]
fn place_piece_and_remove_hash_only() {
    magics::init();
    zobrist::init();

    use squares::*;

    let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    let pos = Position::from_fen(fen).unwrap();
    let key_begin = pos.get_key();

    let piece = Piece::from((colors::WHITE, piece_type::KNIGHT));
    let mut key = key_begin;
    key.toggle_piece_sq(G1, piece);
    key.toggle_piece_sq(G1, piece);

    let key_end = key;

    assert_eq!(key_begin, key_end);
}

#[test]
fn place_piece_and_remove_nested_hash_only() {
    magics::init();
    zobrist::init();

    use squares::*;

    let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    let pos = Position::from_fen(fen).unwrap();
    let key_begin = pos.get_key();

    let piece = Piece::from((colors::WHITE, piece_type::KNIGHT));
    let mut key = key_begin;
    key.toggle_piece_sq(G1, piece);
    assert_ne!(key_begin, key);
    key.toggle_piece_sq(F3, piece);
    assert_ne!(key_begin, key);
    key.toggle_piece_sq(F3, piece);
    assert_ne!(key_begin, key);
    key.toggle_piece_sq(G1, piece);

    let key_end = key;

    assert_eq!(key_begin, key_end);
}

#[test]
fn place_piece_and_remove_out_of_order_hash_only() {
    magics::init();
    zobrist::init();

    use squares::*;

    let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    let pos = Position::from_fen(fen).unwrap();
    let key_begin = pos.get_key();

    let piece = Piece::from((colors::WHITE, piece_type::KNIGHT));
    let mut key = key_begin;
    key.toggle_piece_sq(G1, piece);
    assert_ne!(key_begin, key);
    key.toggle_piece_sq(F3, piece);
    assert_ne!(key_begin, key);
    key.toggle_piece_sq(G1, piece);
    assert_ne!(key_begin, key);
    key.toggle_piece_sq(F3, piece);

    let key_end = key;
    assert_eq!(key_begin, key_end);
}

#[test]
fn incremental_key_matches_recomputed() {
    magics::init();
    zobrist::init();
    let mut pos = Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
    use move_flags::*;
    use squares::*;
    pos.make_move(Move::new(G1, F3, QUIET), &mut ());
    assert_eq!(pos.get_key(), zobrist::Hash::from(&pos));
    pos.make_move(Move::new(E7, E5, DOUBLE_PAWN_PUSH), &mut ());
    assert_eq!(pos.get_key(), zobrist::Hash::from(&pos));
}

#[test]
fn hasher_keys_are_the_hashable_ones() {
    // 12 pieces on 64 squares, 8 en passant files, 16 castling rights, side to move.
    assert_eq!(zobrist::Hasher::new(0).keys().count(), 12 * 64 + 8 + 16 + 1);
}

#[test]
fn incremental_key_matches_recomputed_in_random_playouts() {
    use crate::core::r#move::MoveList;
    use rand::{Rng, SeedableRng, rngs::SmallRng};

    magics::init();
    zobrist::init();

    let mut rng = SmallRng::seed_from_u64(0);
    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
    ] {
        for _ in 0..100 {
            let mut pos = Position::from_fen(fen).unwrap();
            let mut moves_played = vec![];
            for _ in 0..60 {
                let moves = pos.collect_legals(MoveList::new());
                if moves.is_empty() {
                    break;
                }
                let mov = moves.as_slice()[rng.random_range(0..moves.len() as usize)];
                pos.make_move(mov, &mut ());
                moves_played.push(mov);
                assert_eq!(pos.get_key(), zobrist::Hash::from(&pos), "fen: {fen}, moves: {moves_played:?}");
            }
        }
    }
}
