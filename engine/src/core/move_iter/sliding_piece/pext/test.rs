use std::iter::once;

use chess::{magics::MagicGen, pext::PextTable};

use crate::core::{
    bitboard::map_bits,
    coordinates::squares,
    move_iter::{bishop::Bishop, rook::Rook},
};

#[test]
fn rook() { test::<Rook>(super::rook_pext()) }

#[test]
fn bishop() { test::<Bishop>(super::bishop_pext()) }

fn test<T: MagicGen>(table: &PextTable) {
    for sq in squares::A1..=squares::H8 {
        let full_blockers = T::relevant_occupancy(sq);
        let max_size = T::relevant_occupancy_num_combinations();
        let blockers = (0..max_size)
            .map(|x| map_bits(x, full_blockers))
            .take_while(|&x| x != full_blockers)
            .chain(once(full_blockers));

        for blockers in blockers {
            let compute = T::compute_attacks(sq, blockers);
            let lookup = table.get(sq).get(blockers);
            assert_eq!(compute, lookup, "sq: {}, blockers: {:?}", sq, blockers);
        }
    }
}
