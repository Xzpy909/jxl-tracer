//! The 27 ways in which blocks can be transformed.

use std::sync::OnceLock;

/// Number of different coefficient orders.
pub(super) const ORDERS: usize = 13;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Strategy(u8);

/// Width and height in blocks, coefficient order, quantisation table.
const PROPERTIES: [(u8, u8, u8, u8); 27] = [
    (1, 1, 0, 0),
    (1, 1, 1, 1),
    (1, 1, 1, 2),
    (1, 1, 1, 3),
    (2, 2, 2, 4),
    (4, 4, 3, 5),
    (1, 2, 4, 6),
    (2, 1, 4, 6),
    (1, 4, 5, 7),
    (4, 1, 5, 7),
    (2, 4, 6, 8),
    (4, 2, 6, 8),
    (1, 1, 1, 9),
    (1, 1, 1, 9),
    (1, 1, 1, 10),
    (1, 1, 1, 10),
    (1, 1, 1, 10),
    (1, 1, 1, 10),
    (8, 8, 7, 11),
    (4, 8, 8, 12),
    (8, 4, 8, 12),
    (16, 16, 9, 13),
    (8, 16, 10, 14),
    (16, 8, 10, 14),
    (32, 32, 11, 15),
    (16, 32, 12, 16),
    (32, 16, 12, 16),
];

impl Strategy {
    pub(super) fn new(index: i32) -> Option<Self> {
        (0..PROPERTIES.len() as i32).contains(&index).then_some(Strategy(index as u8))
    }

    pub(super) fn index(self) -> usize {
        self.0 as usize
    }

    /// Width and height in blocks.
    pub(super) fn size(self) -> (usize, usize) {
        let (w, h, ..) = PROPERTIES[self.index()];
        (w as usize, h as usize)
    }

    pub(super) fn order(self) -> usize {
        PROPERTIES[self.index()].2 as usize
    }

    pub(super) fn quant_table(self) -> usize {
        PROPERTIES[self.index()].3 as usize
    }
}

/// Shorter and longer side, in blocks, of the transforms that use a coefficient order.
fn order_size(order: usize) -> (usize, usize) {
    let strategy = PROPERTIES.iter().find(|p| p.2 as usize == order).unwrap_or(&PROPERTIES[0]);
    let (w, h) = (strategy.0 as usize, strategy.1 as usize);
    (w.min(h), w.max(h))
}

/// The coefficient order that applies unless the file changes it: a zigzag, but with the
/// coefficients that come from the low frequency image first.
pub(super) fn natural_order(order: usize) -> &'static [u16] {
    static ORDER_TABLES: [OnceLock<Vec<u16>>; ORDERS] = [const { OnceLock::new() }; ORDERS];
    ORDER_TABLES[order].get_or_init(|| {
        let (short, long) = order_size(order);
        let ratio = long / short;
        let side = long * 8;
        let mut out = vec![0; short * long * 64];
        let mut next = short * long;
        let mut visit = |mut x: usize, mut y: usize, swap: bool| {
            if swap {
                (x, y) = (y, x);
            }
            if y % ratio != 0 {
                return;
            }
            y /= ratio;
            let position = if x < long && y < short {
                y * long + x
            } else {
                next += 1;
                next - 1
            };
            out[position] = (y * side + x) as u16;
        };
        for i in 0..side {
            for j in 0..=i {
                visit(j, i - j, i % 2 == 1);
            }
        }
        for i in (0..side - 1).rev() {
            for j in 0..=i {
                visit(side - 1 - (i - j), side - 1 - j, i % 2 == 1);
            }
        }
        out
    })
}
