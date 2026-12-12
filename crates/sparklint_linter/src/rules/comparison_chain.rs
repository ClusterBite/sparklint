//! "How does Python evaluate this comparison over Columns, as written?": the token-
//! aware half of [`sparklint_semantic::comparison`], ONE reading for COR002 (chained
//! comparisons) and COR003 (`&` / `|` binding tighter than comparisons).
//!
//! [`read`] gives the semantic [`Comparison`] (links, which links Python converts to
//! bool, Column-ness per operand) plus the operands that are a bare `x & y` /
//! `x | y` ([`ColumnComparison::bitwise`], parentheses read from the file's tokens).
//! The two edit plans live here too: [`ColumnComparison::split_edits`] (COR002:
//! `(a < b) & (b < c)`) and [`ColumnComparison::regroup_edits`] (COR003: parenthesise
//! each comparison). Both only insert text, so comments and line breaks stay.
//! Rules ask this; they never classify operands or build chain edits themselves.

use ruff_python_ast::{self as ast, AnyNodeRef, Expr, Operator};
use ruff_text_size::{TextRange, TextSize};
use sparklint_semantic::comparison::Comparison;

use crate::checker::Checker;
use crate::diagnostic::Edit;
use crate::fix_text::FixText;

/// A comparison read with its source parentheses (see the module docs).
pub struct ColumnComparison<'e> {
    pub cmp: Comparison<'e>,
    /// Per operand: the unparenthesised `x & y` / `x | y` it is, if any
    /// (`1 < c < 5 & d` -> `5 & d`).
    pub bitwise: Vec<Option<&'e ast::ExprBinOp>>,
}

/// The comparison `c` (see the module docs).
pub fn read<'e>(ch: &Checker, c: &'e ast::ExprCompare) -> ColumnComparison<'e> {
    let bitwise = c.operands.iter().map(|o| bare_bitwise(ch, o, c)).collect();
    ColumnComparison {
        cmp: ch.model.comparison(c),
        bitwise,
    }
}

impl<'e> ColumnComparison<'e> {
    /// Some operand is a bare `x & y` / `x | y`.
    pub fn has_bitwise(&self) -> bool {
        self.bitwise.iter().any(Option::is_some)
    }

    /// COR002's plan: split the chain into parenthesised comparisons joined by `&`,
    /// repeating each middle operand. `None` when a middle operand spans lines.
    pub fn split_edits(&self, ch: &Checker) -> Option<Vec<Edit>> {
        let ft = ch.fix_text();
        let c = self.cmp.expr;
        let n = c.operands.len();
        let ranges: Vec<TextRange> = c.operands.iter().map(|o| ft.own_range(o, c)).collect();
        let middles = &ranges[1..n - 1];
        if middles.iter().any(|r| ft.spans_lines(*r)) {
            return None;
        }
        let mut edits = vec![Edit::insert(ranges[0].start(), "(")];
        for r in middles {
            edits.push(Edit::insert(r.end(), format!(") & ({}", ch.slice(*r))));
        }
        edits.push(Edit::insert(ranges[n - 1].end(), ")"));
        Some(edits)
    }

    /// COR003's plan: parenthesise `o0 op0 o1 op1 o2 …` split at the bare `&` / `|`
    /// operands. An operand already in its own parentheses keeps them (the new pair
    /// goes around it). A bitwise operand that is itself a tree
    /// (`a > 1 & (b < 2) | (c == 3)`) gives its first leaf to the comparison before
    /// it and its last leaf to the one after it; the leaves in between stay as they
    /// are, so the `&` / `|` tree keeps its shape. None for `in` / `is` chains:
    /// `(col in [1]) & x` still converts a Column to bool.
    pub fn regroup_edits(&self, ch: &Checker) -> Option<Vec<Edit>> {
        if !self.cmp.rich() {
            return None;
        }
        let ft = ch.fix_text();
        let c = self.cmp.expr;
        // Each group is the (start, end, atoms) of a run of comparison atoms.
        let mut groups: Vec<(TextSize, TextSize, usize)> = Vec::new();
        let mut cur: Option<(TextSize, TextSize, usize)> = None;
        let push = |cur: &mut Option<(TextSize, TextSize, usize)>, r: TextRange| {
            *cur = Some(match *cur {
                None => (r.start(), r.end(), 1),
                Some((s, _, n)) => (s, r.end(), n + 1),
            });
        };
        for (i, o) in c.operands.iter().enumerate() {
            match self.bitwise[i] {
                Some(b) => {
                    let mut leaves = Vec::new();
                    bitwise_leaves(ch, b, &mut leaves);
                    let (first, first_op) = leaves[0];
                    let (last, last_op) = leaves[leaves.len() - 1];
                    push(&mut cur, ft.own_range(first, first_op));
                    groups.extend(cur.take());
                    push(&mut cur, ft.own_range(last, last_op));
                }
                None => push(&mut cur, ft.own_range(o, c)),
            }
        }
        groups.extend(cur.take());
        let edits: Vec<Edit> = groups
            .into_iter()
            .filter(|&(_, _, n)| n > 1)
            .flat_map(|(s, e, _)| FixText::wrap_range(TextRange::new(s, e)))
            .collect();
        (!edits.is_empty()).then_some(edits)
    }
}

/// Whether `e` (an operand of `parent`, a comparison or a bitwise operation) is an
/// unparenthesised `a & b` / `a | b`.
fn bare_bitwise<'e>(
    ch: &Checker,
    e: &'e Expr,
    parent: impl Into<AnyNodeRef<'e>>,
) -> Option<&'e ast::ExprBinOp> {
    let Expr::BinOp(b) = e else { return None };
    if !matches!(b.op, Operator::BitAnd | Operator::BitOr) {
        return None;
    }
    // Parenthesised in the source (comments and line breaks inside the pair
    // included): `a > (1 & b)` is deliberate.
    (!ch.fix_text().is_parenthesized(e, parent)).then_some(b)
}

/// The leaves of a bare `&` / `|` tree in source order, each with the operation it
/// sits in (`1 & (b < 2) | (c == 3)` -> `1`, `(b < 2)`, `(c == 3)`). A parenthesised
/// operand is a leaf.
fn bitwise_leaves<'e>(
    ch: &Checker,
    b: &'e ast::ExprBinOp,
    out: &mut Vec<(&'e Expr, &'e ast::ExprBinOp)>,
) {
    for side in [&*b.left, &*b.right] {
        match bare_bitwise(ch, side, b) {
            Some(inner) => bitwise_leaves(ch, inner, out),
            None => out.push((side, b)),
        }
    }
}
