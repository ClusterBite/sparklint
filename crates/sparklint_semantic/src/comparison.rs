//! "How does Python evaluate this comparison over Columns?": ONE reading of a
//! comparison (`a < b`, a chain `1 < c < 5`) for the chain and precedence rules and
//! for the condition tree ([`crate::condition`]).
//!
//! - [`Comparison::links`]: Python pairs `o0 op0 o1 op1 o2` as `(o0 op0 o1)`,
//!   `(o1 op1 o2)` and joins them with `and`, so it converts every link but the last
//!   to bool ([`Comparison::converted`]).
//! - Column-ness of each operand: the Column policy of [`crate::column_bool`]
//!   ([`SemanticModel::column_operand`]), a Column at any confidence, also when only
//!   its use types it (`frame.a` on a parameter `frame` used as a DataFrame). A
//!   chain shape is a bug for any Column.
//! - [`Comparison::raises`]: a rich chain (`<`, `<=`, `>`, `>=`, `==`, `!=`) with a
//!   Column in a converted link raises when Python runs it; a chain with `in` / `is`
//!   is another mistake.
//!
//! Where the source parentheses matter (a bare `x & y` operand, the edit plans that
//! split or regroup a chain) the linter's `rules/comparison_chain.rs` reads the same
//! [`Comparison`] together with the file's tokens.

use ruff_python_ast::{self as ast, CmpOp, Expr};

use crate::model::SemanticModel;

/// One comparison link: `left op right`.
#[derive(Debug, Clone, Copy)]
pub struct Link<'e> {
    pub left: &'e Expr,
    pub op: CmpOp,
    pub right: &'e Expr,
}

/// A comparison as Python evaluates it (see the module docs).
#[derive(Debug, Clone)]
pub struct Comparison<'e> {
    pub expr: &'e ast::ExprCompare,
    /// The links in source order (one per operator).
    pub links: Vec<Link<'e>>,
    /// Per operand: it is a Column ([`SemanticModel::column_operand`]).
    pub column: Vec<bool>,
}

impl Comparison<'_> {
    /// More than one link (`1 < c < 5`).
    pub fn chained(&self) -> bool {
        self.links.len() > 1
    }

    /// Every link is a rich comparison (`<`, `<=`, `>`, `>=`, `==`, `!=`).
    pub fn rich(&self) -> bool {
        self.links.iter().all(|l| rich_op(l.op))
    }

    /// Python converts link `i` to bool (every link but the last).
    pub fn converted(&self, i: usize) -> bool {
        i + 1 < self.links.len()
    }

    /// Link `i` has a Column side, so (rich) it gives a Column.
    pub fn column_link(&self, i: usize) -> bool {
        self.column[i] || self.column[i + 1]
    }

    /// Some operand is a Column.
    pub fn any_column(&self) -> bool {
        self.column.iter().any(|&c| c)
    }

    /// A rich chain converts a Column to bool: running it raises.
    pub fn raises(&self) -> bool {
        self.rich() && (0..self.links.len()).any(|i| self.converted(i) && self.column_link(i))
    }

    /// Every link gives a Column (so `&` between them combines Columns).
    pub fn every_link_column(&self) -> bool {
        (0..self.links.len()).all(|i| self.column_link(i))
    }
}

/// A rich comparison operator: on a Column it gives a Column.
pub fn rich_op(op: CmpOp) -> bool {
    matches!(
        op,
        CmpOp::Lt | CmpOp::LtE | CmpOp::Gt | CmpOp::GtE | CmpOp::Eq | CmpOp::NotEq
    )
}

impl SemanticModel<'_> {
    /// The comparison `c` as Python evaluates it (see the module docs).
    pub fn comparison<'e>(&self, c: &'e ast::ExprCompare) -> Comparison<'e> {
        let links = c
            .ops
            .iter()
            .zip(c.operands.windows(2))
            .map(|(op, lr)| Link {
                left: &lr[0],
                op: *op,
                right: &lr[1],
            })
            .collect();
        let column = c.operands.iter().map(|o| self.column_operand(o)).collect();
        Comparison {
            expr: c,
            links,
            column,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_text_size::TextSize;

    const PRELUDE: &str = "from pyspark.sql import DataFrame\n\
        import pyspark.sql.functions as F\n\
        def go(df: DataFrame, frame, low):\n    \
        frame = frame.withColumn(\"z\", frame.a)\n    \
        x = ";

    /// One row per chain shape: (expression, chained, rich, Column per operand, raises).
    #[test]
    fn shapes() {
        #[rustfmt::skip]
        let cases: &[(&str, bool, bool, &[bool], bool)] = &[
            ("1 < F.col(\"a\") < 5", true, true, &[false, true, false], true),
            ("F.col(\"a\") > 1", false, true, &[true, false], false),
            // usage-typed Column (a parameter frame used as a DataFrame): same verdict
            ("1 < frame.a < 5", true, true, &[false, true, false], true),
            ("1 < 2 < F.col(\"a\")", true, true, &[false, false, true], false),
            ("1 < low < 5", true, true, &[false, false, false], false),
            ("F.col(\"a\") == F.col(\"b\") == F.col(\"c\")", true, true, &[true, true, true], true),
            ("F.col(\"a\") in [1] in [True]", true, false, &[true, false, false], false),
            ("F.col(\"a\") is None is None", true, false, &[true, false, false], false),
            ("0 <= df.x <= 10 <= low", true, true, &[false, true, false, false], true),
        ];
        let mut bad = Vec::new();
        for (body, chained, rich, column, raises) in cases {
            let src = format!("{PRELUDE}{body}\n");
            let m = ruff_python_parser::parse_module(&src)
                .expect("valid test source")
                .into_syntax();
            let model = build_model(
                &m,
                TextSize::of(src.as_str()),
                SemanticOptions::default(),
                &NoSummaries,
            );
            let ruff_python_ast::Stmt::FunctionDef(f) = m.body.last().expect("def") else {
                panic!("no def");
            };
            let ruff_python_ast::Stmt::Assign(a) = f.body.last().expect("assign") else {
                panic!("no assign");
            };
            let ruff_python_ast::Expr::Compare(c) = &*a.value else {
                panic!("not a comparison: {body}");
            };
            let k = model.comparison(c);
            let got = (k.chained(), k.rich(), k.column.clone(), k.raises());
            if got != (*chained, *rich, column.to_vec(), *raises) {
                bad.push(format!("{body}: got {got:?}"));
            }
        }
        assert!(bad.is_empty(), "mismatches:\n{}", bad.join("\n"));
    }
}
