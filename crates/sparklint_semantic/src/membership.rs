//! "Which values does this membership test hold, and is it negated?": ONE reading of
//! `col.isin(..)` and SQL `x [NOT] IN (..)`.
//!
//! - Python ([`SemanticModel::isin_test`]): the `isin` receiver and its items, read
//!   as pyspark reads them (one list / set argument is the item list; a tuple
//!   argument too) through [`SemanticModel::items_of`]: names holding a list,
//!   `*spread` arguments, later `append`s; `complete` when every item is known.
//!   Each item is asked [`SemanticModel::is_null`].
//! - SQL ([`crate::SqlText::memberships`]): the `IN` comparisons of the condition
//!   trees of `sql/clauses.rs`, a list (items split on its commas, each asked
//!   [`crate::null_value::sql_null`]) or a subquery.
//! - Polarity comes from the condition tree: a `NOT` operator (`x NOT IN (..)`) and
//!   the `NOT` / `~` nodes directly around the test ([`SemanticModel::negated_in`]);
//!   a test held in a name is negated when every use of the name reads it negated
//!   (`cond = ..isin(..)` then `filter(~cond)`, [`SemanticModel::held_negated`],
//!   through the condition tree's one-hop binding lookup). Only direct negations
//!   count: `~(a & col.isin(..))` can be true even when the test alone never is.
//!
//! COR001 (NULL items), ACT008 (collected items) and the `NOT IN (SELECT ..)` check
//! ask this module; they never walk items or tokens.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{Expr, Stmt, UnaryOp};
use ruff_text_size::{Ranged, TextRange};

use crate::condition::{Cond, Shape};
use crate::model::{BindingId, SemanticModel};
use crate::types::Ty;
use crate::values::{Hops, Item};

/// One membership test.
#[derive(Debug, Clone)]
pub struct Membership<'e> {
    /// Python: the `isin(..)` call (`None` for SQL text).
    pub expr: Option<&'e Expr>,
    /// The receiver is a Column ([`SemanticModel::column_operand`]) and the call
    /// has no keywords (SQL: always).
    pub column: bool,
    /// `IN (SELECT ..)`.
    pub subquery: bool,
    /// Some item is a NULL value.
    pub has_null: bool,
    /// Every item is known (no unknown spread, name or store).
    pub complete: bool,
    /// Python: the argument expressions the items come from (a `*spread`
    /// unwrapped): ACT008 asks whether one holds collected rows.
    pub sources: Vec<&'e Expr>,
    /// The test is negated (see the module docs).
    pub negated: bool,
}

impl<'a> SemanticModel<'a> {
    /// The `col.isin(..)` call `e` read alone (not negated; see
    /// [`Self::negated_in`] / [`Self::held_negated`] for its polarity).
    pub fn isin_test<'e>(&self, e: &'e Expr) -> Option<Membership<'e>>
    where
        'a: 'e,
    {
        let sc = self.spark_call_named(e, &["isin"])?;
        if !sc.is(Ty::Column, "isin") {
            return None;
        }
        let args = &sc.call.arguments.args;
        let mut items: Vec<&'e Expr> = Vec::new();
        let mut complete = true;
        let mut iterate =
            |x: &'e Expr, items: &mut Vec<&'e Expr>| match self.items_of(x, Hops::DEFAULT) {
                Some(found) => {
                    complete &= found.complete;
                    for i in found.items {
                        match i {
                            Item::Value(v) => items.push(v),
                            Item::Pair(..) => complete = false,
                        }
                    }
                }
                None => complete = false,
            };
        match args.as_slice() {
            // pyspark: one list / set argument is the item list.
            [one] if self.holds_list(one) => iterate(one, &mut items),
            _ => {
                for a in args {
                    match a {
                        Expr::Starred(s) => iterate(&s.value, &mut items),
                        other => items.push(other),
                    }
                }
            }
        }
        let sources = args
            .iter()
            .map(|a| match a {
                Expr::Starred(s) => &*s.value,
                other => other,
            })
            .collect();
        Some(Membership {
            expr: Some(e),
            column: self.column_operand(sc.receiver) && sc.call.arguments.keywords.is_empty(),
            subquery: false,
            has_null: items.iter().any(|i| self.is_null(i)),
            complete,
            sources,
            negated: false,
        })
    }

    /// `e` is a list / tuple / set literal, or a name every path of which holds one.
    fn holds_list(&self, e: &Expr) -> bool {
        let is_list = |x: &Expr| matches!(x, Expr::List(_) | Expr::Tuple(_) | Expr::Set(_));
        match e {
            Expr::Name(_) => self
                .values_of(e, Hops::DEFAULT)
                .is_some_and(|vs| !vs.is_empty() && vs.iter().all(|v| is_list(v))),
            _ => is_list(e),
        }
    }

    /// Whether the membership test `test` (an `isin(..)` call) is negated in the
    /// condition `root`, read by [`Self::condition`] (Column variables followed one
    /// hop): `Some(true)` under an odd number of `~` directly around it, `None` when
    /// the tree does not reach it.
    pub fn negated_in<'e>(&self, root: &'e Expr, test: &Expr) -> Option<bool>
    where
        'a: 'e,
    {
        negated_at(&self.condition(root), test, false)
    }

    /// Whether the test `test`, held by binding `b` (`cond = col.isin(..)`), is
    /// negated where it is read: every use of the name, with the `~` directly around
    /// it, read as a condition ([`Self::negated_in`]) gives `true`. `body` is the
    /// module the uses sit in.
    pub fn held_negated<'e>(&self, body: &'e [Stmt], test: &Expr, b: BindingId) -> bool
    where
        'a: 'e,
    {
        let uses: Vec<TextRange> = self.binding_uses(b).map(|u| u.range).collect();
        if uses.is_empty() {
            return false;
        }
        let mut w = UseRoots {
            uses: &uses,
            stack: Vec::new(),
            roots: Vec::new(),
        };
        w.visit_body(body);
        w.roots.len() == uses.len()
            && w.roots
                .iter()
                .all(|r| self.negated_in(r, test) == Some(true))
    }
}

/// The expression around each wanted name use, with the `~` directly around it.
struct UseRoots<'e, 'u> {
    uses: &'u [TextRange],
    stack: Vec<&'e Expr>,
    roots: Vec<&'e Expr>,
}

impl<'e> Visitor<'e> for UseRoots<'e, '_> {
    fn visit_expr(&mut self, e: &'e Expr) {
        if let Expr::Name(n) = e
            && self.uses.contains(&n.range)
        {
            let mut root = e;
            for p in self.stack.iter().rev() {
                match p {
                    Expr::UnaryOp(u) if u.op == UnaryOp::Invert => root = p,
                    _ => break,
                }
            }
            self.roots.push(root);
        }
        self.stack.push(e);
        visitor::walk_expr(self, e);
        self.stack.pop();
    }
}

/// Polarity of the node read from `test` below `c`, `not` = the direct negations
/// above `c` (an AND / OR in between resets them).
pub(crate) fn negated_at(c: &Cond, test: &Expr, not: bool) -> Option<bool> {
    match &c.shape {
        Shape::Not(x) => negated_at(x, test, !not),
        Shape::And(xs) | Shape::Or(xs) => xs.iter().find_map(|x| negated_at(x, test, false)),
        _ => c
            .expr
            .is_some_and(|e| e.range() == test.range())
            .then_some(not),
    }
}

#[cfg(test)]
mod tests {
    use crate::{NoSummaries, SemanticOptions, SqlText, build_model};
    use ruff_python_ast::visitor::{self, Visitor};
    use ruff_python_ast::{Expr, Stmt};
    use ruff_text_size::{Ranged, TextSize};

    const PRELUDE: &str = "from pyspark.sql import SparkSession\n\
        import pyspark.sql.functions as F\n\
        spark = SparkSession.builder.getOrCreate()\n\
        df = spark.table(\"t\")\n\
        NONE = None\n\
        VALS = [\"a\", None]\n\
        GROWN = [\"a\"]\n\
        GROWN.append(None)\n\
        def opaque(xs):\n    return xs\n";

    /// The first `isin` call of the first statement after the prelude: (has_null,
    /// complete, negated where it is read).
    fn py(src_tail: &str) -> (bool, bool, bool) {
        let src = format!("{PRELUDE}{src_tail}\n");
        let m = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(src.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        struct Find<'e>(Option<&'e Expr>);
        impl<'e> Visitor<'e> for Find<'e> {
            fn visit_expr(&mut self, e: &'e Expr) {
                if self.0.is_none()
                    && let Expr::Call(c) = e
                    && let Expr::Attribute(a) = &*c.func
                    && a.attr.as_str() == "isin"
                {
                    self.0 = Some(e);
                }
                visitor::walk_expr(self, e);
            }
        }
        let start = TextSize::of(PRELUDE);
        let first = m
            .body
            .iter()
            .find(|s| s.range().start() >= start)
            .expect("a statement after the prelude");
        let mut f = Find(None);
        f.visit_stmt(first);
        let call = f.0.expect("an isin call");
        let t = model.isin_test(call).expect("an isin test");
        let negated = match first {
            Stmt::Assign(a) => {
                let b = model.binding_at(a.targets[0].range()).expect("a binding");
                model.held_negated(&m.body, call, b)
            }
            Stmt::Expr(s) => model.negated_in(&s.value, call).expect("reached"),
            _ => panic!("unexpected statement"),
        };
        (t.has_null, t.complete, negated)
    }

    /// Python spellings: (has NULL item, complete, negated).
    #[test]
    fn python_spellings() {
        for (src, want) in [
            ("F.col(\"x\").isin(\"a\", None)", (true, true, false)),
            ("F.col(\"x\").isin([\"a\", None])", (true, true, false)),
            ("F.col(\"x\").isin(VALS)", (true, true, false)),
            ("F.col(\"x\").isin(*[\"a\", None])", (true, true, false)),
            ("F.col(\"x\").isin(*VALS)", (true, true, false)),
            ("F.col(\"x\").isin(\"a\", NONE)", (true, true, false)),
            ("F.col(\"x\").isin(\"a\", F.lit(None))", (true, true, false)),
            ("F.col(\"x\").isin(GROWN)", (true, true, false)),
            ("F.col(\"x\").isin(\"a\", \"b\")", (false, true, false)),
            ("F.col(\"x\").isin(*opaque(1))", (false, false, false)),
            ("~F.col(\"x\").isin(\"a\", None)", (true, true, true)),
            ("~(F.col(\"x\").isin(\"a\", None))", (true, true, true)),
            ("~~F.col(\"x\").isin(\"a\", None)", (true, true, false)),
            (
                "~(F.col(\"y\") & F.col(\"x\").isin(\"a\", None))",
                (true, true, false),
            ),
            (
                "cond = F.col(\"x\").isin(\"a\", None)\ndf.filter(~cond)",
                (true, true, true),
            ),
            (
                "cond = F.col(\"x\").isin(\"a\", None)\ndf.filter(~cond)\ndf.filter(cond)",
                (true, true, false),
            ),
            (
                "cond = F.col(\"x\").isin(\"a\", None)\ndf.filter(cond)",
                (true, true, false),
            ),
        ] {
            assert_eq!(py(src), want, "{src}");
        }
    }

    /// SQL spellings: (has NULL item, subquery, negated) per IN, in text order.
    #[test]
    fn sql_spellings() {
        let f = |text: &str| -> Vec<(bool, bool, bool)> {
            SqlText::new(text)
                .memberships()
                .iter()
                .map(|m| (m.has_null, m.subquery, m.negated))
                .collect()
        };
        assert_eq!(f("x IN (1, NULL)"), vec![(true, false, false)]);
        assert_eq!(f("x NOT IN (1, NULL)"), vec![(true, false, true)]);
        assert_eq!(f("NOT (x IN (1, NULL))"), vec![(true, false, true)]);
        assert_eq!(f("NOT x IN (1, NULL)"), vec![(true, false, true)]);
        assert_eq!(f("NOT (x NOT IN (1, NULL))"), vec![(true, false, false)]);
        assert_eq!(
            f("NOT (y = 1 AND x IN (1, NULL))"),
            vec![(true, false, false)]
        );
        assert_eq!(f("x IN (1, CAST(NULL AS INT))"), vec![(true, false, false)]);
        assert_eq!(f("x IN (1, NULL::int)"), vec![(true, false, false)]);
        assert_eq!(
            f("SELECT * FROM t WHERE NOT (x IN (SELECT y FROM u))"),
            vec![(false, true, true)]
        );
        assert_eq!(
            f("SELECT * FROM t WHERE x IN (SELECT y FROM u WHERE z NOT IN (1, NULL))"),
            vec![(false, true, false), (true, false, true)]
        );
        assert_eq!(f("x IN (1, NULLIF(a, 0))"), vec![(false, false, false)]);
    }
}
