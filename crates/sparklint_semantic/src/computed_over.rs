//! "Over which rows is this Column expression computed?" A Column is only a recipe:
//! `F.row_number().over(w)` costs what the frame it is put into costs.
//!
//! ```text
//! model.computed_over(e)        // -> [InputRows { facts, multiplied }], one per place
//! model.sql_window_rows(call)   // -> [(SqlWindow, [InputRows])], the windows in SQL text
//! ```
//!
//! A place is a frame step the Column is an argument of: `df.withColumn("n", <here>)` is
//! computed over the rows of `df`. A Column held in a name has one place per use, also
//! through further names (`x = rn.alias("n")`) and through a list or dict written out in
//! the code (`cols = ["k", rn]`, `df.select(*cols)`). A use that is no such place (a
//! `return`, an argument of some other function, an `append`) is a place with unknown
//! rows ([`InputRows::UNKNOWN`]), so a rule that takes the least small place keeps
//! reporting it.
//!
//! The model has no parent links: the frame steps are recorded by the builder, and a use
//! is found by its range inside a step's arguments. The uses of a name are complete only
//! once the walk is finished: rules ask this, type inference must not.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr};
use ruff_text_size::{Ranged, TextRange};

use crate::chain::Walk;
use crate::facts::Facts;
use crate::model::{BindingId, BindingKind, ScopeKind, SemanticModel};
use crate::size::Size;
use crate::spark_call::attribute_call;
use crate::sql::{SqlSiteKind, SqlWindow};
use crate::transform::{self, Rows, Transform};
use crate::types::Ty;

/// The rows one evaluation of a Column runs over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputRows {
    pub facts: Facts,
    /// A step after the row bound may make many rows of one (`limit(1)`, then
    /// `F.explode(..)`): the bound says how much is read, not how many rows there are.
    pub multiplied: bool,
}

impl InputRows {
    /// Nothing is known about the rows.
    pub const UNKNOWN: InputRows = InputRows {
        facts: Facts::NONE,
        multiplied: false,
    };

    pub fn size(&self) -> Size {
        Size::of(&self.facts)
    }

    /// The query itself cuts the rows down to at most `max` ([`Size::cut_to_few`]). A
    /// `limit(n)` whose `n` is not in the code counts, as in every size question.
    pub fn cut_to(&self, max: u64) -> bool {
        !self.multiplied
            && self.size().cut_to_few()
            && self
                .size()
                .rows()
                .is_some_and(|n| n <= max || n == u64::MAX)
    }

    /// The rows are written out in the code ([`Size::written_out`]).
    pub fn written_out(&self) -> bool {
        !self.multiplied && self.size().written_out()
    }
}

impl<'a> SemanticModel<'a> {
    /// The rows the Column expression `e` is computed over, one answer per place it is
    /// put into (never empty). For a step that takes SQL text itself
    /// (`df.selectExpr("..")`) the rows of its receiver.
    pub fn computed_over(&self, e: &Expr) -> Vec<InputRows> {
        if let Some(step) = self.frame_steps.get(&e.range()) {
            return vec![self.step_rows(step)];
        }
        let mut out = Vec::new();
        self.places(e.range(), false, &mut Vec::new(), &mut out);
        if out.is_empty() || out.contains(&InputRows::UNKNOWN) {
            // One unknown place decides.
            return vec![InputRows::UNKNOWN];
        }
        out
    }

    /// Every window in the SQL text call `e` passes to Spark (`F.expr(..)`,
    /// `df.selectExpr(..)`, `spark.sql(..)`), in text order, with the rows it runs over:
    /// what its query block's `FROM` gives, or in a fragment without a query the rows the
    /// Column is computed over ([`Self::computed_over`]).
    pub fn sql_window_rows(&self, e: &Expr) -> Vec<(SqlWindow, Vec<InputRows>)> {
        let mut base = None;
        let mut out = Vec::new();
        for site in self.sql_sites(e) {
            let Some(text) = &site.text else { continue };
            for w in text.window_inputs() {
                let rows = match w.block {
                    Some(q) => vec![InputRows {
                        facts: self.query_facts(&q, Facts::NONE),
                        multiplied: w.multiplied,
                    }],
                    None if site.kind == SqlSiteKind::Query => vec![InputRows::UNKNOWN],
                    None => base.get_or_insert_with(|| self.computed_over(e)).clone(),
                };
                out.push((w.window, rows));
            }
        }
        out
    }

    /// Collect the places of the expression at `at`: the innermost frame step around it,
    /// and every use of the names that hold it inside that step (or anywhere, without a
    /// step). `held`: it is a use of a name, not the Column as written.
    fn places(
        &self,
        at: TextRange,
        held: bool,
        seen: &mut Vec<BindingId>,
        out: &mut Vec<InputRows>,
    ) {
        let step = self
            .frame_steps
            .values()
            .filter(|c| c.arguments.range.contains_range(at) && !self.is_function(c))
            .min_by_key(|c| c.range().len());
        let mut placed = false;
        for (i, b) in self.bindings.iter().enumerate() {
            let Some(value) = b.value.filter(|v| v.range().contains_range(at)) else {
                continue;
            };
            if !matches!(
                b.kind,
                BindingKind::Assign | BindingKind::AnnAssign | BindingKind::Walrus
            ) || step.is_some_and(|s| !s.arguments.range.contains_range(value.range()))
            {
                continue;
            }
            placed = true;
            let id = i as BindingId;
            if seen.contains(&id) {
                continue;
            }
            seen.push(id);
            // A name other code can read: a class attribute, a `global`, a value also
            // stored on an object or in a container.
            if self.scope(b.scope).kind == ScopeKind::Class
                || self.global_writes.contains(&b.name)
                || self.stored_values.contains(&value.range())
                || !self.hands_on([value], at, true)
            {
                return out.push(InputRows::UNKNOWN);
            }
            for u in self.binding_uses(id) {
                self.places(u.range, true, seen, out);
                if out.last() == Some(&InputRows::UNKNOWN) {
                    return;
                }
            }
        }
        out.extend(match step {
            Some(s) if self.hands_on(arguments(s), at, held) => Some(self.step_rows(s)),
            None if placed => None,
            _ => Some(InputRows::UNKNOWN),
        });
    }

    /// The rows of the frame the step `c` is called on.
    fn step_rows(&self, c: &ast::ExprCall) -> InputRows {
        let Expr::Attribute(a) = &*c.func else {
            return InputRows::UNKNOWN;
        };
        let facts = self.frame_facts(&a.value);
        InputRows {
            facts,
            multiplied: facts.bounded.is_some() && self.multiplied(&a.value),
        }
    }

    /// A step between the frame `e` and its last row bound may make several rows of one:
    /// an `explode(..)` in a projection, a Python function over whole batches.
    fn multiplied(&self, e: &Expr) -> bool {
        let steps = self.chain(e, Walk::DEFAULT, &mut |e| {
            let (_, recv, m) = attribute_call(e)?;
            let row = self.step_row(recv, m)?;
            // Below a limit or an aggregate the row count starts anew.
            (row.combine.is_none() && !matches!(row.rows, Rows::Limit | Rows::Aggregate))
                .then_some(recv)
        });
        steps.any_step(&mut |e| {
            attribute_call(e).is_some_and(|(c, recv, m)| {
                // One value per item, whatever it runs.
                let one_each = |r: &Transform| r.narrow.is_some();
                (self.step_row(recv, m)).is_some_and(|r| r.python && !one_each(r))
                    || (m != "agg" && self.projection(m, c).is_some_and(|p| p.makes_rows(self)))
            })
        })
    }

    /// What the step `recv.<m>(..)` does: a DataFrame's, or an RDD's on the way to a frame
    /// (`frame.rdd.flatMap(read).toDF()`).
    fn step_row(&self, recv: &Expr, m: &str) -> Option<&'static Transform> {
        match self.ty_of(recv).ty {
            Ty::Rdd => transform::row(Ty::Rdd, m).or_else(|| transform::frame_row(m)),
            _ => transform::frame_row(m),
        }
    }

    /// `F.replace(..)`, `F.filter(..)`: a function named like a frame step.
    fn is_function(&self, c: &ast::ExprCall) -> bool {
        self.qualified_name(&c.func)
            .is_some_and(|q| q.starts_with("pyspark.sql.functions."))
    }

    /// The Column at `at`, somewhere inside `roots`, is part of what they hand on. Written
    /// in place it is, unless it sits in a step of another frame
    /// (`F.lit(big.agg(<here>).first()[0])`). `held` in a name, only through Column
    /// functions, operators and written-out containers: what another function does with
    /// it is not known.
    fn hands_on<'e>(
        &self,
        roots: impl IntoIterator<Item = &'e Expr>,
        at: TextRange,
        held: bool,
    ) -> bool {
        let mut w = Way {
            model: self,
            at,
            held,
            ok: true,
        };
        for r in roots {
            w.visit_expr(r);
        }
        w.ok
    }
}

/// The argument values of a call.
fn arguments(c: &ast::ExprCall) -> impl Iterator<Item = &Expr> {
    let a = &c.arguments;
    a.args.iter().chain(a.keywords.iter().map(|k| &k.value))
}

/// The walk down to one expression ([`SemanticModel::hands_on`]).
struct Way<'m, 'a> {
    model: &'m SemanticModel<'a>,
    at: TextRange,
    held: bool,
    ok: bool,
}

impl Way<'_, '_> {
    /// What the call `c` does with the Column in its arguments leaves a Column computed
    /// over the same rows.
    fn call(&self, c: &ast::ExprCall) -> bool {
        let m = self.model;
        if let Expr::Attribute(a) = &*c.func {
            match m.ty_of(&a.value).ty {
                Ty::Column => return true,
                Ty::DataFrame | Ty::GroupedData => return false,
                _ => {}
            }
        }
        !self.held || m.is_function(c) || m.ty_of(&c.func).ty == Ty::Udf
    }
}

impl<'e> Visitor<'e> for Way<'_, '_> {
    fn visit_expr(&mut self, e: &'e Expr) {
        if !self.ok || !e.range().contains_range(self.at) || e.range() == self.at {
            return;
        }
        self.ok = match e {
            Expr::Call(c) => !c.arguments.range.contains_range(self.at) || self.call(c),
            Expr::Attribute(_)
            | Expr::BinOp(_)
            | Expr::BoolOp(_)
            | Expr::Compare(_)
            | Expr::Dict(_)
            | Expr::DictComp(_)
            | Expr::Generator(_)
            | Expr::If(_)
            | Expr::List(_)
            | Expr::ListComp(_)
            | Expr::Named(_)
            | Expr::Starred(_)
            | Expr::Subscript(_)
            | Expr::Tuple(_)
            | Expr::UnaryOp(_) => true,
            _ => !self.held,
        };
        visitor::walk_expr(self, e);
    }

    /// `[f(c) for c in cols]`: what happens to each item is not followed.
    fn visit_comprehension(&mut self, c: &'e ast::Comprehension) {
        self.ok &= !self.held || !c.range.contains_range(self.at);
        visitor::walk_comprehension(self, c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_text_size::TextSize;

    const PRELUDE: &str = "from pyspark.sql import SparkSession, Window, functions as F\n\
        spark = SparkSession.builder.getOrCreate()\n\
        df = spark.table('t')\n\
        few = df.limit(10)\n\
        w = Window.orderBy('d')\n";

    /// The first `.over(..)` or SQL text call of a source.
    struct First<'a>(Option<&'a Expr>);
    impl<'a> Visitor<'a> for First<'a> {
        fn visit_expr(&mut self, e: &'a Expr) {
            visitor::walk_expr(self, e);
            if let Some((_, _, "over" | "expr" | "selectExpr" | "sql")) = attribute_call(e)
                && self.0.is_none()
            {
                self.0 = Some(e);
            }
        }
    }

    /// The row bound of each place, `?` without one, `*` when multiplied.
    fn places(src: &str) -> String {
        let src = format!("{PRELUDE}{src}\n");
        let m = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(&*src),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let mut f = First(None);
        f.visit_body(&m.body);
        let e = f.0.expect("a Column");
        let sql = model.sql_window_rows(e);
        let rows = match sql.into_iter().next() {
            Some((_, rows)) => rows,
            None => model.computed_over(e),
        };
        let shown = rows.iter().map(|r| {
            let n = r.facts.bounded.map_or("?".to_string(), |n| match n {
                u64::MAX => "n".to_string(),
                n => n.to_string(),
            });
            n + if r.multiplied { "*" } else { "" }
        });
        shown.collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn table() {
        for (src, want) in [
            // written in the step
            ("few.withColumn('n', F.rank().over(w))", "10"),
            ("df.withColumn('n', F.rank().over(w))", "?"),
            ("few.withColumns({'n': F.rank().over(w) + 1})", "10"),
            ("few.select('a', F.rank().over(w).alias('n'))", "10"),
            ("few.withColumn('n', helper(F.rank().over(w)))", "10"),
            ("df.limit(k).select(F.rank().over(w))", "n"),
            ("few.select(F.replace(F.rank().over(w), 'a'))", "10"),
            // the step of another frame
            (
                "few.withColumn('n', F.lit(df.select(F.rank().over(w)).first()[0]))",
                "?",
            ),
            (
                "few.withColumn('n', F.lit(df.agg(F.rank().over(w)).first()[0]))",
                "?",
            ),
            // held in a name: one place per use
            ("rn = F.rank().over(w)\nfew.withColumn('n', rn)", "10"),
            (
                "rn = F.rank().over(w)\nfew.withColumn('n', rn)\ndf.limit(5).select(rn)",
                "10 5",
            ),
            (
                "rn = F.rank().over(w)\nfew.withColumn('n', rn)\ndf.select(rn)",
                "?",
            ),
            (
                "rn: object = F.rank().over(w)\nfew.select(F.coalesce(rn, F.lit(0)).alias('n'))",
                "10",
            ),
            (
                "rn = F.rank().over(w)\ntop = (rn + 1).alias('n')\nfew.select(top)",
                "10",
            ),
            (
                "rn = F.rank().over(w)\ndef f():\n    return few.select(rn)",
                "10",
            ),
            (
                "if a:\n    rn = F.rank().over(w)\nelse:\n    rn = F.lit(1)\nfew.select(rn)",
                "10",
            ),
            (
                "rn = F.rank().over(w)\nfor i in x:\n    rn = rn + 1\nfew.select(rn)",
                "10 10",
            ),
            ("few.select(rn := F.rank().over(w))", "10"),
            ("few.select(rn := F.rank().over(w))\ndf.select(rn)", "?"),
            ("a = b = F.rank().over(w)\nfew.select(a)\ndf.select(b)", "?"),
            // a use that is no step
            ("rn = F.rank().over(w)", "?"),
            ("rn = F.rank().over(w)\nfew.select(rn)\nsave(rn)", "?"),
            ("rn = F.rank().over(w)\nfew.select(helper(rn))", "?"),
            (
                "def f():\n    rn = F.rank().over(w)\n    few.select(rn)\n    return rn",
                "?",
            ),
            (
                "rn = F.rank().over(w)\nxs = []\nxs.append(rn)\nfew.select(rn)",
                "?",
            ),
            ("rn = helper(F.rank().over(w))\nfew.select(rn)", "?"),
            ("rn = lambda: F.rank().over(w)\nfew.select(rn())", "?"),
            // read from elsewhere
            (
                "class C:\n    rn = F.rank().over(w)\n    x = few.select(rn)",
                "?",
            ),
            (
                "def f():\n    global rn\n    rn = F.rank().over(w)\n    few.select(rn)",
                "?",
            ),
            ("o.rn = rn = F.rank().over(w)\nfew.select(rn)", "?"),
            ("o.rn = F.rank().over(w)", "?"),
            // lists and dicts written out
            (
                "cols = ['k', F.rank().over(w)]\nfew.select(*cols)\nfew.select(cols)",
                "10 10",
            ),
            (
                "cols = {'n': F.rank().over(w)}\nfew.withColumns(cols)",
                "10",
            ),
            (
                "cols = ['k', F.rank().over(w)]\nfew.select(*cols)\ndf.select(*cols)",
                "?",
            ),
            (
                "cols = ['k', F.rank().over(w)]\ncols.append('a')\nfew.select(*cols)",
                "?",
            ),
            (
                "cols = [F.rank().over(w)]\nfew.select(*[f(c) for c in cols])",
                "?",
            ),
            // rows made after the bound
            (
                "df.limit(1).select(F.explode('x').alias('x')).select(F.rank().over(w))",
                "n*",
            ),
            (
                "e = df.limit(1).withColumn('x', F.explode('x'))\ne.select(F.rank().over(w))",
                "n*",
            ),
            (
                "df.select(F.explode('x').alias('x')).limit(5).select(F.rank().over(w))",
                "5",
            ),
            // SQL text
            (
                "few.selectExpr('collect_list(x) OVER (ORDER BY d) AS l')",
                "10",
            ),
            (
                "rn = F.expr('rank() OVER (ORDER BY d)')\nfew.select(rn)",
                "10",
            ),
            (
                "rn = F.expr('rank() OVER (ORDER BY d)')\nfew.select(rn)\ndf.select(rn)",
                "?",
            ),
            (
                "few.selectExpr('(SELECT max(r) FROM (SELECT rank() OVER (ORDER BY d) r FROM t))')",
                "?",
            ),
            (
                "spark.sql('SELECT rank() OVER (ORDER BY d) FROM (SELECT * FROM t LIMIT 7)')",
                "7",
            ),
            (
                "spark.sql('SELECT rank() OVER (ORDER BY d) FROM t LIMIT 7')",
                "?",
            ),
            (
                "spark.sql('SELECT rank() OVER (ORDER BY x) FROM (SELECT explode(xs) x FROM (SELECT * FROM t LIMIT 1))')",
                "n*",
            ),
        ] {
            assert_eq!(places(src), want, "{src}");
        }
    }

    #[test]
    fn cut_to() {
        let rows = |bounded, local, multiplied| InputRows {
            facts: Facts {
                bounded,
                local,
                ..Facts::NONE
            },
            multiplied,
        };
        for (r, want) in [
            (rows(Some(10), false, false), true),
            (rows(Some(100), false, false), true),
            (rows(Some(101), false, false), false),
            (rows(Some(u64::MAX), false, false), true),
            (rows(None, false, false), false),
            (rows(Some(10), true, false), false),
            (rows(Some(1), false, true), false),
        ] {
            assert_eq!(r.cut_to(100), want, "{r:?}");
        }
    }
}
