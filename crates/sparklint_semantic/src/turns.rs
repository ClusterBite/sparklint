//! What makes the job of one loop turn differ from the job of the turn before?
//!
//! [`SemanticModel::turn_of`] follows the names a frame is made from through the loop
//! body, functions handed to Spark included (`data.map(lambda p: closest(p, centers))`).
//! ACT005 words its advice by the answer: items of one frame go into one `groupBy`,
//! columns into one `select`, and steps that build on each other into neither.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{Expr, ExprName};
use ruff_text_size::{Ranged, TextSize};
use rustc_hash::FxHashSet;

use crate::columns::{column_items, reads_frame_columns};
use crate::model::{BindingId, LoopInfo, SemanticModel};
use crate::types::Ty;
use crate::values::Put;

/// The answer of [`SemanticModel::turn_of`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Turn {
    /// The loop's item is a column: `df.select(c)`, `F.col(c)`, `df[c]`, or an item of
    /// `df.columns`.
    Column,
    /// The turn needs what the turn before computed (k-means, gradient descent,
    /// PageRank): a value of a Spark job, or a frame made from itself.
    Step,
    /// Another item, or nothing that is known.
    Other,
}

impl<'a> SemanticModel<'a> {
    /// What the frame `frame`, read in the body of the loop `l`, changes with.
    pub fn turn_of(&self, l: &LoopInfo, frame: &Expr) -> Turn {
        let mut w = Walk {
            model: self,
            l,
            late: false,
            path: Vec::new(),
            seen: FxHashSet::default(),
            item: false,
            column: false,
            step: false,
        };
        w.visit_expr(frame);
        match w {
            Walk { column: true, .. } => Turn::Column,
            Walk { item: true, .. } => Turn::Other,
            Walk { step: true, .. } => Turn::Step,
            _ => Turn::Other,
        }
    }
}

struct Walk<'m, 'a> {
    model: &'m SemanticModel<'a>,
    l: &'m LoopInfo,
    /// What is read now was made in the turn before.
    late: bool,
    /// The bindings being followed.
    path: Vec<BindingId>,
    seen: FxHashSet<(BindingId, bool)>,
    item: bool,
    column: bool,
    step: bool,
}

impl<'a> Walk<'_, 'a> {
    /// Reads a value made in the body at `made` for a read at `at`.
    fn follow(&mut self, value: &'a Expr, made: TextSize, at: TextSize) {
        let late = self.late;
        self.late |= made > at;
        self.visit_expr(value);
        self.late = late;
    }

    fn name(&mut self, n: &ExprName, column: bool) {
        let model = self.model;
        for &id in model.reaching(n) {
            let b = model.binding(id);
            if b.stmt_range == self.l.range {
                self.item = true;
                self.column |= column
                    || model
                        .iterable_of(id)
                        .is_some_and(|it| reads_frame_columns(model, it));
                continue;
            }
            // A binding counts from its end: `w = step(w)` reads the `w` of the turn before.
            let made = b.stmt_range.end();
            let inside = self.l.contains_in_body(b.stmt_range.start());
            let late = self.late || (inside && made > n.start());
            if self.path.contains(&id) {
                self.step |= late && matches!(b.ty.ty, Ty::DataFrame | Ty::Rdd);
                continue;
            }
            if !self.seen.insert((id, late)) {
                continue;
            }
            self.path.push(id);
            if inside {
                if let Some((before, added)) = model.augmented(id) {
                    self.follow(before, made, n.start());
                    self.follow(added, made, n.start());
                } else if let Some(v) = b.value.or_else(|| model.iterable_of(id)) {
                    self.follow(v, made, n.start());
                }
            }
            for s in model.stores(id) {
                let put = s.container.range().end();
                if !self.l.contains_in_body(put) {
                    continue;
                }
                match s.put {
                    Put::Item { value, .. } | Put::ItemAug { value, .. } => {
                        self.follow(value, put, n.start());
                    }
                    Put::Call { call, .. } => {
                        for a in &call.arguments.args {
                            self.follow(a, put, n.start());
                        }
                    }
                    // A binding of its own.
                    Put::Aug { .. } => {}
                }
            }
            self.path.pop();
        }
    }
}

impl<'a> Visitor<'a> for Walk<'_, 'a> {
    fn visit_expr(&mut self, e: &'a Expr) {
        for item in column_items(self.model, e) {
            if let Expr::Name(n) = item {
                self.name(n, true);
            }
        }
        match e {
            Expr::Name(n) => self.name(n, false),
            Expr::Call(_) if self.late => {
                self.step |= self.model.call_run(e).is_some_and(|r| r.kind().runs_job());
            }
            _ => {}
        }
        visitor::walk_expr(self, e);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};

    /// The turn of the innermost loop around the call `JOB.count()` in `body`.
    fn turn(body: &str) -> Turn {
        let src = format!(
            "from pyspark.sql import SparkSession, functions as F\n\
             spark = SparkSession.builder.getOrCreate()\n\
             df = spark.table('t')\ndata = df.rdd\n{body}\n"
        );
        let module = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &module,
            TextSize::of(src.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        struct Last<'m, 'a>(&'m SemanticModel<'a>, Option<Turn>);
        impl<'a> Visitor<'a> for Last<'_, 'a> {
            fn visit_expr(&mut self, e: &'a Expr) {
                if let Some(run) = self.0.call_run(e).filter(|r| r.kind().runs_job())
                    && let Some(l) = self.0.runs(e.start()).innermost()
                {
                    self.1 = Some(self.0.turn_of(l, run.on.expect("a frame")));
                }
                visitor::walk_expr(self, e);
            }
        }
        let mut v = Last(&model, None);
        v.visit_body(&module.body);
        v.1.unwrap_or_else(|| panic!("a job in a loop: {body}"))
    }

    #[test]
    fn table() {
        for (body, want) in [
            // The item names a column.
            ("for c in cols:\n    df.select(c).count()", Turn::Column),
            (
                "for c in cols:\n    df.select([c, 'k']).count()",
                Turn::Column,
            ),
            (
                "for c in cols:\n    df.filter(F.col(c).isNull()).count()",
                Turn::Column,
            ),
            (
                "for c in cols:\n    x = df[c] > 1\n    df.filter(x).count()",
                Turn::Column,
            ),
            (
                "[df.groupBy(c).count().count() for c in cols]",
                Turn::Column,
            ),
            (
                "for c in df.columns:\n    df.filter(f'{c} is null').count()",
                Turn::Column,
            ),
            (
                "for c, t in df.dtypes:\n    df.filter(f'{c} is null').count()",
                Turn::Column,
            ),
            // It is a value, also of a column an outer loop names.
            (
                "for d in days:\n    df.filter(F.col('d') == d).count()",
                Turn::Other,
            ),
            (
                "for d in days:\n    df.filter(F.col('d') == F.lit(d)).count()",
                Turn::Other,
            ),
            (
                "for d in days:\n    df.filter(F.array_contains('a', d)).count()",
                Turn::Other,
            ),
            (
                "for c in cols:\n    for v in values:\n        df.filter(F.col(c) == v).count()",
                Turn::Other,
            ),
            // A value the turn before computed.
            (
                "while go:\n    w = w - data.map(lambda p: p * w).sum()",
                Turn::Step,
            ),
            (
                "while go:\n    w -= data.map(lambda p: p * w).sum()",
                Turn::Step,
            ),
            (
                "ks = [1, 2]\nfor i in range(9):\n    new = data.map(lambda p: near(p, ks)).collect()\n    \
                 for k, p in new:\n        ks[k] = p",
                Turn::Step,
            ),
            // A frame made from itself.
            (
                "while go:\n    df = df.join(df, 'k')\n    df.count()",
                Turn::Step,
            ),
            (
                "while go:\n    new = df.join(df, 'k')\n    new.count()\n    df = new",
                Turn::Step,
            ),
            // The frame grows with the item, the counter is no result of a job, the
            // result is not read again, and the next frame is loaded on its own.
            (
                "for t in names:\n    df = df.union(spark.table(t))\n    df.count()",
                Turn::Other,
            ),
            (
                "i = 0\nwhile df.filter(F.col('v') > i).count() > 0:\n    i += 1",
                Turn::Other,
            ),
            ("n = 0\nwhile go:\n    n += df.count()", Turn::Other),
            (
                "page = 1\nwhile df.count() > 0:\n    page += 1\n    df = spark.table(f't{page}')",
                Turn::Other,
            ),
        ] {
            assert_eq!(turn(body), want, "{body}");
        }
    }
}
