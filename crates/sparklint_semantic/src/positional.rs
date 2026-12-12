//! "Two frames combined by position" — the ONE reading of a positional combine.
//!
//! `union` / `unionAll` put the other frame's rows under the receiver's columns by
//! position, not by name. Whether a DataFrame method does that is the
//! [`crate::transform`] row's answer ([`Transform::combines_by_position`]: a union
//! that keeps the receiver's columns): a new method that combines by position is one
//! new row.
//! [`SemanticModel::positional_combine`] reads every spelling of such a call:
//!
//! - a method call: `a.union(b)`;
//! - the unbound method called with both frames: `DataFrame.union(a, b)` (also
//!   through a name holding it);
//! - a fold given the method: `functools.reduce(DataFrame.union, frames)`;
//! - a fold given a lambda whose one step is the method on its accumulator:
//!   `functools.reduce(lambda x, y: x.union(y), frames)` (the frames are the items'
//!   DataFrames or the initial frame is one; [`crate::fold`]).
//!
//! Rules ask it for the sides and judge them (COR010: do the column lists agree, the
//! oracle's columns fact); they never match method names themselves.

use ruff_python_ast::{self as ast, Expr};

use crate::fold::{Fold, FoldForm};
use crate::infer::call_arg;
use crate::model::SemanticModel;
use crate::transform::{self, Transform};

/// How the combine is spelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spelling {
    /// `a.union(b)`.
    Method,
    /// `DataFrame.union(a, b)`.
    Unbound,
    /// `functools.reduce(DataFrame.union, frames)`: the frames come from the items.
    ReduceFunction,
    /// `functools.reduce(lambda x, y: x.union(y), frames)`: the lambda's call.
    ReduceLambda,
}

/// A call that combines two frames by position.
#[derive(Debug, Clone, Copy)]
pub struct PositionalCombine<'e> {
    pub spelling: Spelling,
    /// The method name as written in a call (`a.union`, `DataFrame.union`): the
    /// place a by-name method replaces it. `None` for a function given to `reduce` or
    /// a call through a name.
    pub attr: Option<&'e ast::ExprAttribute>,
    /// The combining expression: the call, or the function given to `reduce`.
    pub expr: &'e Expr,
    /// The method (`union`, `unionAll`).
    pub method: &'static str,
    /// The two sides when they are spelled out (receiver, other); `None` for a fold
    /// over items.
    pub sides: Option<(&'e Expr, &'e Expr)>,
    /// A fold that combines the items as they are, with no initial frame
    /// (`reduce(DataFrame.union, frames)`, `reduce(lambda x, y: x.union(y), frames)`):
    /// the iterable. Every frame combined is then one of its items, so the combine is
    /// harmless when they all have the same columns
    /// ([`SemanticModel::items_agree`]).
    pub items: Option<&'e Expr>,
    /// The transformation row that says the method combines by position.
    pub row: &'static Transform,
}

/// The row combines its frames by position: a union that keeps the receiver's columns.
pub fn by_position(row: &Transform) -> bool {
    row.combines_by_position()
}

/// The DataFrame row of `method` when it combines by position.
fn positional_row(method: &str) -> Option<&'static Transform> {
    transform::frame_row(method).filter(|r| by_position(r))
}

impl SemanticModel<'_> {
    /// The positional combine the call `e` (= `call`) is, if any. The other side is a
    /// DataFrame or of unknown type.
    pub fn positional_combine<'e>(
        &'e self,
        call: &'e ast::ExprCall,
        e: &'e Expr,
    ) -> Option<PositionalCombine<'e>> {
        if let Some(fold) = self.reduce_fold(call)
            && let Some(pc) = self.fold_combine(&fold)
        {
            return Some(pc);
        }
        self.unbound_combine(call, e)
            .or_else(|| self.method_combine(call, e))
    }

    /// `a.union(b)` on a DataFrame.
    fn method_combine<'e>(
        &'e self,
        call: &'e ast::ExprCall,
        e: &'e Expr,
    ) -> Option<PositionalCombine<'e>> {
        let Expr::Attribute(a) = &*call.func else {
            return None;
        };
        // The row first: the receiver is typed only for candidate methods.
        let row = positional_row(a.attr.as_str())?;
        let sc = self.spark_call(e)?;
        if !sc.is_dataframe() {
            return None;
        }
        let other = sc.arg(0, "other")?;
        if !self.other_side(other) {
            return None;
        }
        Some(PositionalCombine {
            spelling: Spelling::Method,
            attr: Some(a),
            expr: e,
            method: row.method,
            sides: Some((sc.receiver, other)),
            items: None,
            row,
        })
    }

    /// `DataFrame.union(a, b)`: the function is a DataFrame method that combines by
    /// position (the same qualified-name reading as a function given to reduce).
    fn unbound_combine<'e>(
        &'e self,
        call: &'e ast::ExprCall,
        e: &'e Expr,
    ) -> Option<PositionalCombine<'e>> {
        let q = self.qualified_name(&call.func)?;
        let row = positional_row(q.strip_prefix("pyspark.sql.DataFrame.")?)?;
        let left = call_arg(call, 0, "self")?;
        let right = call_arg(call, 1, "other")?;
        if !self.other_side(left) || !self.other_side(right) {
            return None;
        }
        Some(PositionalCombine {
            spelling: Spelling::Unbound,
            attr: match &*call.func {
                Expr::Attribute(a) => Some(a),
                _ => None,
            },
            expr: e,
            method: row.method,
            sides: Some((left, right)),
            items: None,
            row,
        })
    }

    /// A reduce whose one step is a positional combine.
    fn fold_combine<'e>(&'e self, fold: &Fold<'e>) -> Option<PositionalCombine<'e>> {
        let [step] = fold.steps.as_slice() else {
            return None;
        };
        let row = step.row.filter(|r| by_position(r))?;
        let FoldForm::Reduce { call, items, init } = fold.form else {
            return None;
        };
        let Some(c) = step.call else {
            return Some(PositionalCombine {
                spelling: Spelling::ReduceFunction,
                attr: None,
                expr: step.expr,
                method: row.method,
                sides: None,
                items: init.is_none().then_some(items),
                row,
            });
        };
        // A lambda: its accumulator is untyped, so the frames are the items' (or the
        // initial frame is one). A step the method reading already types is that
        // reading's.
        if !(step.on_frame || self.iter_elem_type(items).is_dataframe())
            || self.method_combine(c, step.expr).is_some()
        {
            return None;
        }
        let Expr::Attribute(a) = &*c.func else {
            return None;
        };
        let other = call_arg(c, 0, "other")?;
        if !self.other_side(other) {
            return None;
        }
        // `lambda x, y: x.union(y)` with no initial frame combines the items as they are.
        let item_param = match call.arguments.args.first() {
            Some(Expr::Lambda(l)) => l
                .parameters
                .as_ref()
                .and_then(|p| p.iter_non_variadic_params().nth(1))
                .map(|p| p.parameter.name.as_str()),
            _ => None,
        };
        let as_is = init.is_none()
            && item_param.is_some_and(|y| matches!(other, Expr::Name(n) if n.id.as_str() == y));
        Some(PositionalCombine {
            spelling: Spelling::ReduceLambda,
            attr: Some(a),
            expr: step.expr,
            method: row.method,
            sides: Some((&a.value, other)),
            items: as_is.then_some(items),
            row,
        })
    }

    /// The other side may be a frame: a DataFrame or of unknown type.
    fn other_side(&self, other: &Expr) -> bool {
        self.is_dataframe(other) || self.ty_of(other).is_unknown()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruff_python_ast::visitor::{self, Visitor};
    use ruff_text_size::Ranged;

    /// Every positional combine in `src`: `spelling method sides` with the sides
    /// as written (`-` for a fold over items).
    fn combines(src: &str) -> Vec<String> {
        let module = ruff_python_parser::parse_module(src)
            .expect("valid test source")
            .into_syntax();
        let model = crate::build_model(
            &module,
            ruff_text_size::TextSize::of(src),
            crate::SemanticOptions::default(),
            &crate::NoSummaries,
        );
        struct V<'m, 'a, 'o> {
            model: &'m SemanticModel<'a>,
            src: &'o str,
            out: Vec<String>,
        }
        impl<'b> Visitor<'b> for V<'_, '_, '_> {
            fn visit_expr(&mut self, e: &'b Expr) {
                if let Expr::Call(c) = e
                    && let Some(pc) = self.model.positional_combine(c, e)
                {
                    let spelling = match pc.spelling {
                        Spelling::Method => "method",
                        Spelling::Unbound => "unbound",
                        Spelling::ReduceFunction => "reduce-fn",
                        Spelling::ReduceLambda => "reduce-lambda",
                    };
                    let sides = pc.sides.map_or("-".to_string(), |(l, r)| {
                        format!("{} {}", &self.src[l.range()], &self.src[r.range()])
                    });
                    self.out.push(format!("{spelling} {} {sides}", pc.method));
                }
                visitor::walk_expr(self, e);
            }
        }
        let mut v = V {
            model: &model,
            src,
            out: Vec::new(),
        };
        for s in &module.body {
            v.visit_stmt(s);
        }
        v.out
    }

    #[test]
    fn spellings() {
        let pre = "from functools import reduce\nfrom pyspark.sql import DataFrame, SparkSession\nspark = SparkSession.builder.getOrCreate()\nframes = [spark.table(t) for t in ['a', 'b']]\na = spark.table('a')\nb = spark.table('b')\n";
        let cases: &[(&str, &[&str])] = &[
            ("r = a.union(b)\n", &["method union a b"]),
            ("r = a.unionAll(other=b)\n", &["method unionAll a b"]),
            (
                "r = reduce(DataFrame.union, frames)\n",
                &["reduce-fn union -"],
            ),
            (
                "u = DataFrame.unionAll\nr = reduce(u, frames)\n",
                &["reduce-fn unionAll -"],
            ),
            ("r = DataFrame.union(a, b)\n", &["unbound union a b"]),
            (
                "r = DataFrame.unionAll(a, other=b)\n",
                &["unbound unionAll a b"],
            ),
            ("u = DataFrame.union\nr = u(a, b)\n", &["unbound union a b"]),
            (
                "r = reduce(lambda x, y: x.union(y), frames)\n",
                &["reduce-lambda union x y"],
            ),
            (
                "r = reduce(lambda acc, f: acc.unionAll(f), [b], a)\n",
                &["reduce-lambda unionAll acc f"],
            ),
            // by name, not a frame, not a combine
            ("r = DataFrame.unionByName(a, b)\n", &[]),
            ("r = reduce(lambda x, y: x.unionByName(y), frames)\n", &[]),
            ("r = reduce(lambda x, y: x.union(y), [{1}, {2}])\n", &[]),
            ("r = reduce(lambda x, y: x.union(y), items)\n", &[]),
            (
                "r = reduce(lambda x, y: x.union(y).distinct(), frames)\n",
                &[],
            ),
            ("r = a.unionByName(b)\n", &[]),
            ("r = reduce(DataFrame.unionByName, frames)\n", &[]),
            ("r = {1}.union({2})\n", &[]),
            (
                "r = spark.sparkContext.parallelize([1]).union(spark.sparkContext.parallelize([2]))\n",
                &[],
            ),
            ("r = a.intersect(b)\n", &[]),
            ("r = a.union(1)\n", &[]),
        ];
        for (src, want) in cases {
            let got = combines(&format!("{pre}{src}"));
            assert_eq!(&got, want, "{src}");
        }
    }
}
