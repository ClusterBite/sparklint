//! "One frame rebuilt once per item" — the ONE reading of a fold.
//!
//! A frame is carried through a list of items and rebuilt by the same steps for each
//! of them, spelled two ways:
//!
//! - a loop: `for c in cols: df = df.withColumnRenamed(c, ..)` (the statement's new
//!   binding of `df` reaches its receiver on the next iteration,
//!   [`crate::loop_character::LoopCharacter::carried`]);
//! - a reduce: `functools.reduce(lambda acc, c: acc.withColumn(c, ..), cols, df)` or
//!   `functools.reduce(DataFrame.union, frames)`.
//!
//! [`Fold`] gives the carried frame, the per-item steps (each with its
//! [`crate::transform`] row) and how often they repeat (the loop's
//! [`Repetition`], or the same iterable verdict over the reduce's items,
//! [`SemanticModel::repetition_over`]). Rules ask the fold; they never walk the
//! loop body, the lambda or the reduce arguments themselves. Whether a loop fold
//! can be rewritten as one call ([`Fold::loop_rewrite`]) is answered here once.

use ruff_python_ast::{self as ast, Expr, Stmt};
use ruff_text_size::{Ranged, TextRange};

use crate::handle::{self, Kind};
use crate::loop_character::Repetition;
use crate::model::SemanticModel;
use crate::transform::{self, Transform};

/// How the fold is spelled.
#[derive(Debug, Clone, Copy)]
pub enum FoldForm<'e> {
    /// `x = x.<steps>` in the body of the loop repeating it.
    Loop {
        assign: &'e ast::StmtAssign,
        /// The carried name (`x`).
        target: &'e ast::ExprName,
        /// The `for` statement when it is the statement's direct parent and the
        /// loop body is this one statement (no `else`, not `async`).
        single: Option<&'e ast::StmtFor>,
    },
    /// `functools.reduce(f, items[, init])`.
    Reduce {
        call: &'e ast::ExprCall,
        items: &'e Expr,
        /// The initial frame (`None`: the first item is).
        init: Option<&'e Expr>,
    },
}

/// One per-item step of a fold, root first.
#[derive(Debug, Clone, Copy)]
pub struct FoldStep<'e> {
    /// The step's expression: the method call, or the function a reduce is given
    /// (`DataFrame.union`).
    pub expr: &'e Expr,
    /// The call (`None` for a function given to reduce).
    pub call: Option<&'e ast::ExprCall>,
    /// The method as written (`withColumnRenamed`, `fill` of `df.na.fill`).
    pub method: &'e str,
    /// Called through a DataFrame helper attribute: `na` (`df.na.fill`) or `stat`.
    pub via: Option<&'e str>,
    /// The step runs on a DataFrame: its receiver (or the receiver of `.na` /
    /// `.stat`) is one; in a reduce, the initial frame is one (a lambda's
    /// accumulator is untyped), or the function is a `DataFrame` method.
    pub on_frame: bool,
    /// The transformation row of the step on a DataFrame (`df.na.fill` / `.replace` /
    /// `.drop` read as `fillna` / `replace` / `dropna`).
    pub row: Option<&'static Transform>,
}

/// A frame rebuilt once per item.
#[derive(Debug, Clone)]
pub struct Fold<'e> {
    pub form: FoldForm<'e>,
    /// The whole loop statement / reduce call (one finding per fold).
    pub range: TextRange,
    /// The per-item steps, root first.
    pub steps: Vec<FoldStep<'e>>,
    /// How often the steps repeat.
    pub repetition: Repetition,
}

/// A loop fold that is one `for` statement around one call on the carried name
/// ([`Fold::loop_rewrite`]).
#[derive(Debug, Clone, Copy)]
pub struct LoopRewrite<'e> {
    pub for_stmt: &'e ast::StmtFor,
    /// The carried name (`x` of `x = x.m(..)`).
    pub target: &'e ast::ExprName,
    /// The one step, called directly on the name with positional arguments only.
    pub call: &'e ast::ExprCall,
    pub method: &'e str,
}

impl<'e> Fold<'e> {
    /// Whether this is a reduce.
    pub fn is_reduce(&self) -> bool {
        matches!(self.form, FoldForm::Reduce { .. })
    }

    /// The loop can be rewritten as one call over the items: the `for` statement
    /// holds only this assignment (no `else`, not `async`) and its value is one
    /// call on the carried name with no keyword arguments (`df = df.m(a, b)`).
    pub fn loop_rewrite(&self) -> Option<LoopRewrite<'e>> {
        let FoldForm::Loop {
            assign,
            target,
            single: Some(for_stmt),
        } = self.form
        else {
            return None;
        };
        let (c, recv, method) = method_call(&assign.value)?;
        let Expr::Name(r) = recv else { return None };
        if r.id != target.id || !c.arguments.keywords.is_empty() {
            return None;
        }
        Some(LoopRewrite {
            for_stmt,
            target,
            call: c,
            method,
        })
    }
}

impl<'a> SemanticModel<'a> {
    /// The fold an assignment makes: `x = x.<steps>` in a loop body, the steps
    /// called on the previous iteration's `x` ([`crate::loop_character::LoopCharacter::carried`]),
    /// judged against the innermost loop repeating the statement
    /// ([`Self::repeating_loop_at`]). `None` for any other statement.
    pub fn loop_fold<'e>(&'e self, stmt: &'e Stmt) -> Option<Fold<'e>> {
        let Stmt::Assign(assign) = stmt else {
            return None;
        };
        let [Expr::Name(target)] = assign.targets.as_slice() else {
            return None;
        };
        let (root, chain) = chain(&assign.value);
        let Expr::Name(root) = root else { return None };
        if root.id != target.id || chain.is_empty() {
            return None;
        }
        // A retry loop that leaves right after it runs it once (ACT005 / IOD006
        // judge the same loop).
        let inner = self.repeating_loop_at(stmt.start())?;
        if !inner.carried(root, stmt.start()) {
            return None;
        }
        let single = inner.for_stmt().filter(|f| {
            matches!(f.body.as_slice(), [only] if only.range() == stmt.range())
                && f.orelse.is_empty()
                && !f.is_async
        });
        let steps = chain
            .into_iter()
            .map(|(call, recv, method, via)| {
                let on_frame = self.is_dataframe(recv)
                    || matches!(recv, Expr::Attribute(at) if self.is_dataframe(&at.value));
                step(call, method, via, on_frame)
            })
            .collect();
        Some(Fold {
            form: FoldForm::Loop {
                assign,
                target,
                single,
            },
            range: inner.info().range,
            steps,
            repetition: inner.repetition(),
        })
    }

    /// The fold of `functools.reduce(f, items[, init])`: `f` a lambda whose body is
    /// a step chain on its first parameter (`lambda acc, c: acc.withColumn(c, ..)`),
    /// or a `DataFrame` method (`DataFrame.union`). `None` for any other call.
    pub fn reduce_fold<'e>(&'e self, call: &'e ast::ExprCall) -> Option<Fold<'e>> {
        if self.qualified_name(&call.func).as_deref() != Some("functools.reduce")
            || !call.arguments.keywords.is_empty()
        {
            return None;
        }
        let args = &call.arguments.args;
        if args.iter().any(|a| matches!(a, Expr::Starred(_))) {
            return None;
        }
        let (Some(f), Some(items)) = (args.first(), args.get(1)) else {
            return None;
        };
        let init = args.get(2);
        let steps = match f {
            Expr::Lambda(l) => {
                let acc = l.parameters.as_ref()?.iter_non_variadic_params().next()?;
                let (root, chain) = chain(&l.body);
                let Expr::Name(root) = root else { return None };
                if root.id.as_str() != acc.parameter.name.as_str() || chain.is_empty() {
                    return None;
                }
                let on_frame = init.is_some_and(|i| self.is_dataframe(i));
                chain
                    .into_iter()
                    .map(|(c, _, method, via)| step(c, method, via, on_frame))
                    .collect()
            }
            _ => {
                let q = self.qualified_name(f)?;
                let row = transform::frame_row(q.strip_prefix("pyspark.sql.DataFrame.")?)?;
                vec![FoldStep {
                    expr: f,
                    call: None,
                    method: row.method,
                    via: None,
                    on_frame: true,
                    row: Some(row),
                }]
            }
        };
        Some(Fold {
            form: FoldForm::Reduce { call, items, init },
            range: call.range(),
            steps,
            repetition: self.repetition_over(items, call.range()),
        })
    }
}

/// `recv.m(..)` as (call, receiver, method).
fn method_call(e: &Expr) -> Option<(&ast::ExprCall, &Expr, &str)> {
    let Expr::Call(c) = e else { return None };
    let Expr::Attribute(a) = &*c.func else {
        return None;
    };
    Some((c, &a.value, a.attr.as_str()))
}

type Link<'e> = (&'e Expr, &'e Expr, &'e str, Option<&'e str>);

/// The root of a method chain (through `.na` / `.stat`) and its calls, root first:
/// (call expression, receiver, method, helper attribute).
fn chain(mut e: &Expr) -> (&Expr, Vec<Link<'_>>) {
    let mut out = Vec::new();
    loop {
        if let Some((_, recv, m)) = method_call(e) {
            let via = match (recv, handle::step(recv)) {
                (Expr::Attribute(at), Some((Kind::Na | Kind::Stat, _))) => Some(at.attr.as_str()),
                _ => None,
            };
            out.push((e, recv, m, via));
            e = recv;
            continue;
        }
        // `df.na.fill(...)`
        if let Some((Kind::Na | Kind::Stat, frame)) = handle::step(e) {
            e = frame;
            continue;
        }
        break;
    }
    out.reverse();
    (e, out)
}

/// The DataFrame method a `df.na.<m>` call is (`df.na.fill` = `df.fillna`).
fn na_method(m: &str) -> Option<&'static str> {
    Some(match m {
        "fill" => "fillna",
        "replace" => "replace",
        "drop" => "dropna",
        _ => return None,
    })
}

fn step<'e>(e: &'e Expr, method: &'e str, via: Option<&'e str>, on_frame: bool) -> FoldStep<'e> {
    let row = match via {
        None => transform::frame_row(method),
        Some("na") => na_method(method).and_then(transform::frame_row),
        Some(_) => None,
    };
    FoldStep {
        expr: e,
        call: match e {
            Expr::Call(c) => Some(c),
            _ => None,
        },
        method,
        via,
        on_frame,
        row,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loop_character::Iterations;
    use crate::transform::{Combine, Narrow};
    use ruff_python_ast::visitor::{self, Visitor};

    fn with_model(src: &str, f: impl FnOnce(&SemanticModel, &[Stmt])) {
        let module = ruff_python_parser::parse_module(src)
            .expect("valid test source")
            .into_syntax();
        let model = crate::build_model(
            &module,
            ruff_text_size::TextSize::of(src),
            crate::SemanticOptions::default(),
            &crate::NoSummaries,
        );
        f(&model, &module.body);
    }

    /// Every fold in `src`: (form, carried, steps as `method[:row narrow/combine]`,
    /// on_frame of the first step, iterations, rewrite method).
    fn folds(src: &str) -> Vec<String> {
        let mut out = Vec::new();
        with_model(src, |model, body| {
            struct V<'m, 'a, 'o> {
                model: &'m SemanticModel<'a>,
                out: &'o mut Vec<String>,
            }
            impl<'b> Visitor<'b> for V<'_, '_, '_> {
                fn visit_stmt(&mut self, s: &'b Stmt) {
                    if let Some(f) = self.model.loop_fold(s) {
                        self.out.push(render(&f));
                    }
                    visitor::walk_stmt(self, s);
                }
                fn visit_expr(&mut self, e: &'b Expr) {
                    if let Expr::Call(c) = e
                        && let Some(f) = self.model.reduce_fold(c)
                    {
                        self.out.push(render(&f));
                    }
                    visitor::walk_expr(self, e);
                }
            }
            let mut v = V {
                model,
                out: &mut out,
            };
            for s in body {
                v.visit_stmt(s);
            }
        });
        out
    }

    fn render(f: &Fold) -> String {
        let form = match f.form {
            FoldForm::Loop { .. } => "loop",
            FoldForm::Reduce { init: Some(_), .. } => "reduce",
            FoldForm::Reduce { init: None, .. } => "reduce-noinit",
        };
        let steps: Vec<String> = f
            .steps
            .iter()
            .map(|s| {
                let row = match s.row {
                    Some(r) if r.combine == Some(Combine::Union) => "union",
                    Some(r) if r.narrow == Some(Narrow::Project) => "project",
                    Some(r) if r.narrow == Some(Narrow::Fill) => "fill",
                    Some(r) if r.narrow == Some(Narrow::Filter) => "filter",
                    Some(_) => "row",
                    None => "-",
                };
                let via = s.via.map(|v| format!("{v}.")).unwrap_or_default();
                format!(
                    "{via}{}:{row}{}",
                    s.method,
                    if s.on_frame { "" } else { "?" }
                )
            })
            .collect();
        let it = match f.repetition.iterations {
            Iterations::Literal(n) => format!("literal{n}"),
            Iterations::Constant(n) => format!("constant{n}"),
            Iterations::Unbounded => "unbounded".into(),
            Iterations::Unknown => "unknown".into(),
        };
        let rw = f
            .loop_rewrite()
            .map(|r| format!(" rewrite={}", r.method))
            .unwrap_or_default();
        format!("{form} {} {it}{rw}", steps.join(","))
    }

    #[test]
    fn shapes() {
        let pre = "from functools import reduce\nimport functools\nfrom pyspark.sql import SparkSession, DataFrame\nfrom pyspark.sql import functions as F\nspark = SparkSession.builder.getOrCreate()\ndf = spark.table('t')\npdf = df.toPandas()\ncols = [r.name for r in spark.table('m').collect()]\n";
        let cases: &[(&str, &[&str])] = &[
            // loop, single step: the rewrite is offered
            (
                "for c in cols:\n    df = df.withColumn(c, F.lit(1))\n",
                &["loop withColumn:project unbounded rewrite=withColumn"],
            ),
            // literal items
            (
                "for c in ['a', 'b']:\n    df = df.withColumnRenamed(c, c.upper())\n",
                &["loop withColumnRenamed:project literal2 rewrite=withColumnRenamed"],
            ),
            // a chain, through .na: no rewrite
            (
                "for c in cols:\n    df = df.na.fill(0).drop(c)\n",
                &["loop na.fill:fill,drop:project unbounded"],
            ),
            // two statements in the body: no rewrite
            (
                "for c in cols:\n    print(c)\n    df = df.drop(c)\n",
                &["loop drop:project unbounded"],
            ),
            // keyword arguments: no rewrite
            (
                "for c in cols:\n    df = df.dropna(subset=[c])\n",
                &["loop dropna:filter unbounded"],
            ),
            // not carried: a fresh frame each iteration
            ("for c in cols:\n    x = df.drop(c)\n", &[]),
            // not a frame: pandas
            (
                "for c in cols:\n    pdf = pdf.drop(c)\n",
                &["loop drop:project? unbounded rewrite=drop"],
            ),
            // reduce with a lambda over a frame
            (
                "x = reduce(lambda acc, c: acc.withColumnRenamed(c, c.lower()), cols, df)\n",
                &["reduce withColumnRenamed:project unbounded"],
            ),
            (
                "x = functools.reduce(lambda a, c: a.withColumn(c, F.lit(1)), ['a', 'b'], df)\n",
                &["reduce withColumn:project literal2"],
            ),
            // reduce without an initial frame: steps on an untyped accumulator
            (
                "frames = [spark.table(c) for c in cols]\nu = reduce(lambda a, b: a.union(b), frames)\n",
                &["reduce-noinit union:union? unbounded"],
            ),
            // reduce with a DataFrame method
            (
                "frames = [spark.table(c) for c in cols]\nu = reduce(DataFrame.union, frames)\n",
                &["reduce-noinit union:union unbounded"],
            ),
            (
                "frames = [spark.table(c) for c in cols]\nu = reduce(DataFrame.unionByName, frames)\n",
                &["reduce-noinit unionByName:union unbounded"],
            ),
            // not a fold: the lambda does not chain on its accumulator, other reducers
            ("x = reduce(lambda a, c: df.drop(c), cols, df)\n", &[]),
            ("x = reduce(lambda a, b: a + b, [1, 2])\n", &[]),
            ("import operator\nx = reduce(operator.add, [1, 2])\n", &[]),
        ];
        for (src, want) in cases {
            let got = folds(&format!("{pre}{src}"));
            assert_eq!(&got, want, "{src}");
        }
    }
}
