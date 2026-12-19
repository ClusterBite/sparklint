//! "One frame rebuilt once per item" — the ONE reading of a fold.
//!
//! A frame is carried through a list of items and rebuilt by the same steps for each
//! of them, spelled two ways:
//!
//! - a loop: `for c in cols: df = df.withColumnRenamed(c, ..)` (the statement's new
//!   binding of `df` reaches its receiver on the next iteration,
//!   [`crate::loop_character::LoopCharacter::carried`]), also through one temp name
//!   bound earlier in the loop body (`tmp = df.withColumn(..); df = tmp`);
//! - a reduce: `functools.reduce(lambda acc, c: acc.withColumn(c, ..), cols, df)` or
//!   `functools.reduce(DataFrame.union, frames)`.
//!
//! [`Fold`] gives the carried frame, the per-item steps (each with its
//! [`crate::transform`] row) and how often they repeat (the loop's
//! [`Repetition`], or the same iterable verdict over the reduce's items,
//! [`SemanticModel::repetition_over`]). The steps come from the chain module
//! ([`SemanticModel::chain`]); a `df.transform(f)` step whose `f` is a lambda or a
//! same-file def returning a step chain contributes that chain. Rules ask the fold; they never walk the
//! loop body, the lambda or the reduce arguments themselves. Whether a loop fold
//! can be rewritten as one call ([`Fold::loop_rewrite`]) is answered here once.

use ruff_python_ast::comparable::ComparableExpr;
use ruff_python_ast::{self as ast, Expr, Stmt};
use ruff_text_size::{Ranged, TextRange};

use crate::chain::{Budget, Unknown, Walk};
use crate::handle::{self, Kind};
use crate::loop_character::Repetition;
use crate::model::SemanticModel;
use crate::runs::Times;
use crate::transform::{self, Transform};
use crate::values::Hops;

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
    /// Where a finding on the step points: the step itself, or the
    /// `df.transform(f)` call whose same-file `def f` body it comes from.
    pub at: &'e Expr,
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
    /// The fold's own loop / reduce items: header, iterable, item count.
    pub repetition: Repetition,
    /// How often the steps run in all: the product over every loop repeating the
    /// statement ([`crate::runs::Runs::times`]); a reduce's items times the loops
    /// repeating the call. What the small-loop question judges.
    pub times: Times,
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
    /// One call over all items gives the same frame as the loop: every iteration
    /// writes its own column, computed only from the loop's input frame
    /// ([`independent_items`]).
    pub independent: bool,
}

impl<'e> Fold<'e> {
    /// "Are the steps in a small loop?" under `max` (the `driver-loop-small-max`
    /// setting): the runs module's one answer ([`crate::runs::Runs::small`]).
    pub fn small(&self, max: usize) -> bool {
        self.times.small(max)
    }

    /// Whether this is a reduce.
    pub fn is_reduce(&self) -> bool {
        matches!(self.form, FoldForm::Reduce { .. })
    }

    /// The loop can be rewritten as one call over the items: the `for` statement
    /// holds only this assignment (no `else`, not `async`) and its value is one
    /// call on the carried name with no keyword arguments (`df = df.m(a, b)`).
    /// Whether that call gives the same frame is [`LoopRewrite::independent`].
    pub fn loop_rewrite<'a>(&self, model: &SemanticModel<'a>) -> Option<LoopRewrite<'e>>
    where
        'a: 'e,
    {
        let FoldForm::Loop {
            assign,
            target,
            single: Some(for_stmt),
        } = self.form
        else {
            return None;
        };
        // Only the written `x = x.m(..)`: a step spliced from a transform callback or
        // reached through a temp name is no one-call rewrite.
        if !matches!(self.steps.as_slice(), [only] if only.expr.range() == assign.value.range()) {
            return None;
        }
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
            independent: independent_items(model, self.range, method, &c.arguments.args),
        })
    }
}

/// Every iteration of the loop `lp` (its range) writes its own column from the
/// loop's input frame, so one call over all items (a dict of the per-item
/// arguments) gives the same frame:
///
/// - `withColumn(key, value)`: the key changes per item (a constant key
///   accumulates: `total = total + c`), and no column name the value reads can be
///   another item's key (`F.col(cols[i - 1])` reads the previous iteration's
///   output, which the dict evaluates against the input frame);
/// - `withColumnRenamed(old, new)`: the old name changes per item (a constant one
///   renames once in the loop, while the dict's last item wins), and the new name
///   cannot be another item's old name (`v{i}` -> `v{i + 1}` chains renames, the
///   dict renames all at once);
/// - `drop(..)`: always (dropping is order-free).
fn independent_items<'a, 'e>(
    model: &SemanticModel<'a>,
    lp: TextRange,
    method: &str,
    args: &'e [Expr],
) -> bool
where
    'a: 'e,
{
    let varies = |e: &Expr| model.depends_on(e).loops.contains(&lp);
    match (method, args) {
        ("withColumn", [key, value]) => {
            // The key's own holes (`i` of `f"c{i}"`) may appear in SQL text.
            let key_holes: Vec<ComparableExpr> = model
                .template(key)
                .paths
                .iter()
                .flat_map(|t| t.holes())
                .map(ComparableExpr::from)
                .collect();
            varies(key)
                && crate::columns::name_positions(model, value)
                    .into_iter()
                    .all(|p| {
                        !varies(p.expr)
                            || if p.sql_hole {
                                ComparableExpr::from(p.expr) == ComparableExpr::from(key)
                                    || key_holes.contains(&ComparableExpr::from(p.expr))
                            } else {
                                !other_item(model, key, p.expr)
                            }
                    })
        }
        ("withColumnRenamed", [old, new]) => varies(old) && !other_item(model, old, new),
        ("drop", _) => true,
        _ => false,
    }
}

/// `b` can name the column another item names with `a` (both change per item):
/// not `a` itself, and spelled the same way with other holes (`f"v{i}"` /
/// `f"v{i + 1}"` on some reaching path, or `cols[i]` / `cols[i - 1]`: one
/// container indexed differently). Different fixed text (`c` / `f"{c}_x"`) or a
/// value derived from the item (`c` / `c.lower()`) names another column.
fn other_item<'a, 'e>(model: &SemanticModel<'a>, a: &'e Expr, b: &'e Expr) -> bool
where
    'a: 'e,
{
    use crate::template::{Part, Template};
    if ComparableExpr::from(a) == ComparableExpr::from(b) {
        return false;
    }
    if let (Expr::Subscript(x), Expr::Subscript(y)) = (a, b)
        && ComparableExpr::from(&*x.value) == ComparableExpr::from(&*y.value)
    {
        return true;
    }
    let (ra, rb) = (model.template(a), model.template(b));
    let has_text = |t: &Template| t.parts.iter().any(|p| matches!(p, Part::Text(_)));
    ra.paths.iter().any(|pa| {
        has_text(pa)
            && rb
                .paths
                .iter()
                .any(|pb| pa.parts.len() == pb.parts.len() && pa.shown() == pb.shown())
    })
}

impl<'a> SemanticModel<'a> {
    /// The fold an assignment makes: `x = x.<steps>` in a loop body, the steps
    /// called on the previous iteration's `x` ([`crate::loop_character::LoopCharacter::carried`]),
    /// judged against the innermost loop repeating the statement
    /// ([`Self::runs`]). `None` for any other statement.
    pub fn loop_fold<'e>(&'e self, stmt: &'e Stmt) -> Option<Fold<'e>> {
        let Stmt::Assign(assign) = stmt else {
            return None;
        };
        let [Expr::Name(target)] = assign.targets.as_slice() else {
            return None;
        };
        let (mut root, mut chain) = self.chain_syntax(&assign.value);
        let Expr::Name(written) = root else {
            return None;
        };
        // A retry loop that leaves right after it runs it once (ACT005 / IOD006
        // judge the same loop).
        let runs = self.runs(stmt.start());
        let inner = self.loop_character(runs.innermost()?);
        if written.id != target.id {
            // `tmp = x.<steps>; x = tmp`: one temp name bound earlier in the same
            // loop body (one name hop on the chain module).
            let walk = Walk {
                budget: Budget::Hops(Hops::ONE),
                if_arms: false,
                unknown: Unknown::EndAll,
            };
            let run = self.chain(&assign.value, walk, &mut through).straight()?;
            let &[b] = run.crossed.as_slice() else {
                return None;
            };
            let b = self.binding(b).stmt_range;
            if !inner.info().body.contains_range(b) || b.end() > stmt.start() {
                return None;
            }
            root = run.stop;
            chain = links(run.steps);
        }
        let Expr::Name(root) = root else { return None };
        if root.id != target.id || chain.is_empty() || !inner.carried(root, stmt.start()) {
            return None;
        }
        let single = inner.for_stmt().filter(|f| {
            matches!(f.body.as_slice(), [only] if only.range() == stmt.range())
                && f.orelse.is_empty()
                && !f.is_async
        });
        let steps = self
            .splice(chain, None, 0)
            .into_iter()
            .map(|((call, recv, method, via), at)| {
                let on_frame = self.is_dataframe(recv)
                    || matches!(recv, Expr::Attribute(a) if self.is_dataframe(&a.value));
                step(call, at, method, via, on_frame)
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
            times: runs.times(),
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
                let (root, chain) = self.chain_syntax(&l.body);
                let Expr::Name(root) = root else { return None };
                if root.id.as_str() != acc.parameter.name.as_str() || chain.is_empty() {
                    return None;
                }
                let on_frame = init.is_some_and(|i| self.is_dataframe(i));
                self.splice(chain, None, 0)
                    .into_iter()
                    .map(|((c, _, method, via), at)| step(c, at, method, via, on_frame))
                    .collect()
            }
            _ => {
                let q = self.qualified_name(f)?;
                let row = transform::frame_row(q.strip_prefix("pyspark.sql.DataFrame.")?)?;
                vec![FoldStep {
                    expr: f,
                    at: f,
                    call: None,
                    method: row.method,
                    via: None,
                    on_frame: true,
                    row: Some(row),
                }]
            }
        };
        let repetition = self.repetition_over(items, call.range());
        Some(Fold {
            form: FoldForm::Reduce { call, items, init },
            range: call.range(),
            steps,
            repetition,
            times: Times::from(repetition.count()).times(self.runs(call.start()).times()),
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

/// What a fold step continues from: a method call's receiver, or the frame of a
/// `.na` / `.stat` helper (`df.na.fill(..)`). The fold's notion of a step for
/// [`SemanticModel::chain`].
fn through(e: &Expr) -> Option<&Expr> {
    if let Some((_, recv, _)) = method_call(e) {
        return Some(recv);
    }
    match handle::step(e) {
        Some((Kind::Na | Kind::Stat, frame)) => Some(frame),
        _ => None,
    }
}

/// The method calls among a chain's steps (closest first), root first: (call
/// expression, receiver, method, helper attribute).
fn links<'e>(steps: impl IntoIterator<Item = &'e Expr>) -> Vec<Link<'e>> {
    let mut out: Vec<Link<'e>> = steps
        .into_iter()
        .filter_map(|e| {
            let (_, recv, m) = method_call(e)?;
            let via = match (recv, handle::step(recv)) {
                (Expr::Attribute(at), Some((Kind::Na | Kind::Stat, _))) => Some(at.attr.as_str()),
                _ => None,
            };
            Some((e, recv, m, via))
        })
        .collect();
    out.reverse();
    out
}

impl<'a> SemanticModel<'a> {
    /// The root of the method chain written at `e` (through `.na` / `.stat`, no
    /// names: [`Walk::SYNTAX`]) and its calls, root first.
    fn chain_syntax<'e>(&self, e: &'e Expr) -> (&'e Expr, Vec<Link<'e>>)
    where
        'a: 'e,
    {
        let tree = self.chain(e, Walk::SYNTAX, &mut through);
        (tree.stop().unwrap_or(e), links(tree.steps))
    }

    /// `links` with every `df.transform(f)` step whose function is a lambda or a
    /// same-file def returning a step chain on its first parameter replaced by that
    /// chain (Spark calls `f(df)` on the driver: its steps are the frame's steps).
    /// Each step comes with where a finding on it points (`at`: the step, or the
    /// transform call a def body was spliced from).
    fn splice<'e>(
        &'e self,
        links: Vec<Link<'e>>,
        at: Option<&'e Expr>,
        depth: u32,
    ) -> Vec<(Link<'e>, &'e Expr)>
    where
        'a: 'e,
    {
        let mut out = Vec::with_capacity(links.len());
        for l in links {
            let (e, _, m, via) = l;
            if m == "transform"
                && via.is_none()
                && depth < MAX_SPLICE
                && let Some((param, body, def)) = self.transform_body(e)
                && let (Expr::Name(root), inner) = self.chain_syntax(body)
                && root.id.as_str() == param
                && !inner.is_empty()
            {
                let at = at.or(def.then_some(e));
                out.extend(self.splice(inner, at, depth + 1));
                continue;
            }
            out.push((l, at.unwrap_or(e)));
        }
        out
    }

    /// The function `df.transform(f)` hands its frame to ([`crate::callback::TRANSFORM`])
    /// as (first parameter, returned expression, from a def): an inline lambda, or a
    /// name whose one reaching binding is an undecorated same-file def whose body is
    /// one `return` (after an optional docstring).
    fn transform_body<'e>(&'e self, e: &'e Expr) -> Option<(&'e str, &'e Expr, bool)>
    where
        'a: 'e,
    {
        let Expr::Call(c) = e else { return None };
        let site = self.callback_where(c, |r| r.shown == crate::callback::TRANSFORM.shown)?;
        match site.func? {
            Expr::Lambda(l) => {
                let p = l.parameters.as_ref()?.iter_non_variadic_params().next()?;
                Some((p.parameter.name.as_str(), &l.body, false))
            }
            Expr::Name(n) => {
                let &[b] = self.reaching(n) else {
                    return None;
                };
                let b = self.binding(b);
                if b.kind != crate::model::BindingKind::FunctionDef {
                    return None;
                }
                let f = *self.defs.get(&b.stmt_range)?;
                if !f.decorator_list.is_empty() || f.is_async {
                    return None;
                }
                let p = f.parameters.iter_non_variadic_params().next()?;
                let body = match f.body.as_slice() {
                    [Stmt::Expr(doc), rest @ ..] if doc.value.is_string_literal_expr() => rest,
                    all => all,
                };
                let [Stmt::Return(ast::StmtReturn { value: Some(v), .. })] = body else {
                    return None;
                };
                Some((p.parameter.name.as_str(), v, true))
            }
            _ => None,
        }
    }
}

/// How many `transform` callbacks deep a fold splices (a guard against a def that
/// transforms through itself).
const MAX_SPLICE: u32 = 4;

/// The DataFrame method a `df.na.<m>` call is (`df.na.fill` = `df.fillna`).
fn na_method(m: &str) -> Option<&'static str> {
    Some(match m {
        "fill" => "fillna",
        "replace" => "replace",
        "drop" => "dropna",
        _ => return None,
    })
}

fn step<'e>(
    e: &'e Expr,
    at: &'e Expr,
    method: &'e str,
    via: Option<&'e str>,
    on_frame: bool,
) -> FoldStep<'e> {
    let row = match via {
        None => transform::frame_row(method),
        Some("na") => na_method(method).and_then(transform::frame_row),
        Some(_) => None,
    };
    FoldStep {
        expr: e,
        at,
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
                        self.out.push(render(self.model, &f));
                    }
                    visitor::walk_stmt(self, s);
                }
                fn visit_expr(&mut self, e: &'b Expr) {
                    if let Expr::Call(c) = e
                        && let Some(f) = self.model.reduce_fold(c)
                    {
                        self.out.push(render(self.model, &f));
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

    fn render(model: &SemanticModel, f: &Fold) -> String {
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
            .loop_rewrite(model)
            .map(|r| {
                let dep = if r.independent { "" } else { "(dependent)" };
                format!(" rewrite={}{dep}", r.method)
            })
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
            // a transform callback's lambda / same-file def body is spliced (no rewrite)
            (
                "for c in cols:\n    df = df.transform(lambda d: d.withColumn(c, F.lit(1)))\n",
                &["loop withColumn:project unbounded"],
            ),
            (
                "for c in cols:\n    df = df.transform(lambda d, c=c: d.withColumnRenamed(c, c.lower())).drop(c)\n",
                &["loop withColumnRenamed:project,drop:project unbounded"],
            ),
            (
                "def add(d, c):\n    \"\"\"Adds c.\"\"\"\n    return d.withColumn(c, F.lit(1)).na.fill(0)\nfor c in cols:\n    df = df.transform(add, c)\n",
                &["loop withColumn:project,na.fill:fill unbounded"],
            ),
            // a def that is not one return, a lambda not chaining on its parameter: kept
            (
                "def add(d, c):\n    d = d.withColumn(c, F.lit(1))\n    return d\nfor c in cols:\n    df = df.transform(add, c)\n",
                &["loop transform:- unbounded rewrite=transform(dependent)"],
            ),
            (
                "for c in cols:\n    df = df.transform(lambda d: spark.table(c))\n",
                &["loop transform:- unbounded rewrite=transform(dependent)"],
            ),
            // one temp name bound earlier in the same loop body (no rewrite)
            (
                "for c in cols:\n    tmp = df.withColumn(c, F.lit(1))\n    df = tmp\n",
                &["loop withColumn:project unbounded"],
            ),
            (
                "for c in cols:\n    tmp = df.transform(lambda d: d.drop(c))\n    df = tmp.na.fill(0)\n",
                &["loop drop:project,na.fill:fill unbounded"],
            ),
            // not crossed: a temp bound before the loop, two names in a row, a branch
            ("tmp = df.drop('a')\nfor c in cols:\n    df = tmp\n", &[]),
            (
                "for c in cols:\n    a = df.drop(c)\n    b = a\n    df = b\n",
                &[],
            ),
            (
                "for c in cols:\n    if c:\n        tmp = df.drop(c)\n    else:\n        tmp = df.drop('x')\n    df = tmp\n",
                &[],
            ),
            // the same rebuild seen from the other name (`tmp` carried through `df`)
            (
                "for c in cols:\n    df = tmp\n    tmp = df.drop(c)\n",
                &["loop drop:project unbounded"],
            ),
        ];
        for (src, want) in cases {
            let got = folds(&format!("{pre}{src}"));
            assert_eq!(&got, want, "{src}");
        }
    }

    /// Can the loop become one call over the items ([`LoopRewrite::independent`])?
    #[test]
    fn rewrite_eligibility() {
        let pre = "from pyspark.sql import SparkSession, DataFrame\nfrom pyspark.sql import functions as F\nspark = SparkSession.builder.getOrCreate()\ndf = spark.table('t')\ncols = ['v0', 'v1', 'v2', 'v3']\nnames = get()\n";
        let cases: &[(&str, bool)] = &[
            // withColumn: own key from the input columns
            (
                "for c in names:\n    df = df.withColumn(c, F.trim(F.col(c)))\n",
                true,
            ),
            (
                "for c in names:\n    df = df.withColumn(f'{c}_x', F.col(c) * 2)\n",
                true,
            ),
            (
                "for c in names:\n    df = df.withColumn(c + '_x', F.col(c + '_x') * 2)\n",
                true,
            ),
            (
                "for c in names:\n    df = df.withColumn(c, F.lit(c))\n",
                true,
            ),
            (
                "for c in names:\n    df = df.withColumn(c, F.expr(f'{c} * 2'))\n",
                true,
            ),
            (
                "for i in range(3):\n    df = df.withColumn(f'c{i}', F.expr(f'raw_{i} * 2'))\n",
                true,
            ),
            (
                "for i, c in enumerate(names):\n    df = df.withColumn(c, F.col(c) + i)\n",
                true,
            ),
            (
                "for c in names:\n    df = df.withColumn(c, F.col('a') + 1)\n",
                true,
            ),
            // a constant key accumulates
            (
                "for c in names:\n    df = df.withColumn('total', F.col('total') + F.col(c))\n",
                false,
            ),
            (
                "for i in range(3):\n    df = df.withColumn('n', F.col('n') + 1)\n",
                false,
            ),
            // the value reads another item's key: the previous iteration's output
            (
                "for i in range(1, 4):\n    df = df.withColumn(cols[i], F.col(cols[i - 1]) + 1)\n",
                false,
            ),
            (
                "for i in range(1, 4):\n    df = df.withColumn(f'c{i}', F.col(f'c{i - 1}'))\n",
                false,
            ),
            (
                "for i in range(1, 4):\n    df = df.withColumn(f'c{i}', df[f'c{i - 1}'] + 1)\n",
                false,
            ),
            (
                "for i in range(1, 4):\n    df = df.withColumn(f'c{i}', F.expr(f'c{i - 1} + 1'))\n",
                false,
            ),
            (
                "for i in range(1, 4):\n    df = df.withColumn(f'c{i}', F.sum(f'c{i - 1}'))\n",
                false,
            ),
            // withColumnRenamed: the old name reads the item, the new one names no other item's
            (
                "for c in names:\n    df = df.withColumnRenamed(c, c.lower())\n",
                true,
            ),
            (
                "for c in names:\n    df = df.withColumnRenamed(c, f'{c}_old')\n",
                true,
            ),
            (
                "for old, new in pairs:\n    df = df.withColumnRenamed(old, new)\n",
                true,
            ),
            (
                "for c in names:\n    df = df.withColumnRenamed('value', f'value_{c}')\n",
                false,
            ),
            (
                "for i in range(3):\n    df = df.withColumnRenamed(f'v{i}', f'v{i + 1}')\n",
                false,
            ),
            (
                "for i in range(3):\n    df = df.withColumnRenamed(cols[i], cols[i + 1])\n",
                false,
            ),
            // drop is order-free
            ("for c in names:\n    df = df.drop(c)\n", true),
        ];
        for (src, want) in cases {
            let full = format!("{pre}{src}");
            let module = ruff_python_parser::parse_module(&full)
                .expect("valid test source")
                .into_syntax();
            let model = crate::build_model(
                &module,
                ruff_text_size::TextSize::of(full.as_str()),
                crate::SemanticOptions::default(),
                &crate::NoSummaries,
            );
            let Some(Stmt::For(f)) = module.body.last() else {
                panic!("last statement is not a loop: {src}");
            };
            let fold = model.loop_fold(&f.body[0]).expect("a loop fold");
            let rw = fold.loop_rewrite(&model).expect("a rewrite shape");
            assert_eq!(rw.independent, *want, "{src}");
        }
    }
}
