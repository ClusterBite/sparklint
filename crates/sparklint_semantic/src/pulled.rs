//! "Does this expression hold rows pulled from Spark, and how did they get here?"
//!
//! A `collect()` / `toLocalIterator()` / `toPandas()` result travels through Python
//! before a rule sees it: a name, an index or a slice, a comprehension over the rows,
//! `list(..)` / `sorted(..)`, a pandas column and its `.tolist()`, `iterrows()`.
//! [`SemanticModel::pulled_rows`] follows an expression back to the pull and answers
//! with one [`Pulled`] per way the rows got there:
//!
//! - the [`Pull`]: the pull call (also the overlap site of the rules that report the
//!   rows), the pulled frame, its receiver type, the classifier's [`Run`] (one pull
//!   list: [`crate::call_run`]'s unbounded driver pulls) and the [`Size`] verdict of
//!   the pulled frame;
//! - the [`PathStep`]s the rows took, outermost first, with the expression each step
//!   produced;
//! - what the expression [`Holds`] now (a row list, a row iterator, one row, values
//!   derived per row, a local frame, a pandas column).
//!
//! When the pull is out of sight (a helper's return value), the type oracle's
//! `from_spark` list / pandas facts still say the value came from Spark: a [`Pulled`]
//! without a pull, sized by the oracle type.
//!
//! Names are followed through every reaching binding (up to [`NAME_HOPS`] names
//! deep); a comprehension follows its first generator; wraps follow every positional
//! argument. A step that makes no sense for what it is applied to (`len` of an
//! iterator is the rule's call, but `rows.tolist()` or `[0]` on an iterator is not a
//! path) drops that way.
//!
//! The questions the sinks ask about a way live here too, so every sink gets the same
//! answer for the same value:
//!
//! - how many rows reach the expression: [`Pulled::fits_driver`] (the pulled frame
//!   fits the driver, or a bounded slice / an index on the way keeps a few of them);
//! - whether the rows serve only this site: [`SemanticModel::serves_only_here`]
//!   (every name on the way read once), [`Pulled::through_names`] /
//!   [`Pulled::through_names_and_wraps`] (the pulled value itself, unprocessed);
//! - element values or text joined from them: [`Holds::values`],
//!   [`Holds::spelled_values`], [`Holds::walked_per_row`], [`Holds::counted_by_len`];
//! - pulled values anywhere inside an expression: [`SemanticModel::pulled_inside`].
//!
//! ACT004 (row iteration), ACT008 (collect fed back into a filter), ACT009 (driver
//! compute over a collect) and DBX016 (catalog listings) keep only their sink patterns
//! and wording; other callers ask [`SemanticModel::pull_call`] for the pull list.

use ruff_python_ast::{self as ast, Expr};
use ruff_text_size::{Ranged, TextSize};

use crate::call_run::{Recv, Returns, Run};
use crate::chain::{End, Tree, Walk};
use crate::constant::int_literal;
use crate::facts::Facts;
use crate::model::{BindingId, SemanticModel};
use crate::pandas_api::{self, Shape};
use crate::returns::{self, Items};
use crate::size::Size;
use crate::spark_call::attribute_call;
use crate::transform;
use crate::types::{Elem, Ty};
use crate::values::Hops;

/// What an expression holds after the rows' path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Holds {
    /// A list of rows (`df.collect()`, `rows[1:]`, `list(it)`).
    RowList,
    /// Rows to iterate once (`df.toLocalIterator()`, `pdf.iterrows()`,
    /// `enumerate(rows)`): not indexable, no `len()`.
    RowIter,
    /// One row (`df.collect()[0]`).
    Row,
    /// Values derived from the rows (`[r.id for r in rows]`, `pdf["id"].tolist()`,
    /// `rdd.collectAsMap()`).
    Values,
    /// A pandas frame on the driver (`df.toPandas()`).
    PandasFrame,
    /// Another driver-side frame or array (`df.toArrow()`, `psdf.to_numpy()`).
    OtherFrame,
    /// One column (or a derived frame view) of a pandas frame (`pdf["id"]`, `pdf.id`).
    Series,
    /// One string joined from pulled values (`",".join(map(str, ids))`), e.g. the
    /// text of a SQL `IN (..)` list.
    Text,
}

impl Holds {
    /// Several rows (a list or an iterator of them).
    pub fn rows(self) -> bool {
        matches!(self, Holds::RowList | Holds::RowIter)
    }

    /// A collection of pulled values a Python loop / builtin walks element by element:
    /// rows or values derived from them.
    pub fn values(self) -> bool {
        matches!(self, Holds::RowList | Holds::RowIter | Holds::Values)
    }

    /// A driver-side frame (pandas, Arrow, numpy).
    pub fn frame(self) -> bool {
        matches!(self, Holds::PandasFrame | Holds::OtherFrame)
    }

    /// What text interpolation (an f-string hole in SQL text) spells out as a list of
    /// pulled values: the [`Self::values`] themselves (`{tuple(ids)}`), or one string
    /// already joined from them (`{\",\".join(ids)}`).
    pub fn spelled_values(self) -> bool {
        self.values() || self == Holds::Text
    }

    /// A builtin that walks its argument item by item (`sum`, `max`, `set`, `sorted`)
    /// gets one item per pulled row: rows, values derived per row, a pandas column. A
    /// local frame walks its column labels; one row or one string is not the rows.
    pub fn walked_per_row(self) -> bool {
        matches!(
            self,
            Holds::RowList | Holds::RowIter | Holds::Values | Holds::Series
        )
    }

    /// `len(..)` counts the pulled rows: a row / value list, a pandas column, a local
    /// frame (its rows); an iterator has no `len()`.
    pub fn counted_by_len(self) -> bool {
        matches!(
            self,
            Holds::RowList | Holds::Values | Holds::Series | Holds::PandasFrame | Holds::OtherFrame
        )
    }
}

/// One step of the rows' path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PathStep {
    /// `rows[0]`, `pdf[0]`.
    Index,
    /// `rows[1:]`, `rows[:n]`.
    Slice,
    /// `[f(r) for r in rows]` (the first generator's iterable).
    Comprehension,
    /// A name, through the binding followed.
    Name(BindingId),
    /// `list(..)`, `sorted(..)`, `set(..)`, `tuple(..)`, `reversed(..)`, `enumerate(..)`,
    /// `zip(..)`, `iter(..)`.
    Wrap,
    /// A pandas column or frame operation (`pdf["id"]`, `pdf.id`, `pdf.dropna()`).
    Pandas,
    /// A column's values (`.tolist()`, `.to_list()`, `.unique()`).
    ColumnValues,
    /// One item per row of a local frame (`pdf.iterrows()`, `itertuples()`,
    /// `to_dict("records")`, `table.to_pylist()`).
    FrameRows,
    /// `sep.join(values)` with a constant separator (also over `map(f, values)`).
    Join,
}

/// A pull of rows to the driver.
#[derive(Debug, Clone, Copy)]
pub struct Pull<'e> {
    /// The pull call (`df.collect()`): the overlap site.
    pub call: &'e Expr,
    /// The pulled frame (the call's receiver).
    pub frame: &'e Expr,
    /// The receiver type (`DataFrame`, `RDD`, pandas-on-Spark frame).
    pub recv: Ty,
    /// The method as written (`collect`, `toPandas`).
    pub method: &'static str,
    /// The classifier's answer for the call.
    pub run: Run,
    /// The size verdict of the pulled frame.
    pub size: Size,
}

/// One way rows pulled from Spark reach an expression.
#[derive(Debug, Clone)]
pub struct Pulled<'e> {
    /// The pull; `None` when only the type oracle knows the value came from Spark.
    pub pull: Option<Pull<'e>>,
    /// The steps from the expression asked about back to the pull, outermost first,
    /// each with the expression it produced.
    pub path: Vec<(PathStep, &'e Expr)>,
    /// The innermost expression: the pull call, or the expression the oracle typed.
    pub at: &'e Expr,
    /// What the expression holds.
    pub holds: Holds,
    /// The size verdict of the pulled frame (the oracle type's, without a pull).
    pub size: Size,
}

impl<'e> Pulled<'e> {
    /// What reaches the expression fits in driver memory: the pulled frame does (see
    /// [`Size::fits_driver`]), or a bounded slice / an index on the way keeps only a few
    /// of its rows (`rows[:5]`, `rows[-3:]`, `rows[0]`), whatever the pull cost.
    pub fn fits_driver(&self) -> bool {
        self.size.fits_driver() || self.path.iter().any(|(s, e)| takes_few(*s, e))
    }

    /// The pull's own value, held through names only (`rows = df.collect()`; `rows`).
    pub fn through_names(&self) -> bool {
        self.path
            .iter()
            .all(|(s, _)| matches!(s, PathStep::Name(_)))
    }

    /// The pulled rows unprocessed: through names and wraps only (`list(..)`,
    /// `sorted(..)`, `enumerate(..)`).
    pub fn through_names_and_wraps(&self) -> bool {
        self.path
            .iter()
            .all(|(s, _)| matches!(s, PathStep::Name(_) | PathStep::Wrap))
    }

    /// The expression is the pull call itself.
    pub fn direct(&self) -> bool {
        self.path.is_empty() && self.pull.is_some()
    }

    /// The expression step `i` of [`Self::path`] was applied to.
    pub fn inner(&self, i: usize) -> &'e Expr {
        self.path.get(i + 1).map_or(self.at, |(_, e)| e)
    }

    /// The bindings followed on the way, outermost first.
    pub fn bindings(&self) -> impl Iterator<Item = BindingId> + '_ {
        self.path.iter().filter_map(|(s, _)| match s {
            PathStep::Name(b) => Some(*b),
            _ => None,
        })
    }

    /// Whether the path has a step of this kind (`PathStep::Name(_)` matches any name).
    pub fn has(&self, step: PathStep) -> bool {
        self.path.iter().any(|(s, _)| match (s, step) {
            (PathStep::Name(_), PathStep::Name(_)) => true,
            (a, b) => *a == b,
        })
    }
}

/// A step that keeps only a few of the rows it is applied to: an index, or a slice
/// bounded from either end (`rows[:n]`, `rows[-3:]`, `rows[-5:-1]`; not `rows[1:]`,
/// `rows[:-1]` or `rows[::2]`).
fn takes_few(step: PathStep, e: &Expr) -> bool {
    let negative =
        |b: &Option<Box<Expr>>| b.as_deref().and_then(int_literal).is_some_and(|n| n < 0);
    match (step, e) {
        (PathStep::Index, _) => true,
        (PathStep::Slice, Expr::Subscript(sub)) => match &*sub.slice {
            Expr::Slice(sl) => (sl.upper.is_some() && !negative(&sl.upper)) || negative(&sl.lower),
            _ => false,
        },
        _ => false,
    }
}

/// The ONE pull list: an unbounded pull of rows (or a local frame) to the driver.
pub fn pulls_rows(run: Run) -> bool {
    run.unbounded_pull()
}

/// A method of `ty` that pulls rows (for receivers the oracle cannot type).
pub fn pull_method(ty: Ty, method: &str) -> bool {
    crate::call_run::run_of_ty(ty, method).is_some_and(pulls_rows)
}

/// The iterable of a comprehension that only re-packs its rows' fields, with no
/// filter (`[(r[0], r.b) for r in rows]`, `[r.asDict() for r in rows]`, `(r for r in
/// rows)`): the rows pass through it unprocessed.
pub fn repacked_rows(e: &Expr) -> Option<&Expr> {
    let (elt, gens) = match e {
        Expr::ListComp(c) => (&*c.elt, &c.generators),
        Expr::Generator(c) => (&*c.elt, &c.generators),
        _ => return None,
    };
    let [g] = gens.as_slice() else { return None };
    let Expr::Name(t) = &g.target else {
        return None;
    };
    if !g.ifs.is_empty() {
        return None;
    }
    let var = t.id.as_str();
    let field = |x: &Expr| -> bool {
        let base = match x {
            Expr::Subscript(s)
                if matches!(&*s.slice, Expr::StringLiteral(_) | Expr::NumberLiteral(_)) =>
            {
                &*s.value
            }
            Expr::Attribute(a) => &*a.value,
            Expr::Call(c) if c.arguments.is_empty() => match &*c.func {
                Expr::Attribute(a) if a.attr.as_str() == "asDict" => &*a.value,
                _ => return false,
            },
            Expr::Name(_) => x,
            _ => return false,
        };
        matches!(base, Expr::Name(n) if n.id.as_str() == var)
    };
    let ok = match elt {
        Expr::Tuple(tp) => tp.elts.iter().all(field),
        Expr::List(l) => l.elts.iter().all(field),
        other => field(other),
    };
    ok.then_some(&g.iter)
}

/// How many names deep a value is followed (`rows = df.collect()`; `ids = rows`).
pub const NAME_HOPS: u32 = crate::values::NAME_HOPS;
/// How many steps deep the walk goes.
const MAX_DEPTH: u32 = 16;

/// What a pandas method gives back on a driver-side frame: the pandas method table
/// (`iterrows()` one item per row, `tolist()` a column's values, `columns` metadata;
/// not `items()`: one `(label, column)` pair per column).
fn pandas_shape(m: &str) -> Option<Shape> {
    pandas_api::on_pandas(m)
}

/// `orient="records"` (positional or keyword) on a `to_dict` call.
fn records_orient(c: &ast::ExprCall) -> bool {
    let arg = c
        .arguments
        .args
        .first()
        .or_else(|| c.arguments.find_keyword("orient").map(|k| &k.value));
    matches!(arg, Some(Expr::StringLiteral(s)) if s.value.to_str() == "records")
}

/// What a step makes of the rows it is applied to (`None`: not a path); `pairs` = the
/// wrap is `enumerate` / `zip`.
fn after(step: PathStep, inner: Holds, e: &Expr, pairs: bool) -> Option<Holds> {
    use Holds::*;
    match step {
        PathStep::Name(_) => Some(inner),
        PathStep::Comprehension => {
            matches!(inner, RowList | RowIter | Values | Series).then_some(Values)
        }
        PathStep::Wrap => match inner {
            RowList | RowIter if pairs => Some(RowIter),
            RowList | RowIter => Some(RowList),
            Values | Series => Some(Values),
            _ => None,
        },
        PathStep::Index => match inner {
            RowList => Some(Row),
            PandasFrame | Series => Some(Series),
            _ => None,
        },
        PathStep::Slice => {
            matches!(inner, RowList | Values | PandasFrame | Series).then_some(inner)
        }
        PathStep::Pandas => match (inner, e) {
            (PandasFrame, Expr::Subscript(s)) if matches!(&*s.slice, Expr::List(_)) => {
                Some(PandasFrame)
            }
            (PandasFrame, Expr::Attribute(a))
                if pandas_shape(a.attr.as_str()) == Some(Shape::Metadata) =>
            {
                None
            }
            // A boolean mask keeps the frame's rows that match (`pdf[pdf.a > 1]`).
            (PandasFrame, Expr::Subscript(s)) if is_mask(&s.slice) => Some(PandasFrame),
            // A frame / Series of the same kind (`pdf.dropna()`, `pdf.sort_values(..)`).
            (PandasFrame | Series, _)
                if method_name(e).and_then(pandas_shape) == Some(Shape::Same) =>
            {
                Some(if method_name(e) == Some("to_frame") {
                    PandasFrame
                } else {
                    inner
                })
            }
            // Any other method result (`pdf.head(5)`, `pdf.to_dict()`) has an unknown shape:
            // only its values / columns are followed.
            (PandasFrame | Series, _) => Some(Series),
            _ => None,
        },
        // `uq = pdf["id"].unique()` then `uq.tolist()`: an array's values stay values.
        PathStep::ColumnValues => {
            matches!(inner, PandasFrame | Series | OtherFrame | Values).then_some(Values)
        }
        PathStep::Join => matches!(inner, RowList | RowIter | Values | Series).then_some(Text),
        PathStep::FrameRows => match (inner, method_name(e)) {
            (OtherFrame, Some("to_pylist")) => Some(RowList),
            (PandasFrame, Some(m)) => match pandas_shape(m) {
                Some(Shape::Dict) => Some(RowList),
                Some(Shape::RowIter) => Some(RowIter),
                _ => None,
            },
            _ => None,
        },
    }
}

/// `pdf[pdf.a > 1]`, `pdf[(a) & (b)]`, `pdf[~m]`: a row mask, not a column key.
fn is_mask(key: &Expr) -> bool {
    match key {
        Expr::Compare(_) => true,
        Expr::UnaryOp(u) => u.op == ast::UnaryOp::Invert,
        Expr::BinOp(b) => matches!(b.op, ast::Operator::BitAnd | ast::Operator::BitOr),
        _ => false,
    }
}

fn method_name(e: &Expr) -> Option<&str> {
    match e {
        Expr::Call(c) => match &*c.func {
            Expr::Attribute(a) => Some(a.attr.as_str()),
            _ => None,
        },
        _ => None,
    }
}

impl<'a> SemanticModel<'a> {
    /// `e` as a pull of rows to the driver (see [`pulls_rows`]): a DataFrame, RDD or
    /// pandas-on-Spark call that pulls the whole result.
    pub fn pull_call<'e>(&self, e: &'e Expr) -> Option<Pull<'e>>
    where
        'a: 'e,
    {
        let run = self.call_run(e)?;
        let Recv::Ty(recv @ (Ty::DataFrame | Ty::Rdd | Ty::PandasOnSparkFrame)) = run.recv else {
            return None;
        };
        if !pulls_rows(run.run) {
            return None;
        }
        let sc = run.spark?;
        Some(Pull {
            call: e,
            frame: sc.receiver,
            recv,
            method: run.method,
            run: run.run,
            size: self.frame_size(sc.receiver),
        })
    }

    /// Every way rows pulled from Spark reach `e` (see the module docs), in walk
    /// order; empty when `e` holds none.
    pub fn pulled_rows<'e>(&self, e: &'e Expr) -> Vec<Pulled<'e>>
    where
        'a: 'e,
    {
        self.pulled_walk(e, 0, 0)
    }

    /// Whether the rows of way `p` serve only the expression asked about: every name
    /// on the way is read once (rows also used elsewhere are on the driver anyway).
    pub fn serves_only_here(&self, p: &Pulled) -> bool {
        p.bindings().all(|b| self.binding_uses(b).count() == 1)
    }

    /// Every way pulled rows reach `e` or a part of it: the outermost parts that hold
    /// pulled values ([`Self::pulled_rows`] of `e` first, then of each part, not
    /// looking inside a part that holds some and never into a `lambda` body). The
    /// values an f-string hole is built from: `{ids}`, `{tuple(r.id for r in
    /// df.collect())}`, `{",".join(..)}`, `{str(ids)[1:-1]}`; `{rows[0].id}` holds one
    /// row.
    pub fn pulled_inside<'e>(&self, e: &'e Expr) -> Vec<Pulled<'e>>
    where
        'a: 'e,
    {
        use ruff_python_ast::visitor::{self, Visitor};
        struct W<'m, 'a, 'e> {
            model: &'m SemanticModel<'a>,
            out: Vec<Pulled<'e>>,
        }
        impl<'a: 'e, 'e> Visitor<'e> for W<'_, 'a, 'e> {
            fn visit_expr(&mut self, e: &'e Expr) {
                let ways = self.model.pulled_rows(e);
                if !ways.is_empty() {
                    self.out.extend(ways);
                } else if !matches!(e, Expr::Lambda(_)) {
                    visitor::walk_expr(self, e);
                }
            }
        }
        let mut w = W {
            model: self,
            out: Vec::new(),
        };
        w.visit_expr(e);
        w.out
    }

    /// The values `sep.join(values)` joins: one argument, a constant string
    /// separator; `map(f, values)` is looked through.
    fn joined<'e>(&self, c: &'e ast::ExprCall) -> Option<&'e Expr> {
        let Expr::Attribute(a) = &*c.func else {
            return None;
        };
        if a.attr.as_str() != "join" || !c.arguments.keywords.is_empty() {
            return None;
        }
        let [arg] = c.arguments.args.as_ref() else {
            return None;
        };
        self.exact_text(&a.value)?;
        if let Expr::Call(m) = arg
            && self.qualified_name(&m.func).as_deref() == Some("builtins.map")
            && m.arguments.keywords.is_empty()
            && let [_, values] = m.arguments.args.as_ref()
        {
            return Some(values);
        }
        Some(arg)
    }

    fn pull_holds(&self, p: &Pull) -> Holds {
        match p.run.returns {
            Returns::Rows => Holds::RowList,
            Returns::RowIter => Holds::RowIter,
            Returns::Row => Holds::Row,
            Returns::LocalFrame if self.ty_of(p.call).ty == Ty::PandasFrame => Holds::PandasFrame,
            Returns::LocalFrame => Holds::OtherFrame,
            // `psdf.to_dict("records")`: one record per row.
            Returns::Values if matches!(p.call, Expr::Call(c) if records_orient(c)) => {
                Holds::RowList
            }
            Returns::Values => Holds::Values,
            Returns::Map | Returns::Value | Returns::Nothing | Returns::StatementResult => {
                Holds::Values
            }
        }
    }

    /// The oracle's answer for `e` when no pull is in sight: a list / pandas frame
    /// produced on the driver from a Spark value.
    fn oracle_pulled<'e>(&self, e: &'e Expr) -> Option<Pulled<'e>> {
        let t = self.ty_of(e);
        if !t.facts.from_spark {
            return None;
        }
        let holds = match t.ty {
            Ty::List(Elem::Row | Elem::Unknown) => Holds::RowList,
            Ty::List(_) => Holds::Values,
            Ty::PandasFrame => Holds::PandasFrame,
            _ => return None,
        };
        Some(Pulled {
            pull: None,
            path: Vec::new(),
            at: e,
            holds,
            size: t.size(),
        })
    }

    fn pulled_walk<'e>(&self, e: &'e Expr, depth: u32, hops: u32) -> Vec<Pulled<'e>>
    where
        'a: 'e,
    {
        let key = (e.range(), depth, hops);
        if depth > MAX_DEPTH || self.not_pulled.borrow().contains(&key) {
            return Vec::new();
        }
        let out = self.pulled_step(e, depth, hops);
        if out.is_empty() && self.uses_final {
            self.not_pulled.borrow_mut().insert(key);
        }
        out
    }

    fn pulled_step<'e>(&self, e: &'e Expr, depth: u32, hops: u32) -> Vec<Pulled<'e>>
    where
        'a: 'e,
    {
        let mut out = Vec::new();
        if let Some(p) = self.pull_call(e) {
            let holds = self.pull_holds(&p);
            out.push(Pulled {
                pull: Some(p),
                path: Vec::new(),
                at: e,
                holds,
                size: p.size,
            });
            return out;
        }
        // One step `step` producing `e` over `inner`'s ways.
        // Whether some way reached a part of `e` (kept or not): the oracle then has
        // nothing to add (`list(pdf)` is the column labels, whatever its type says).
        let mut reached = false;
        let mut push =
            |out: &mut Vec<Pulled<'e>>, step: PathStep, inner: Vec<Pulled<'e>>, pairs| {
                reached |= !inner.is_empty();
                for mut p in inner {
                    if let Some(h) = after(step, p.holds, e, pairs) {
                        p.holds = h;
                        p.path.insert(0, (step, e));
                        out.push(p);
                    }
                }
            };
        let d = depth + 1;
        match e {
            Expr::Name(n) if hops < NAME_HOPS => {
                for b in self.reaching(n) {
                    let Some(v) = self.binding(*b).value else {
                        continue;
                    };
                    if v.range() != e.range() {
                        let inner = self.pulled_walk(v, d, hops + 1);
                        push(&mut out, PathStep::Name(*b), inner, false);
                    }
                }
            }
            Expr::ListComp(_) | Expr::SetComp(_) | Expr::DictComp(_) | Expr::Generator(_) => {
                let first = match e {
                    Expr::ListComp(c) => c.generators.first(),
                    Expr::SetComp(c) => c.generators.first(),
                    Expr::DictComp(c) => c.generators.first(),
                    Expr::Generator(c) => c.generators.first(),
                    _ => None,
                };
                if let Some(g) = first {
                    let inner = self.pulled_walk(&g.iter, d, hops);
                    push(&mut out, PathStep::Comprehension, inner, false);
                }
            }

            Expr::Call(c) => {
                // Builtins that pass the rows of their argument(s) through.
                let items = self
                    .qualified_name(&c.func)
                    .map_or(Items::No, |q| returns::items_of(&q));
                if items.passes_items() {
                    // `enumerate` / `zip` / `iter` give an iterator, not a list.
                    let pairs = items.iterator();
                    for a in &c.arguments.args {
                        let inner = self.pulled_walk(a, d, hops);
                        push(&mut out, PathStep::Wrap, inner, pairs);
                    }
                } else if let Some(values) = self.joined(c) {
                    let inner = self.pulled_walk(values, d, hops);
                    push(&mut out, PathStep::Join, inner, false);
                } else if let Some((_, recv, m)) = attribute_call(e) {
                    let step = match pandas_shape(m) {
                        Some(Shape::Values) => PathStep::ColumnValues,
                        Some(Shape::RowIter) => PathStep::FrameRows,
                        Some(Shape::Dict) if records_orient(c) => PathStep::FrameRows,
                        _ if m == "to_pylist" => PathStep::FrameRows,
                        _ => PathStep::Pandas,
                    };
                    let inner = self.pulled_walk(recv, d, hops);
                    push(&mut out, step, inner, false);
                }
            }
            Expr::Subscript(s) => {
                let step = match &*s.slice {
                    Expr::Slice(_) => PathStep::Slice,
                    k if int_literal(k).is_some() => PathStep::Index,
                    _ => PathStep::Pandas,
                };
                let inner = self.pulled_walk(&s.value, d, hops);
                push(&mut out, step, inner, false);
            }
            Expr::Attribute(a) => {
                let inner = self.pulled_walk(&a.value, d, hops);
                push(&mut out, PathStep::Pandas, inner, false);
            }
            _ => {}
        }
        if !reached && let Some(p) = self.oracle_pulled(e) {
            out.push(p);
        }
        out
    }
}

impl SemanticModel<'_> {
    /// The size of the frame `e` with the whole file known: its type's, or what only the
    /// finished model can say of a name: every value it holds fits the driver when typed
    /// again (a name is typed before the items later added to a list it selects), or an
    /// assert says how many rows it has ([`crate::checked`]): `assert df.count() == 1` runs
    /// on the frame it is made of, or the rows pulled here are compared with few. Rules
    /// about the size of a frame ask this; type inference reads the facts.
    pub fn frame_size(&self, e: &Expr) -> Size {
        // `self.spark.sql("SELECT 1").alias("n")` beside a frame: of unknown type, but its
        // chain says how many rows it has.
        let t = self.ty_of(e);
        let size = match t.is_unknown() {
            true => Size::of(&self.frame_facts(e)),
            false => t.size(),
        };
        if size.fits_driver() {
            return size;
        }
        if let Some(rows) = self.checked_rows.get(&e.range()) {
            return size.asserted(*rows);
        }
        if let Some(rows) = self.rows_counted(e) {
            return size.asserted(rows);
        }
        if !e.is_name_expr() {
            return size;
        }
        self.values_of(e, Hops::DEFAULT)
            .and_then(|vs| vs.iter().map(|v| self.ty_of(v).facts).reduce(Facts::meet))
            .map(|f| Size::of(&f))
            .filter(|s| s.fits_driver())
            .unwrap_or(size)
    }

    /// The most rows of `e` when an assert counts the frame it is made of, on every way:
    /// `assert df.count() == 3` for `df`, `df.select("a")` and a name that holds it.
    fn rows_counted(&self, e: &Expr) -> Option<u64> {
        if self.counted_rows.is_empty() {
            return None;
        }
        let tree = self.chain(e, Walk::DEFAULT, &mut |e| {
            let (call, recv, m) = attribute_call(e)?;
            transform::frame_row(m)?
                .adds_no_rows(self, call)
                .then_some(recv)
        });
        self.rows_counted_in(&tree, e.start())
    }

    fn rows_counted_in(&self, tree: &Tree, pull: TextSize) -> Option<u64> {
        let ways: Vec<&Tree> = match &tree.end {
            End::Root(_) => return None,
            End::Unknown(e) => return self.rows_asserted(e.as_name_expr()?, pull),
            End::Arms(arms) => arms.iter().collect(),
            End::Names(n, values) => match self.rows_asserted(n, pull) {
                Some(rows) => return Some(rows),
                None => values.iter().map(|(_, t)| t).collect(),
            },
        };
        let rows = ways.iter().map(|t| self.rows_counted_in(t, pull));
        rows.collect::<Option<Vec<_>>>()?.into_iter().max()
    }

    /// The number of an `assert n.count() == 3` on the same rows that runs whenever the
    /// code at `pull` does.
    fn rows_asserted(&self, n: &ast::ExprName, pull: TextSize) -> Option<u64> {
        let [b] = self.reaching(n) else {
            return None;
        };
        let scope = self.function_scope_at(pull);
        let ways = self.ways_to(pull);
        self.binding_uses(*b).find_map(|u| {
            let at = u.range.start();
            let rows = self.counted_rows.get(&at)?;
            // The count itself still reads everything.
            (at != pull
                && self.function_scope_of(u.scope) == scope
                && self.ways_to(at).whenever(&ways))
            .then_some(*rows)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_python_ast::Stmt;
    use ruff_text_size::TextSize;

    const PRELUDE: &str = "from pyspark.sql import SparkSession\n\
        import pyspark.pandas as ps\n\
        spark = SparkSession.builder.getOrCreate()\n\
        df = spark.table(\"t\")\n\
        psdf = ps.read_table(\"t\")\n";

    /// One way, summarised: (pull method or `oracle`, steps outermost first, holds,
    /// fits the driver).
    type Way = (String, Vec<&'static str>, Holds, bool);

    fn step_name(s: PathStep) -> &'static str {
        match s {
            PathStep::Index => "index",
            PathStep::Slice => "slice",
            PathStep::Comprehension => "comp",
            PathStep::Name(_) => "name",
            PathStep::Wrap => "wrap",
            PathStep::Pandas => "pandas",
            PathStep::ColumnValues => "values",
            PathStep::FrameRows => "frame-rows",
            PathStep::Join => "join",
        }
    }

    /// The ways rows reach the value of the last statement of `src` (after PRELUDE).
    fn ways(src: &str) -> Vec<Way> {
        let full = format!("{PRELUDE}{src}");
        let m = ruff_python_parser::parse_module(&full)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(full.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let Some(Stmt::Expr(last)) = m.body.last() else {
            panic!("last statement must be an expression: {src}");
        };
        model
            .pulled_rows(&last.value)
            .iter()
            .map(|p| {
                (
                    p.pull
                        .map_or("oracle".to_string(), |x| x.method.to_string()),
                    p.path.iter().map(|(s, _)| step_name(*s)).collect(),
                    p.holds,
                    p.fits_driver(),
                )
            })
            .collect()
    }

    fn w(pull: &str, steps: &[&'static str], holds: Holds, fits: bool) -> Way {
        (pull.to_string(), steps.to_vec(), holds, fits)
    }

    /// One case per path shape (and per way a step drops).
    /// A frame changed on every branch of a loop: 40 values behind each of its names.
    /// Following each way on its own takes minutes.
    #[test]
    fn many_branches() {
        let branches: String = (0..40)
            .map(|i| format!("    elif op == {i}:\n        d = d.withColumn('c{i}', d.a)\n"))
            .collect();
        let src = format!("d = df\nfor op in ops:\n    if op:\n        d = d.limit(3)\n{branches}");
        assert_eq!(ways(&format!("{src}d.select('a')")), vec![]);
        assert_eq!(ways(&format!("{src}[r for r in d.collect()]")).len(), 1);
    }

    #[test]
    fn path_shapes() {
        use Holds::*;
        let cases: &[(&str, &[Way])] = &[
            // direct pulls: the one pull list
            ("df.collect()", &[w("collect", &[], RowList, false)]),
            (
                "df.toLocalIterator()",
                &[w("toLocalIterator", &[], RowIter, false)],
            ),
            ("df.toPandas()", &[w("toPandas", &[], PandasFrame, false)]),
            ("df.toArrow()", &[w("toArrow", &[], OtherFrame, false)]),
            ("df.rdd.collect()", &[w("collect", &[], RowList, false)]),
            (
                "df.rdd.collectAsMap()",
                &[w("collectAsMap", &[], Values, false)],
            ),
            (
                "psdf.to_pandas()",
                &[w("to_pandas", &[], PandasFrame, false)],
            ),
            // pandas-on-Spark rows and values: the pandas method table's pulls
            ("psdf.iterrows()", &[w("iterrows", &[], RowIter, false)]),
            (
                "psdf.to_dict(\"records\")",
                &[w("to_dict", &[], RowList, false)],
            ),
            ("psdf.to_dict()", &[w("to_dict", &[], Values, false)]),
            ("psdf[\"a\"].to_list()", &[w("to_list", &[], Values, false)]),
            (
                "ps.DataFrame({\"a\": [1, 2]})[\"a\"].to_list()",
                &[w("to_list", &[], Values, true)],
            ),
            ("psdf[\"a\"].unique()", &[]),
            ("psdf.items()", &[]),
            // a self-bounded pull is no pull of the rows; the oracle still knows its
            // list came from Spark (and fits the driver)
            ("df.take(5)", &[w("oracle", &[], RowList, true)]),
            ("df.first()", &[]),
            // size verdict of the pulled frame
            ("df.limit(5).collect()", &[w("collect", &[], RowList, true)]),
            (
                "spark.createDataFrame([(1,)], [\"a\"]).collect()",
                &[w("collect", &[], RowList, true)],
            ),
            // index / slice
            ("df.collect()[0]", &[w("collect", &["index"], Row, true)]),
            (
                "df.collect()[1:]",
                &[w("collect", &["slice"], RowList, false)],
            ),
            ("df.toLocalIterator()[0]", &[]),
            // a slice bounded from either end keeps a few rows (the size verdict of the
            // way); one that drops a few keeps the rest
            (
                "df.collect()[:5]",
                &[w("collect", &["slice"], RowList, true)],
            ),
            (
                "df.collect()[-3:]",
                &[w("collect", &["slice"], RowList, true)],
            ),
            (
                "df.collect()[:-1]",
                &[w("collect", &["slice"], RowList, false)],
            ),
            (
                "df.collect()[::2]",
                &[w("collect", &["slice"], RowList, false)],
            ),
            (
                "rows = df.collect()\n[r.id for r in rows[:5]]",
                &[w("collect", &["comp", "slice", "name"], Values, true)],
            ),
            // comprehension (first generator)
            (
                "[r.id for r in df.collect()]",
                &[w("collect", &["comp"], Values, false)],
            ),
            (
                "{r.k: r.v for r in df.toLocalIterator()}",
                &[w("toLocalIterator", &["comp"], Values, false)],
            ),
            ("[c for c in df.toPandas()]", &[]),
            // names: every reaching binding
            (
                "rows = df.collect()\nrows",
                &[w("collect", &["name"], RowList, false)],
            ),
            (
                "if x:\n    rows = df.collect()\nelse:\n    rows = df.limit(3).collect()\nrows",
                &[
                    w("collect", &["name"], RowList, false),
                    w("collect", &["name"], RowList, true),
                ],
            ),
            (
                "rows = df.collect()\nids = [r.id for r in rows]\nids",
                &[w("collect", &["name", "comp", "name"], Values, false)],
            ),
            // past NAME_HOPS names the oracle's from_spark list type answers
            (
                "a = df.collect()\nb = a\nc = b\nd = c\ne = d\ne",
                &[w(
                    "oracle",
                    &["name", "name", "name", "name"],
                    RowList,
                    false,
                )],
            ),
            // wraps
            (
                "list(df.toLocalIterator())",
                &[w("toLocalIterator", &["wrap"], RowList, false)],
            ),
            (
                "enumerate(df.collect())",
                &[w("collect", &["wrap"], RowIter, false)],
            ),
            (
                "sorted(set(r.id for r in df.collect()))",
                &[w("collect", &["wrap", "wrap", "comp"], Values, false)],
            ),
            ("list(df.toPandas())", &[]),
            // pandas columns
            (
                "df.toPandas()[\"id\"]",
                &[w("toPandas", &["pandas"], Series, false)],
            ),
            (
                "pdf = df.toPandas()\npdf[\"id\"].tolist()",
                &[w("toPandas", &["values", "pandas", "name"], Values, false)],
            ),
            (
                "list(df.toPandas().id)",
                &[w("toPandas", &["wrap", "pandas"], Values, false)],
            ),
            ("list(df.toPandas().columns)", &[]),
            // frame rows
            (
                "df.toPandas().iterrows()",
                &[w("toPandas", &["frame-rows"], RowIter, false)],
            ),
            (
                "df.toPandas().to_dict(\"records\")",
                &[w("toPandas", &["frame-rows"], RowList, false)],
            ),
            (
                "df.toArrow().to_pylist()",
                &[w("toArrow", &["frame-rows"], RowList, false)],
            ),
            // derived frames keep the rows: same-kind methods and row masks
            (
                "df.toPandas().sort_values(\"a\").iterrows()",
                &[w("toPandas", &["frame-rows", "pandas"], RowIter, false)],
            ),
            (
                "pdf = df.toPandas()\npdf[pdf.a > 1].itertuples()",
                &[w(
                    "toPandas",
                    &["frame-rows", "pandas", "name"],
                    RowIter,
                    false,
                )],
            ),
            (
                "df.toPandas()[\"a\"].to_frame()",
                &[w("toPandas", &["pandas", "pandas"], PandasFrame, false)],
            ),
            (
                "iter(df.collect())",
                &[w("collect", &["wrap"], RowIter, false)],
            ),
            // a bounded result is not a frame of all rows
            ("df.toPandas().head(5).iterrows()", &[]),
            // method results of unknown shape: only their values / columns are followed
            (
                "df.toPandas().to_dict().items()",
                &[w("toPandas", &["pandas", "pandas"], Series, false)],
            ),
            // one (label, Series) pair per column, not per row
            (
                "df.toPandas().items()",
                &[w("toPandas", &["pandas"], Series, false)],
            ),
            // an array's values (`unique()` held in a name, then `tolist()`)
            (
                "uq = df.toPandas()[\"id\"].unique()\nuq.tolist()",
                &[w(
                    "toPandas",
                    &["values", "name", "values", "pandas"],
                    Values,
                    false,
                )],
            ),
            // one string joined from pulled values (constant separator; `map` looked through)
            (
                "\",\".join(str(r.id) for r in df.collect())",
                &[w("collect", &["join", "comp"], Text, false)],
            ),
            (
                "ids = [r.id for r in df.collect()]\ns = \",\".join(map(str, ids))\ns",
                &[w("collect", &["name", "join", "name", "comp"], Text, false)],
            ),
            (
                "\",\".join(r.id for r in df.limit(5).collect())",
                &[w("collect", &["join", "comp"], Text, true)],
            ),
            ("\",\".join(df.columns)", &[]),
            ("sep = f()\nsep.join(r.id for r in df.collect())", &[]),
            ("\",\".join(df.toPandas())", &[]),
            // not pulled rows
            ("[1, 2, 3]", &[]),
            ("df.select(\"a\")", &[]),
        ];
        let bad: Vec<String> = cases
            .iter()
            .filter(|(src, want)| ways(src) != *want)
            .map(|(src, _)| format!("{src:?}: {:?}", ways(src)))
            .collect();
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    #[test]
    fn holds_groups() {
        use Holds::*;
        assert!(RowList.rows() && RowIter.rows() && !Values.rows() && !Row.rows());
        assert!(Values.values() && RowList.values() && !Series.values());
        assert!(PandasFrame.frame() && OtherFrame.frame() && !Series.frame());
        assert!(Text.spelled_values() && Values.spelled_values() && !Row.spelled_values());
        assert!(RowIter.walked_per_row() && Series.walked_per_row());
        assert!(!PandasFrame.walked_per_row() && !Text.walked_per_row());
        assert!(PandasFrame.counted_by_len() && !RowIter.counted_by_len());
        assert!(!Row.counted_by_len() && !Text.counted_by_len());
    }

    /// The model, the module and the last statement's value of `src` (after PRELUDE).
    fn with_last<R>(src: &str, f: impl FnOnce(&SemanticModel, &Expr) -> R) -> R {
        let full = format!("{PRELUDE}{src}");
        let m = ruff_python_parser::parse_module(&full)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(full.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let Some(Stmt::Expr(last)) = m.body.last() else {
            panic!("last statement must be an expression: {src}");
        };
        f(&model, &last.value)
    }

    /// The questions the sinks ask about each way: (few rows, through names only,
    /// through names and wraps, serves only here).
    #[test]
    fn way_questions() {
        // (few rows, through names only, through names and wraps, serves only here)
        type Answers = (bool, bool, bool, bool);
        let cases: &[(&str, &[Answers])] = &[
            ("df.collect()", &[(false, true, true, true)]),
            ("df.limit(5).collect()", &[(true, true, true, true)]),
            ("rows = df.collect()\nrows", &[(false, true, true, true)]),
            (
                "rows = df.collect()\nprint(rows)\nrows",
                &[(false, true, true, false)],
            ),
            ("list(df.collect())", &[(false, false, true, true)]),
            ("df.collect()[:5]", &[(true, false, false, true)]),
            ("df.collect()[1:]", &[(false, false, false, true)]),
            ("df.collect()[-2:]", &[(true, false, false, true)]),
            ("df.collect()[0]", &[(true, false, false, true)]),
            (
                "[r.id for r in df.collect()]",
                &[(false, false, false, true)],
            ),
            (
                "rows = df.collect()\n[r.id for r in rows[:5]]",
                &[(true, false, false, true)],
            ),
        ];
        for (src, want) in cases {
            let got: Vec<_> = with_last(src, |m, e| {
                m.pulled_rows(e)
                    .iter()
                    .map(|p| {
                        (
                            p.fits_driver(),
                            p.through_names(),
                            p.through_names_and_wraps(),
                            m.serves_only_here(p),
                        )
                    })
                    .collect()
            });
            assert_eq!(got, *want, "{src}");
        }
    }

    /// Ways reaching parts of an expression (holds per way, in walk order).
    #[test]
    fn pulled_inside_parts() {
        use Holds::*;
        let cases: &[(&str, &[Holds])] = &[
            ("ids = [r.id for r in df.collect()]\nf\"{ids}\"", &[Values]),
            (
                "s = \",\".join(str(r.id) for r in df.collect())\nf\"({s})\"",
                &[Text],
            ),
            ("rows = df.collect()\n(lambda: rows)", &[]),
            ("f\"{1}\"", &[]),
            // inline in the hole: no name in between
            ("f\"{tuple(r.id for r in df.collect())}\"", &[Values]),
            (
                "f\"({','.join(str(r.id) for r in df.collect())})\"",
                &[Text],
            ),
            (
                "ids = [r.id for r in df.collect()]\nf\"({str(ids)[1:-1]})\"",
                &[Values],
            ),
            // the outermost part holding pulled values: one row, not the rows
            ("rows = df.collect()\nf\"{rows[0].id}\"", &[Row]),
        ];
        for (src, want) in cases {
            let got: Vec<Holds> = with_last(src, |m, e| {
                m.pulled_inside(e).iter().map(|p| p.holds).collect()
            });
            assert_eq!(got, *want, "{src}");
        }
    }

    #[test]
    fn one_pull_list() {
        for (ty, m, want) in [
            (Ty::DataFrame, "collect", true),
            (Ty::DataFrame, "toLocalIterator", true),
            (Ty::DataFrame, "toPandas", true),
            (Ty::DataFrame, "toArrow", true),
            (Ty::DataFrame, "take", false),
            (Ty::DataFrame, "count", false),
            (Ty::Rdd, "collect", true),
            (Ty::PandasOnSparkFrame, "to_pandas", true),
            (Ty::PandasOnSparkFrame, "iterrows", true),
            (Ty::PandasOnSparkFrame, "to_list", true),
            (Ty::PandasOnSparkFrame, "unique", false),
            (Ty::PandasOnSparkFrame, "dropna", false),
        ] {
            assert_eq!(pull_method(ty, m), want, "{ty:?}.{m}");
        }
    }
}
