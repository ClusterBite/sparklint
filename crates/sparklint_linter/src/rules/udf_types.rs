//! UDF002 udf-in-filter, UDF006 udf-missing-return-type, UDF013 udf-whole-row-struct,
//! UDF014 udf-in-join-condition.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr, Stmt};
use ruff_text_size::{Ranged, TextRange};
use sparklint_semantic::columns::{self, ColumnRefs};
use sparklint_semantic::condition::Conjunct;
use sparklint_semantic::fn_body::Func;
use sparklint_semantic::functions::Function;
use sparklint_semantic::returns::{self, Items, Kind, Kinds};
use sparklint_semantic::udf_refs::{UdfCall, UdfRef, UdfRefs};
use sparklint_semantic::{Hops, SparkCall, SqlSiteKind, SqlText, Ty, call_arg};

use super::Rule;
use super::describe::{args, short};
use super::helpers::*;
use super::msg::Msg;
use super::plan_facts::small_side;
use super::udf_target::{Factory, PandasKind, Shape, UdfTarget, decorated_udf, udf_target};
use crate::checker::Checker;
use crate::diagnostic::Severity;
use crate::msg;

/// UDF002/006/013/014 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[
    Rule::new("UDF002").call(udf_in_filter).msgs(&[UDF002]),
    Rule::new("UDF006")
        .stmt(udf006_stmt)
        .call(udf_missing_return_type_call)
        .msgs(&[UDF006_NON_STRING, UDF006_UNKNOWN]),
    Rule::new("UDF013").call(udf_whole_row).msgs(&[UDF013]),
    Rule::new("UDF014")
        .call(udf_in_join)
        .msgs(&[UDF014, UDF014_ONE_SIDE, UDF014_NOT_INNER]),
];

const UDF002: Msg = Msg::new(
    "UDF002",
    "filter-predicate",
    "UDF {name} used as a filter predicate — Spark cannot push it into the scan (no file or row-group skipping on it) and runs Python on every remaining row.",
)
.help("Rewrite the predicate with built-in functions. Splitting it does not help: Spark already applies the native conditions of a filter before the UDF.");
const UDF014: Msg = Msg::new(
    "UDF014",
    "join-condition",
    "UDF {name} in {place} — Spark can't derive a join key from it, so it runs a nested-loop / cartesian join and calls Python once per row PAIR.",
)
.help("Join on a cheap equality key first (a blocking key, token or floor(x / bin)), then filter the candidate pairs with the UDF; or use built-ins (levenshtein, soundex) in the condition.");
const UDF014_ONE_SIDE: Msg = Msg::new(
    "UDF014",
    "one-side",
    "Join condition with UDF {name} has no equality between the two sides — Spark runs a nested-loop / cartesian join and compares every row PAIR (the UDF itself runs once per row of its own side).",
)
.help("Add an equality between the two sides next to it (a shared key, or a bucket such as floor(x / bin) on both), and keep the rest as a filter on the matches.");
const UDF014_NOT_INNER: Msg = Msg::new(
    "UDF014",
    "not-inner",
    "UDF {name} reads both sides of a join with how=\"{how}\" — Spark evaluates such a UDF only in an inner join, so the query fails with an AnalysisException.",
)
.help("Find the matching pairs with an inner join first (an equality key, then the UDF as a filter), and join those back to the frame whose rows must be kept.");
const UDF006_HELP: &str = "Pass returnType: F.udf(fn, \"long\") / @F.udf(\"double\") / spark.udf.register(\"n\", fn, \"int\").";
const UDF006_NON_STRING: Msg = Msg::new(
    "UDF006",
    "non-string-return",
    "udf() without returnType defaults to StringType — the function returns a non-string, so results become strings (or NULL).",
)
.help(UDF006_HELP);
const UDF006_UNKNOWN: Msg = Msg::new(
    "UDF006",
    "unknown-return",
    "udf() without returnType defaults to StringType — state the return type explicitly.",
)
.help(UDF006_HELP);
const UDF013: Msg = Msg::new(
    "UDF013",
    "whole-row",
    "{udf}() gets {how} — all columns are shipped to Python and back, and Spark can't prune the unread ones from the scan.",
)
.help("Pass only the columns the function reads: f(F.col(\"a\"), F.col(\"b\")). For whole-row hashes or JSON use built-ins: xxhash64(*cols), sha2(concat_ws(...), 256), to_json(struct(\"*\")).");

fn udf006_stmt(ch: &mut Checker, stmt: &Stmt) {
    if let Stmt::FunctionDef(f) = stmt {
        udf_missing_return_type_decorator(ch, f);
    }
}

// ------------------------------------------------------------------ UDF002

/// How a UDF reference is named in a message: the called UDF as written (`is_ok()`), the
/// factory of one made in place (`F.udf(…)`), or the name SQL text calls it by.
fn udf_name(ch: &Checker, r: &UdfRef) -> String {
    match &r.call {
        UdfCall::Python { call, .. } => match &*call.func {
            Expr::Call(made) => format!("{}{}", short(ch, &made.func), args(ch, &made.arguments)),
            f => format!("{}()", short(ch, f)),
        },
        UdfCall::Registered { name } => format!("{name}()"),
    }
}

pub fn udf_in_filter(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    let sites = ch.model.sql_sites(expr);
    let Some(site) = sites.iter().find(|s| s.kind == SqlSiteKind::Condition) else {
        return;
    };
    let Some(pred) = site.arg else {
        return;
    };
    let refs = match &site.text {
        Some(q) => UdfRefs::of_sql(ch.model, q),
        None => UdfRefs::of(ch.model, pred),
    };
    let Some(name) = refs.first().map(|r| udf_name(ch, r)) else {
        return;
    };
    // A few rows, or rows built on the driver: no files to skip, next to no Python work.
    if ch
        .model
        .spark_call_named(expr, &["filter", "where"])
        .is_some_and(|sc| ch.model.frame_size(sc.receiver).fits_driver())
    {
        return;
    }
    ch.report(msg!(UDF002, method_range(expr), name));
}

// ------------------------------------------------------------------ UDF014

/// One ANDed conjunct of a join condition, as UDF014 sees it.
enum Piece {
    /// Contains a UDF call.
    Udf(UdfPiece),
    /// No UDF: how it constrains the join keys (PRF032's classification).
    Key(Conjunct),
}

struct UdfPiece {
    /// The first UDF called.
    name: String,
    /// DataFrame names its arguments reference.
    frames: Vec<String>,
    /// Every UDF called reads columns of one join side only.
    one_side: bool,
}

/// The arguments of a UDF call read one side of a join for certain: one column in all,
/// or only columns written on one frame (`a.x, a["y"]`).
fn reads_one_side(ch: &Checker, call: &ast::ExprCall, frames: &[String]) -> bool {
    let mut columns = 0;
    let mut on_frame = true;
    for a in call
        .arguments
        .args
        .iter()
        .chain(call.arguments.keywords.iter().map(|k| &k.value))
    {
        let refs = ColumnRefs::of(ch.model, a);
        if refs.unknown || refs.star {
            return false;
        }
        columns += refs.names.len();
        on_frame &= refs.names.is_empty()
            || (matches!(a, Expr::Attribute(_) | Expr::Subscript(_))
                && columns::column_name(ch.model, a).is_some());
    }
    columns <= 1 || (on_frame && frames.len() == 1)
}

/// The UDFs called inside `e` (a Python/pandas UDF value, or SQL text calling a UDF
/// registered in this file).
fn udf_inside(ch: &Checker, e: &Expr) -> Option<UdfPiece> {
    let refs = match ch.model.exact_text(e) {
        Some(s) => UdfRefs::of_sql(ch.model, &SqlText::new(&s)),
        None => UdfRefs::of(ch.model, e),
    };
    let r = refs.first()?;
    let frames = match &r.call {
        UdfCall::Python { frames, .. } => frames.clone(),
        UdfCall::Registered { .. } => Vec::new(),
    };
    let one_side = !refs.opaque
        && refs.refs.iter().all(|r| match &r.call {
            UdfCall::Python { call, frames } => reads_one_side(ch, call, frames),
            UdfCall::Registered { .. } => false,
        });
    Some(UdfPiece {
        name: udf_name(ch, r),
        frames,
        one_side,
    })
}

/// The pieces of a join / filter condition: one per top-level conjunct of its
/// condition tree (`model.condition`).
fn pieces(ch: &Checker, e: &Expr, out: &mut Vec<Piece>) {
    let cond = ch.model.condition(e);
    for n in cond.conjuncts() {
        let k = n.conjunct();
        // An equality is a usable key even when one side is a UDF of one frame.
        if k == Conjunct::Equi {
            out.push(Piece::Key(k));
            continue;
        }
        out.push(match n.expr.and_then(|x| udf_inside(ch, x)) {
            Some(u) => Piece::Udf(u),
            None => Piece::Key(k),
        });
    }
}

/// The UDF to report: some conjunct calls a UDF (of both frames, when `both`), and no
/// other conjunct is a usable equality or opaque. One that may read both sides goes
/// before one that reads a single side.
fn udf_without_key(ps: &[Piece], both: bool) -> Option<&UdfPiece> {
    if ps
        .iter()
        .any(|p| matches!(p, Piece::Key(Conjunct::Equi | Conjunct::Unknown)))
    {
        return None;
    }
    ps.iter()
        .filter_map(|p| match p {
            Piece::Udf(u) if !both || u.frames.len() >= 2 => Some(u),
            _ => None,
        })
        .min_by_key(|u| u.one_side)
}

/// The join type of `sc` when it is written out and neither inner nor cross.
fn not_inner(ch: &Checker, sc: &SparkCall) -> Option<String> {
    let how = ch.model.exact_text(sc.arg(2, "how")?)?;
    let plain = how.to_ascii_lowercase();
    (!matches!(plain.as_str(), "inner" | "cross")).then_some(how)
}

/// The UDF of a conjunct that reads the joined frame and another one.
fn udf_of_both_sides<'p>(sc: &SparkCall, ps: &'p [Piece]) -> Option<&'p UdfPiece> {
    let Some(Expr::Name(other)) = call_arg(sc.call, 0, "other") else {
        return None;
    };
    ps.iter().find_map(|p| match p {
        Piece::Udf(u) if u.frames.len() >= 2 && u.frames.iter().any(|f| *f == *other.id) => Some(u),
        _ => None,
    })
}

pub fn udf_in_join(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    let Some(sc) = ch
        .model
        .spark_call_named(expr, &["join", "filter", "where"])
    else {
        return;
    };
    if !sc.is_dataframe() {
        return;
    }
    let mut ps = Vec::new();
    let (small, where_) = if sc.method == "join" {
        let Some(on) = sc.arg(1, "on") else {
            return;
        };
        pieces(ch, on, &mut ps);
        // Fails with or without an equality key next to it.
        if let Some(u) = udf_of_both_sides(&sc, &ps)
            && let Some(how) = not_inner(ch, &sc)
        {
            ch.report(msg!(
                UDF014_NOT_INNER,
                method_range(expr),
                name = u.name,
                how
            ));
            return;
        }
        (small_side(ch, &sc), "a join condition")
    } else {
        // `a.crossJoin(b).where(udf(a.x, b.y))` / `a.join(b).filter(...)`: the filter
        // is evaluated per row pair when it reads both sides.
        let Some(jc) = ch
            .model
            .spark_call_named(sc.receiver, &["crossJoin", "join"])
        else {
            return;
        };
        if !jc.is_dataframe() || (jc.method == "join" && jc.arg(1, "on").is_some()) {
            return;
        }
        let Some(pred) = sc.arg(0, "condition") else {
            return;
        };
        pieces(ch, pred, &mut ps);
        (small_side(ch, &jc), "a filter over a cross join")
    };
    let Some(u) = udf_without_key(&ps, sc.method != "join") else {
        return;
    };
    let mut d = if u.one_side {
        msg!(UDF014_ONE_SIDE, method_range(expr), name = u.name)
    } else {
        msg!(UDF014, method_range(expr), name = u.name, place = where_)
    };
    if small {
        d = d.with_severity(Severity::Info);
    }
    ch.report(d);
}

// ------------------------------------------------------------------ UDF006

/// What a decorated def returns (see [`sparklint_semantic::returns`]).
fn def_returns(ch: &Checker, f: &ast::StmtFunctionDef) -> Kind {
    ch.model.def_return_kinds(f).top()
}

/// What the wrapped function returns, joined over every binding of a name argument
/// (`None` unless every binding is a plain lambda or def).
fn target_kind(ch: &Checker, t: &UdfTarget) -> Option<Kind> {
    if !t.resolved.complete() {
        return None;
    }
    let mut acc = Kinds::EMPTY;
    for f in &t.resolved.known {
        // The name holds what the decorator made of the function.
        if f.decorated() {
            return None;
        }
        acc = acc.union(match f.func {
            // `udf(lambda x: ..)`, `f = lambda x: x * 2; udf(f)`
            Func::Lambda(l) => ch.model.lambda_return_kinds(l),
            Func::Def(def) => ch.model.def_return_kinds(def),
        });
    }
    (!acc.is_empty()).then(|| acc.top())
}

/// The verdict over what the function returns: StringType is wrong for a
/// non-string, worth stating for an unknown, fine for strings / None.
fn report(ch: &mut Checker, kind: Kind, range: TextRange) {
    let (sev, m) = match kind {
        Kind::NonStr => (Severity::Warning, &UDF006_NON_STRING),
        Kind::Unknown => (Severity::Info, &UDF006_UNKNOWN),
        _ => return,
    };
    ch.report(msg!(m, range).with_severity(sev));
}

/// `F.udf(fn)`, `udf(lambda ...)`, `udf()(fn)` and `spark.udf.register("n", fn)` without a return type.
pub fn udf_missing_return_type_call(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    let Some(t) = udf_target(ch, expr) else {
        return;
    };
    if t.factory != Factory::Udf {
        return;
    }
    if t.shape == Shape::Factory {
        if t.arg.is_some()
            && !t.return_type_given(ch)
            && let Some(k) = target_kind(ch, &t)
        {
            report(ch, k, expr.range());
        }
        return;
    }
    // `register("n", f)` / `register("n", f=f)` without a return type
    let positional = if t.keyword { 1 } else { 2 };
    if t.shape == Shape::Register
        && c.arguments.args.len() == positional
        && call_arg(c, 2, "returnType").is_none()
        && !c.arguments.keywords.iter().any(|k| k.arg.is_none())
        && let Some(k) = target_kind(ch, &t)
    {
        report(ch, k, method_range(expr));
    }
}

/// `@udf`, `@udf()`, `@udf(useArrow=True)`, `@held_factory` on a def.
pub fn udf_missing_return_type_decorator(ch: &mut Checker, f: &ast::StmtFunctionDef) {
    let Some(t) = decorated_udf(ch, f, Factory::Udf) else {
        return;
    };
    let Some(dec) = t.decorator.filter(|_| !t.return_type_given(ch)) else {
        return;
    };
    let k = def_returns(ch, f);
    report(ch, k, TextRange::new(dec.range.start(), f.name.range.end()));
}

// ------------------------------------------------------------------ UDF013

/// `<frame>.columns`, or an unfiltered comprehension over it (`[F.col(c) for c in df.columns]`).
fn all_columns(ch: &Checker, e: &Expr) -> bool {
    columns::all_columns(ch.model, e)
}

/// `"*"` / `F.col("*")` / `df["*"]`.
fn star_column(ch: &Checker, e: &Expr) -> bool {
    columns::column_name(ch.model, e).as_deref() == Some("*")
}

/// How a UDF argument passes the whole row, if it does.
fn whole_row_arg(ch: &Checker, e: &Expr) -> Option<&'static str> {
    match e {
        Expr::Starred(st) if all_columns(ch, &st.value) => Some("every column as an argument"),
        Expr::Call(c)
            if ch.model.is_spark_function(&c.func, "struct") && c.arguments.keywords.is_empty() =>
        {
            let args = &c.arguments.args;
            let whole = args.iter().any(|a| match a {
                Expr::Starred(st) => all_columns(ch, &st.value),
                _ => star_column(ch, a) || (args.len() == 1 && all_columns(ch, a)),
            });
            whole.then_some("the whole row as a struct")
        }
        // `row = F.struct("*"); f(row)`: a name bound once, one hop.
        Expr::Name(_) => {
            let (v, _) = ch.model.hop_one(e, Hops::DEFAULT)?;
            if matches!(v, Expr::Name(_)) {
                return None;
            }
            whole_row_arg(ch, v)
        }
        _ => None,
    }
}

/// A pandas / Arrow UDF Spark calls once per group, or whose function type can't be read
/// ([`UdfTarget::pandas_kind`]).
fn grouped_target(ch: &Checker, t: &UdfTarget) -> bool {
    t.pandas_kinds(ch)
        .iter()
        .any(|k| k.per_group() || *k == PandasKind::Unknown)
}

/// The UDF the callee is on each path that reaches it (`None`: not readable there): an
/// inline `udf(..)` call, a name bound to one, or a decorated def.
fn callee_targets<'a: 't, 't>(ch: &Checker<'a>, func: &'t Expr) -> Vec<Option<UdfTarget<'t>>> {
    if let Some(t) = udf_target(ch, func) {
        return vec![Some(t)];
    }
    let Some((reached, _)) = ch.model.hop(func, Hops::DEFAULT) else {
        return vec![None];
    };
    reached
        .iter()
        .map(|r| match r.value {
            Some(v) => udf_target(ch, v),
            None => {
                let f = ch.model.def_of(r.binding)?;
                [Factory::Udf, Factory::PandasUdf, Factory::ArrowUdf]
                    .into_iter()
                    .find_map(|k| decorated_udf(ch, f, k))
            }
        })
        .collect()
}

/// The parameter of `func` that holds the row when argument `at` of the call passes it:
/// `*args` for a starred column list, else the parameter a struct lands in.
fn row_param<'e>(f: &Function<'e>, c: &ast::ExprCall, at: usize) -> Option<&'e ast::Parameter> {
    let args = &c.arguments.args;
    match args.get(at) {
        Some(Expr::Starred(_)) => f.vararg(),
        Some(_) if args[..at].iter().any(Expr::is_starred_expr) => None,
        Some(_) => f.positional().nth(at),
        None => {
            let name = c.arguments.keywords.get(at - args.len())?.arg.as_ref()?;
            f.params().find(|p| p.name.as_str() == name.as_str())
        }
    }
}

/// Whether `func` computes on every column of the row in `row`: it loops over the values
/// (`for x in row`, `row.asDict().items()`, `range(len(row))`) or hands them all to
/// `sum` / `max` / `numpy.array`. Then no column is left to drop. Not when it makes text of
/// them (`str`, `join`, `hashlib`, `json`): built-ins do that for a whole row.
fn uses_every_column(ch: &Checker, func: Func, row: &ast::Parameter) -> bool {
    struct V<'c, 'a> {
        ch: &'c Checker<'a>,
        row: TextRange,
        every: bool,
        text: bool,
    }
    impl V<'_, '_> {
        fn is_row(&self, e: &Expr, hops: Hops) -> bool {
            let model = self.ch.model;
            match e {
                Expr::Name(n) => match model.single_binding(n) {
                    Some(b) if model.binding(b).range == self.row => true,
                    _ => (model.hop_one(e, hops)).is_some_and(|(v, left)| self.is_row(v, left)),
                },
                Expr::Call(c) => match &*c.func {
                    Expr::Attribute(a) => {
                        matches!(a.attr.as_str(), "asDict" | "items" | "values")
                            && self.is_row(&a.value, hops)
                    }
                    f => {
                        let q = model.qualified_name(f);
                        let first = c.arguments.args.first();
                        match q.as_deref() {
                            // `range(len(row))`
                            Some("builtins.range") => first.is_some_and(|a| {
                                matches!(a, Expr::Call(l)
                                    if model.qualified_name(&l.func).as_deref() == Some("builtins.len")
                                        && l.arguments.args.first().is_some_and(|r| self.is_row(r, hops)))
                            }),
                            Some(q) if returns::items_of(q).passes_items() => {
                                c.arguments.args.iter().any(|a| self.is_row(a, hops))
                            }
                            _ => false,
                        }
                    }
                },
                _ => false,
            }
        }
    }
    impl<'b> Visitor<'b> for V<'_, '_> {
        fn visit_stmt(&mut self, s: &'b Stmt) {
            if let Stmt::For(f) = s {
                self.every |= self.is_row(&f.iter, Hops::DEFAULT);
            }
            visitor::walk_stmt(self, s);
        }
        fn visit_comprehension(&mut self, c: &'b ast::Comprehension) {
            self.every |= self.is_row(&c.iter, Hops::DEFAULT);
            visitor::walk_comprehension(self, c);
        }
        fn visit_expr(&mut self, e: &'b Expr) {
            if let Expr::Call(c) = e {
                let q = self.ch.model.qualified_name(&c.func).unwrap_or_default();
                self.text |= matches!(q.as_str(), "builtins.str" | "builtins.repr")
                    || q.starts_with("hashlib.")
                    || q.starts_with("json.")
                    || matches!(&*c.func, Expr::Attribute(a) if a.attr.as_str() == "join");
                let all = matches!(q.as_str(), "numpy.array" | "numpy.asarray")
                    || (returns::items_of(&q) == Items::Reduce && q != "builtins.len");
                self.every |= all
                    && (c.arguments.args.first()).is_some_and(|a| self.is_row(a, Hops::DEFAULT));
            }
            visitor::walk_expr(self, e);
        }
    }
    let mut v = V {
        ch,
        row: row.name.range(),
        every: false,
        text: false,
    };
    match func {
        Func::Def(f) => v.visit_body(&f.body),
        Func::Lambda(l) => v.visit_expr(&l.body),
    }
    v.every && !v.text
}

/// A Python/pandas UDF called with `struct("*")`, `struct(*df.columns)` or `*df.columns`.
pub fn udf_whole_row(ch: &mut Checker, c: &ast::ExprCall, _expr: &Expr) {
    if ch.model.ty_of(&c.func).ty != Ty::Udf {
        return;
    }
    let Some((at, how)) = c
        .arguments
        .args
        .iter()
        .chain(c.arguments.keywords.iter().map(|k| &k.value))
        .enumerate()
        .find_map(|(i, a)| Some((i, whole_row_arg(ch, a)?)))
    else {
        return;
    };
    let targets = callee_targets(ch, &c.func);
    // Grouped-map and grouped-agg UDFs take the whole frame by design.
    if targets.iter().flatten().any(|t| grouped_target(ch, t)) {
        return;
    }
    let every_column = targets.iter().all(|t| {
        t.as_ref().is_some_and(|t| {
            t.factory == Factory::Udf
                && t.resolved.complete()
                && t.resolved
                    .known
                    .iter()
                    .all(|f| row_param(f, c, at).is_some_and(|p| uses_every_column(ch, f.func, p)))
        })
    });
    if every_column {
        return;
    }
    let udf = match &*c.func {
        Expr::Call(_) => "UDF".to_string(),
        f => format!("UDF {}", short(ch, f)),
    };
    ch.report(msg!(UDF013, c.range(), udf, how));
}
