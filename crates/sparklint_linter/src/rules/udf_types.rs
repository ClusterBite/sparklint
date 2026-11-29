//! UDF002 udf-in-filter, UDF006 udf-missing-return-type, UDF013 udf-whole-row-struct,
//! UDF014 udf-in-join-condition.

use ruff_python_ast::{self as ast, Expr, Operator, Stmt};
use ruff_text_size::{Ranged, TextRange};
use sparklint_semantic::columns;
use sparklint_semantic::returns::{Kind, Kinds};
use sparklint_semantic::udf_refs::{UdfCall, UdfRef, UdfRefs};
use sparklint_semantic::{Hops, SqlSiteKind, SqlText, Ty, call_arg};

use super::Rule;
use super::describe::short;
use super::helpers::*;
use super::msg::Msg;
use super::plan_facts::{Conj, conjuncts, small_side};
use super::udf_target::{Factory, Shape, UdfFn, UdfTarget, decorated_udf, udf_target};
use crate::checker::{Checker, Node};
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
    Rule::new("UDF014").call(udf_in_join).msgs(&[UDF014]),
];

const UDF002: Msg = Msg::new(
    "UDF002",
    "filter-predicate",
    "UDF {name}() used as a filter predicate — Spark cannot push it into the scan (no file or row-group skipping on it) and runs Python on every remaining row.",
)
.help("Rewrite the predicate with built-in functions. Splitting it does not help: Spark already applies the native conditions of a filter before the UDF.");
const UDF014: Msg = Msg::new(
    "UDF014",
    "join-condition",
    "UDF {name}() in {place} — Spark can't derive a join key from it, so it runs a nested-loop / cartesian join and calls Python once per row PAIR.",
)
.help("Join on a cheap equality key first (a blocking key, token or floor(x / bin)), then filter the candidate pairs with the UDF; or use built-ins (levenshtein, soundex) in the condition.");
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

/// How a UDF reference is named in a message: the called UDF as written, or the name
/// SQL text calls it by.
fn udf_name(ch: &Checker, r: &UdfRef) -> String {
    match &r.call {
        UdfCall::Python { call, .. } => short(ch, &call.func),
        UdfCall::Registered { name } => name.clone(),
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
    ch.report(msg!(UDF002, method_range(expr), name));
}

// ------------------------------------------------------------------ UDF014

/// One ANDed conjunct of a join condition, as UDF014 sees it.
enum Piece {
    /// Contains a UDF call: (UDF name, DataFrame names its arguments reference).
    Udf(String, Vec<String>),
    /// No UDF: how it constrains the join keys (PRF032's classification).
    Key(Conj),
}

/// The first UDF called inside `e` (a Python/pandas UDF value, or SQL text calling a
/// UDF registered in this file), with the frames its arguments reference.
fn udf_inside(ch: &Checker, e: &Expr) -> Option<(String, Vec<String>)> {
    let refs = match ch.model.exact_text(e) {
        Some(s) => UdfRefs::of_sql(ch.model, &SqlText::new(&s)),
        None => UdfRefs::of(ch.model, e),
    };
    let r = refs.first()?;
    let frames = match &r.call {
        UdfCall::Python { frames, .. } => frames.clone(),
        UdfCall::Registered { .. } => Vec::new(),
    };
    Some((udf_name(ch, r), frames))
}

fn pieces(ch: &Checker, e: &Expr, hops: Hops, out: &mut Vec<Piece>) {
    match e {
        Expr::List(ast::ExprList { elts, .. }) | Expr::Tuple(ast::ExprTuple { elts, .. }) => {
            for x in elts {
                pieces(ch, x, hops, out);
            }
        }
        Expr::BinOp(b) if b.op == Operator::BitAnd => {
            pieces(ch, &b.left, hops, out);
            pieces(ch, &b.right, hops, out);
        }
        Expr::Name(_) if ch.model.ty_of(e).is_column() => match ch.model.hop_one(e, hops) {
            Some((v, h)) => pieces(ch, v, h, out),
            None => out.push(Piece::Key(Conj::Unknown)),
        },
        other => {
            let mut ks = Vec::new();
            conjuncts(ch, other, Hops::DEFAULT, &mut ks);
            // An equality is a usable key even when one side is a UDF of one frame.
            if ks.contains(&Conj::Equi) {
                return out.push(Piece::Key(Conj::Equi));
            }
            match udf_inside(ch, other) {
                Some((name, frames)) => out.push(Piece::Udf(name, frames)),
                None => out.extend(ks.into_iter().map(Piece::Key)),
            }
        }
    }
}

/// The UDF to report: some conjunct calls a UDF (of both frames, when `both`), and no
/// other conjunct is a usable equality or opaque.
fn udf_without_key(ps: &[Piece], both: bool) -> Option<&str> {
    if ps
        .iter()
        .any(|p| matches!(p, Piece::Key(Conj::Equi | Conj::Unknown)))
    {
        return None;
    }
    ps.iter().find_map(|p| match p {
        Piece::Udf(n, frames) if !both || frames.len() >= 2 => Some(n.as_str()),
        _ => None,
    })
}

pub fn udf_in_join(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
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
        pieces(ch, on, Hops::DEFAULT, &mut ps);
        (small_side(ch, c, sc.receiver_ty), "a join condition")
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
        pieces(ch, pred, Hops::DEFAULT, &mut ps);
        (
            small_side(ch, jc.call, jc.receiver_ty),
            "a filter over a cross join",
        )
    };
    let Some(name) = udf_without_key(&ps, sc.method != "join").map(str::to_string) else {
        return;
    };
    let mut d = msg!(UDF014, method_range(expr), name, place = where_);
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
    for w in &t.resolved.fns {
        if w.binding
            .is_some_and(|b| ch.model.binding(b).ty.ty == Ty::Udf)
        {
            return None; // already a UDF (has its own type)
        }
        let k = match w.func {
            // `udf(lambda x: ..)`, `f = lambda x: x * 2; udf(f)`
            UdfFn::Lambda(l) => ch.model.lambda_return_kinds(l),
            UdfFn::Def(def) => ch.model.def_return_kinds(def),
        };
        acc = acc.union(k);
    }
    (!acc.is_empty()).then(|| acc.top())
}

fn is_return_type_arg(e: &Expr) -> bool {
    // `udf("int")`, `udf(IntegerType())`, `udf(T.LongType())`, `udf(returnType=...)`
    !matches!(e, Expr::Lambda(_) | Expr::Name(_))
        || matches!(e, Expr::Name(n) if n.id.as_str().ends_with("Type") || n.id.as_str().chars().all(|c| c.is_ascii_uppercase() || c == '_'))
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

/// `F.udf(fn)`, `udf(lambda ...)`, `@udf()`-style factory calls and
/// `spark.udf.register("n", fn)` without a return type.
pub fn udf_missing_return_type_call(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    let Some(t) = udf_target(ch, expr) else {
        return;
    };
    if t.factory != Factory::Udf {
        return;
    }
    if t.shape == Shape::Factory {
        if c.arguments
            .keywords
            .iter()
            .any(|k| k.arg.as_ref().is_none_or(|a| a.as_str() == "returnType"))
        {
            return;
        }
        // The function positionally or as `f=` (`F.udf(f=lambda x: ...)`).
        match t.arg {
            Some(f) if !is_return_type_arg(f) => {
                if c.arguments.args.len() >= 2 {
                    return;
                }
                if let Some(k) = target_kind(ch, &t) {
                    report(ch, k, expr.range());
                }
            }
            Some(_) => {} // `udf("int")` decorator factory
            None => {
                // `@udf()` / `@udf(useArrow=True)` decorating a def
                if let Some(Node::Stmt(Stmt::FunctionDef(fd))) = ch.parent()
                    && let Some(dec) = fd
                        .decorator_list
                        .iter()
                        .find(|d| d.expression.range() == expr.range())
                {
                    let k = def_returns(ch, fd);
                    report(
                        ch,
                        k,
                        TextRange::new(dec.range.start(), fd.name.range.end()),
                    );
                }
            }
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

/// Bare `@udf` on a def.
pub fn udf_missing_return_type_decorator(ch: &mut Checker, f: &ast::StmtFunctionDef) {
    let Some(dec) = decorated_udf(ch, f, Factory::Udf)
        .and_then(|t| t.decorator)
        .filter(|d| !matches!(d.expression, Expr::Call(_)))
    else {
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

/// A name bound (on any reaching path) to `pandas_udf(f, schema, functionType=...)` whose
/// function type is not SCALAR / SCALAR_ITER: grouped-map and grouped-agg UDFs take the whole
/// frame by design.
fn non_scalar_pandas_udf(ch: &Checker, func: &Expr) -> bool {
    let Some((reached, _)) = ch.model.hop(func, Hops::DEFAULT) else {
        return false;
    };
    reached.iter().any(|r| {
        let Some(Expr::Call(v)) = r.value else {
            return false;
        };
        call_arg(v, 2, "functionType").is_some_and(|ft| {
            !matches!(ft, Expr::Attribute(a) if matches!(a.attr.as_str(), "SCALAR" | "SCALAR_ITER"))
        })
    })
}

/// A Python/pandas UDF called with `struct("*")`, `struct(*df.columns)` or `*df.columns`.
pub fn udf_whole_row(ch: &mut Checker, c: &ast::ExprCall, _expr: &Expr) {
    if ch.model.ty_of(&c.func).ty != Ty::Udf || non_scalar_pandas_udf(ch, &c.func) {
        return;
    }
    let Some(how) = c
        .arguments
        .args
        .iter()
        .chain(c.arguments.keywords.iter().map(|k| &k.value))
        .find_map(|a| whole_row_arg(ch, a))
    else {
        return;
    };
    let udf = match &*c.func {
        Expr::Call(_) => "UDF".to_string(),
        f => format!("UDF {}", short(ch, f)),
    };
    ch.report(msg!(UDF013, c.range(), udf, how));
}
