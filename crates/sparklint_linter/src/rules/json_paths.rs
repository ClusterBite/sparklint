//! PRF054 repeated-get-json-object.
//!
//! Every `get_json_object` call parses its JSON string from the start, so a projection
//! that takes N paths out of one column parses that column N times for every row. One
//! written chain of projections and filters is judged as a whole: Spark merges the
//! projections, and unmerged they would parse just as often. A column written again on
//! the way (`withColumn("body", ..)`) is another column from there on.

use ruff_python_ast::{self as ast, Expr};
use ruff_text_size::Ranged;
use sparklint_semantic::chain::{self, Walk};
use sparklint_semantic::columns::{ColumnRefs, column_name};
use sparklint_semantic::transform::{Renames, frame_row};
use sparklint_semantic::{SparkCall, call_arg};

use super::Rule;
use super::describe::short;
use super::helpers::*;
use super::msg::Msg;
use super::plan::column_key;
use crate::checker::{Checker, Node};
use crate::msg;

/// PRF054 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[Rule::new("PRF054")
    .call(repeated_get_json_object)
    .msgs(&[PRF054])];

const PRF054: Msg = Msg::new(
    "PRF054",
    "repeated-paths",
    "get_json_object() takes {n} paths out of {column}: Spark parses the whole JSON string {n} times for every row.",
)
.help("Parse it once: F.from_json(column, schema) with a schema of only the fields you need, then read them as struct fields. For top-level fields F.json_tuple(column, \"a\", \"b\") does the same without a schema.");

/// Fewer paths than this out of one column are left alone.
const MIN_PATHS: usize = 4;

/// The steps of one chain: projections, and filters (they may read the JSON too).
const STEPS: &[&str] = &["select", "withColumn", "withColumns", "filter", "where"];

/// The paths read out of one column.
struct Parsed<'e> {
    key: String,
    column: &'e Expr,
    first: &'e Expr,
    paths: Vec<String>,
    /// The next step still finds the same values under this name.
    open: bool,
}

fn step<'e>(ch: &Checker<'e>, e: &'e Expr) -> Option<SparkCall<'e>> {
    ch.model
        .spark_call_named(e, STEPS)
        .filter(SparkCall::is_dataframe)
}

fn repeated_get_json_object(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    let Some(sc) = step(ch, expr) else { return };
    let enclosing = (0..).map_while(|i| match ch.ancestor(i) {
        Some(Node::Expr(e)) => Some(e),
        _ => None,
    });
    if !chain::outermost(expr, enclosing, |o| step(ch, o).is_some()) {
        return;
    }
    let tree = ch.model.chain(expr, Walk::SYNTAX, &mut |s| {
        step(ch, s).map(|sc| sc.receiver)
    });
    let mut found: Vec<Parsed> = Vec::new();
    // Innermost step first, so `first` is the first call as written.
    for sc in tree.steps.iter().rev().filter_map(|s| step(ch, s)) {
        let args = &sc.call.arguments;
        for a in args
            .args
            .iter()
            .chain(args.keywords.iter().map(|k| &k.value))
        {
            walk_exprs(a, &mut |e| add_path(ch, e, &mut found));
        }
        close_rewritten(ch, &sc, &mut found);
    }
    found.retain(|p| p.paths.len() >= MIN_PATHS);
    if found.is_empty() || ch.model.frame_size(sc.receiver).fits_driver() {
        return;
    }
    for p in found {
        let n = p.paths.len();
        let column = match column_name(ch.model, p.column) {
            Some(name) => format!("\"{name}\""),
            None => short(ch, p.column),
        };
        ch.report(msg!(PRF054, p.first.range(), n, column));
    }
}

/// Closes the columns that hold other values, or none, after this step.
fn close_rewritten(ch: &Checker, sc: &SparkCall, found: &mut [Parsed]) {
    let renames = frame_row(sc.method).and_then(|r| r.renames(ch.model, sc.call));
    for p in found.iter_mut().filter(|p| p.open) {
        let refs = ColumnRefs::of(ch.model, p.column);
        let any_in = |names: &[String]| {
            refs.names.iter().any(|r| {
                names.iter().any(|n| {
                    n.eq_ignore_ascii_case(r)
                        || r.split('.')
                            .next()
                            .is_some_and(|top| n.eq_ignore_ascii_case(top))
                })
            })
        };
        p.open = match &renames {
            Some(Renames::Kept) => true,
            Some(Renames::Changed(names)) => !refs.unknown && !any_in(names),
            Some(Renames::Picked(names)) => !refs.unknown && any_in(names),
            None => false,
        };
    }
}

/// Adds `e` to the column it parses when it is a `get_json_object(column, path)` call.
/// The same path twice counts once.
fn add_path<'e>(ch: &Checker<'e>, e: &'e Expr, found: &mut Vec<Parsed<'e>>) {
    let Expr::Call(c) = e else { return };
    if !ch.model.is_spark_function(&c.func, "get_json_object") {
        return;
    }
    let (Some(column), Some(path)) = (call_arg(c, 0, "col"), call_arg(c, 1, "path")) else {
        return;
    };
    let key = column_key(ch, column);
    let path = ch
        .model
        .exact_text(path)
        .unwrap_or_else(|| ch.slice(path.range()).to_string());
    match found.iter_mut().find(|p| p.open && p.key == key) {
        Some(p) if p.paths.contains(&path) => {}
        Some(p) => p.paths.push(path),
        None => found.push(Parsed {
            key,
            column,
            first: e,
            paths: vec![path],
            open: true,
        }),
    }
}
