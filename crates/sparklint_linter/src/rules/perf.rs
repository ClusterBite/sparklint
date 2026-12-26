//! PRF — plan & shuffle performance: PRF001, PRF002, PRF003, PRF005, PRF029, PRF031.

use ruff_python_ast::{self as ast, Expr, Stmt};
use ruff_text_size::Ranged;
use sparklint_semantic::computed_over::InputRows;
use sparklint_semantic::condition::JoinCond;
use sparklint_semantic::facts::PerKey;
use sparklint_semantic::fold::{Fold, FoldStep};
use sparklint_semantic::storage_level::StorageLevel;
use sparklint_semantic::transform::Narrow;
use sparklint_semantic::{Ty, call_arg};

use super::Rule;
use super::helpers::*;
use super::msg::Msg;
use crate::checker::Checker;
use crate::diagnostic::{Fix, Severity};
use crate::fix_text::one_line;
use crate::msg;
use crate::rewrites;

/// PRF001/002/003/005/029/031 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[
    Rule::new("PRF001")
        .stmt(prf001_stmt)
        .call(withcolumn_reduce)
        .msgs(&[PRF001_LOOP, PRF001_REDUCE]),
    Rule::new("PRF002")
        .stmt(prf002_stmt)
        .call(column_op_reduce)
        .msgs(&[PRF002, PRF002_REDUCE]),
    Rule::new("PRF003")
        .call(cartesian_join)
        .msgs(&[PRF003_CROSS_JOIN, PRF003_JOIN]),
    Rule::new("PRF005").call(global_window).msgs(&[
        PRF005,
        PRF005_SQL,
        PRF005_GROUPS,
        PRF005_WRITTEN,
    ]),
    Rule::new("PRF031").call(running_collect_list).msgs(&[
        PRF031,
        PRF031_GLOBAL,
        PRF031_SQL,
        PRF031_SQL_GLOBAL,
    ]),
    Rule::new("PRF029")
        .call(replicated_storage_level)
        .msgs(&[PRF029, PRF029_LOOP]),
];

const PRF001_LOOP: Msg = Msg::new(
    "PRF001",
    "loop",
    ".withColumn() in a loop adds one projection per iteration — use withColumns()/select().",
)
.help("Build all expressions first, then apply them once: df.withColumns({{name: expr, ...}}) (Spark >= 3.3) or df.select(\"*\", *exprs).");
const PRF001_REDUCE: Msg = Msg::new(
    "PRF001",
    "reduce",
    "functools.reduce(...withColumn...) adds one projection per element — use withColumns()/select().",
);
const PRF002_HELP: &str = "Build the full list first: df.withColumnsRenamed({{old: new, ...}}) (Spark >= 3.4), df.drop(*cols), or one df.select(...).";
const PRF002: Msg = Msg::new(
    "PRF002",
    "loop",
    ".{method}() in a loop adds one plan node per iteration — batch it into one call.",
)
.help(PRF002_HELP);
const PRF002_REDUCE: Msg = Msg::new(
    "PRF002",
    "reduce",
    "functools.reduce(...{method}...) adds one plan node per element — batch it into one call.",
)
.help(PRF002_HELP);
const PRF003_HELP: &str = "Join on a key (df.join(other, \"key\", \"inner\")); for a scalar, aggregate it first so one side has one row.";
const PRF003_CROSS_JOIN: Msg = Msg::new(
    "PRF003",
    "cross-join",
    "Cartesian product: crossJoin() produces |A|×|B| rows.",
)
.help(PRF003_HELP);
const PRF003_JOIN: Msg = Msg::new(
    "PRF003",
    "join-without-condition",
    "Cartesian product: join() without a condition produces |A|×|B| rows.",
)
.help(PRF003_HELP);
const PRF005: Msg = Msg::new(
    "PRF005",
    "global-window",
    "Window without partitionBy() moves all rows into a single partition.",
)
.help("Add Window.partitionBy(<key>) if the value may start again per key, or use df.agg(...) for global totals. A number that has to run over all rows is fine on a small table; on a large one use F.monotonically_increasing_id(), which needs no order.");
const PRF005_SQL: Msg = Msg::new(
    "PRF005",
    "sql-global-window",
    "Window in SQL without PARTITION BY moves all rows into a single partition.",
)
.help("Add PARTITION BY <key> to the OVER clause if the value may start again per key, or use GROUP BY for global totals. A number that has to run over all rows is fine on a small table; on a large one use monotonically_increasing_id(), which needs no order.");
const PRF005_GROUPS: Msg = Msg::new(
    "PRF005",
    "global-window-over-groups",
    "Window without a partition key over a grouped result: all groups go to a single partition. Fine for a few groups, slow for millions.",
)
.help("Leave it when the number of groups stays small (a ranking of categories, a daily total). Otherwise add a partition key.");
const PRF005_WRITTEN: Msg = Msg::new(
    "PRF005",
    "global-window-over-written-rows",
    "Window without a partition key over rows written in the code: one partition holds these few rows easily.",
)
.help("Fine as it is. Add a partition key before a real table takes the place of these rows.");
const PRF031_HELP: &str = "For all values per key use df.groupBy(k).agg(F.sort_array(F.{name}(F.struct(order_col, value)))); for the last n values bound the frame, e.g. .rowsBetween(-n, Window.currentRow).";
const PRF031: Msg = Msg::new(
    "PRF031",
    "running-window",
    "{name}() over a running window (ordered, frame from the partition start to the current row) gives every row its own growing array: O(N²) elements per partition.",
)
.help(PRF031_HELP);
const PRF031_GLOBAL: Msg = Msg::new(
    "PRF031",
    "running-window-unpartitioned",
    "{name}() over a running window (ordered, frame from the partition start to the current row) gives every row its own growing array: O(N²) elements per partition. The window has no partitionBy(), so all rows land in one partition.",
)
.help(PRF031_HELP);
const PRF031_SQL_HELP: &str = "For all values per key use GROUP BY k with sort_array({name}(struct(order_col, value))); for the last n values bound the frame, e.g. ROWS BETWEEN n PRECEDING AND CURRENT ROW.";
const PRF031_SQL: Msg = Msg::new(
    "PRF031",
    "sql-running-window",
    "{name}() over a running window in SQL (ordered, frame from the partition start to the current row) gives every row its own growing array: O(N²) elements per partition.",
)
.help(PRF031_SQL_HELP);
const PRF031_SQL_GLOBAL: Msg = Msg::new(
    "PRF031",
    "sql-running-window-unpartitioned",
    "{name}() over a running window in SQL (ordered, frame from the partition start to the current row) gives every row its own growing array: O(N²) elements per partition. The window has no PARTITION BY, so all rows land in one partition.",
)
.help(PRF031_SQL_HELP);
const PRF029_HELP: &str = "Use StorageLevel.{base} (or plain .cache()); keep replication only for low-latency serving where losing an executor must not trigger recomputation.";
const PRF029: Msg = Msg::new(
    "PRF029",
    "replicated",
    "Storage level {level} keeps every cached partition {times} (extra executor memory/disk and a network copy of each block); recomputation already makes cached data fault-tolerant.",
)
.help(PRF029_HELP);
const PRF029_LOOP: Msg = Msg::new(
    "PRF029",
    "replicated-in-loop",
    "Storage level {level} keeps every cached partition {times} (extra executor memory/disk and a network copy of each block); recomputation already makes cached data fault-tolerant. Inside a loop it is paid on every iteration.",
)
.help(PRF029_HELP);

fn prf001_stmt(ch: &mut Checker, stmt: &Stmt) {
    let model = ch.model;
    if let Some(fold) = model.loop_fold(stmt) {
        withcolumn_in_loop(ch, &fold);
    }
}

fn prf002_stmt(ch: &mut Checker, stmt: &Stmt) {
    let model = ch.model;
    if let Some(fold) = model.loop_fold(stmt) {
        column_op_in_loop(ch, &fold);
    }
}

// ------------------------------------------------------------------ PRF001

/// `x = x.<…>.withColumn(…)<…>` repeated per item of a loop (the fold reading,
/// [`sparklint_semantic::fold`]): the step closest to the root decides.
pub fn withcolumn_in_loop(ch: &mut Checker, fold: &Fold) {
    let Some(wc) = fold.steps.iter().find(|s| s.method == "withColumn") else {
        return;
    };
    if !wc.on_frame {
        return;
    }
    // One projection holds one generator: `explode` per column needs a step each.
    let projection = wc.call.and_then(|c| ch.model.projection("withColumn", c));
    if projection.is_some_and(|p| p.makes_rows(ch.model)) {
        return;
    }
    let rep = fold.repetition;
    // One finding per loop (cylint parity): the fix is a single rewrite anyway.
    if !ch.state.prf001_loops.insert(rep.range) {
        return;
    }
    // A few runs in all (the runs module's small-loop question).
    let small = fold.small(ch.settings.driver_loop_small_max as usize);
    let mut d = msg!(PRF001_LOOP, method_range(wc.at)).with_site(rep.range);
    if small {
        d = d.with_severity(Severity::Info);
    }
    if let Some(fix) = withcolumns_fix(ch, fold) {
        d = d.with_fix(fix);
    }
    ch.report(d);
}

fn withcolumns_fix(ch: &Checker, fold: &Fold) -> Option<Fix> {
    if !rewrites::WITH_COLUMNS.available(ch) {
        return None;
    }
    let rw = fold.loop_rewrite(ch.model)?;
    let c = rw.call;
    if rw.method != "withColumn" || c.arguments.args.len() != 2 || !rw.independent {
        return None;
    }
    let key = ch.slice(c.arguments.args[0].range());
    let val = ch.slice(c.arguments.args[1].range());
    let tgt = ch.slice(rw.for_stmt.target.range());
    let iter = ch.slice(rw.for_stmt.iter.range());
    if !one_line(&[key, val, tgt, iter]) {
        return None;
    }
    let name = rw.target.id.as_str();
    let text = format!("{name} = {name}.withColumns({{{key}: {val} for {tgt} in {iter}}})");
    rewrites::WITH_COLUMNS.fix(ch, rw.for_stmt.range, text, false)
}

// ------------------------------------------------------------------ PRF002

/// The step rebuilds the frame's columns or values for one item where one call
/// could take them all (PRF002): a projection that changes the columns (the
/// transformation row's `Narrow::Project` minus the receiver-keeping `alias`;
/// `withColumn` is PRF001's), a fill (`fillna` / `na.fill`, `replace`) or a null
/// drop (`dropna` / `na.drop`, batched with `subset=`).
fn column_op(ch: &Checker, s: &FoldStep) -> bool {
    let Some(r) = s.row else { return false };
    s.on_frame
        && match r.narrow {
            Some(Narrow::Project) => !r.keeps_columns(ch.model, s.call) && r.method != "withColumn",
            Some(Narrow::Fill) => true,
            Some(Narrow::Filter) => r.method == "dropna",
            _ => false,
        }
}

pub fn column_op_in_loop(ch: &mut Checker, fold: &Fold) {
    let Some(step) = fold.steps.iter().find(|s| column_op(ch, s)) else {
        return;
    };
    let rep = fold.repetition;
    if !ch.state.prf002_loops.insert(rep.range) {
        return;
    }
    let m = step.method;
    let mut d = msg!(PRF002, method_range(step.at), method = m).with_site(rep.range);
    if fold.small(ch.settings.driver_loop_small_max as usize) {
        d = d.with_severity(Severity::Info);
    }
    if let Some(fix) = column_op_fix(ch, fold) {
        d = d.with_fix(fix);
    }
    ch.report(d);
}

fn column_op_fix(ch: &Checker, fold: &Fold) -> Option<Fix> {
    let rw = fold.loop_rewrite(ch.model)?;
    let (f, m) = (rw.for_stmt, rw.method);
    let name = rw.target.id.as_str();
    let tgt = ch.slice(f.target.range());
    let iter = ch.slice(f.iter.range());
    let (row, text) = match (m, rw.call.arguments.args.as_slice()) {
        ("withColumnRenamed", [old, new]) if rewrites::WITH_COLUMNS_RENAMED.available(ch) => {
            let (o, n) = (ch.slice(old.range()), ch.slice(new.range()));
            if !one_line(&[o, n]) || !rw.independent {
                return None;
            }
            (
                rewrites::WITH_COLUMNS_RENAMED,
                format!("{name} = {name}.withColumnsRenamed({{{o}: {n} for {tgt} in {iter}}})"),
            )
        }
        ("drop", [Expr::Name(col)]) if matches!(&*f.target, Expr::Name(t) if t.id == col.id) => {
            (rewrites::DROP_ALL, format!("{name} = {name}.drop(*{iter})"))
        }
        _ => return None,
    };
    if !one_line(&[&text]) {
        return None;
    }
    row.fix(ch, f.range, text, false)
}

/// `functools.reduce(lambda d, c: d.withColumn(...), cols, df)`.
pub fn withcolumn_reduce(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    let model = ch.model;
    let Some(fold) = model.reduce_fold(c) else {
        return;
    };
    if !fold
        .steps
        .iter()
        .any(|s| s.method == "withColumn" && s.on_frame)
    {
        return;
    }
    // Site = the reduce call (PRF002 on the same fold loses to it), severity by its
    // items like the loop.
    let mut d = msg!(PRF001_REDUCE, expr.range()).with_site(fold.range);
    if fold.small(ch.settings.driver_loop_small_max as usize) {
        d = d.with_severity(Severity::Info);
    }
    ch.report(d);
}

/// `functools.reduce(lambda d, c: d.withColumnRenamed(c, ..), cols, df)`,
/// `functools.reduce(DataFrame.drop, cols, df)`: the PRF002 loop in another shape.
pub fn column_op_reduce(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    let model = ch.model;
    let Some(fold) = model.reduce_fold(c) else {
        return;
    };
    let Some(step) = fold.steps.iter().find(|s| column_op(ch, s)) else {
        return;
    };
    let mut d = msg!(PRF002_REDUCE, expr.range(), method = step.method).with_site(fold.range);
    if fold.small(ch.settings.driver_loop_small_max as usize) {
        d = d.with_severity(Severity::Info);
    }
    ch.report(d);
}

// ------------------------------------------------------------------ PRF003

pub fn cartesian_join(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    let Some(sc) = ch.model.spark_call_named(expr, &["crossJoin", "join"]) else {
        return;
    };
    if !sc.is_dataframe() {
        return;
    }
    let m = sc.method;
    let Some(other) = sc.arg(0, "other") else {
        return;
    };
    // `on=None` (also through a name) is the same as no condition; a condition that
    // constrains nothing (true for every pair of rows) is no condition either.
    if m == "join"
        && let Some(on) = sc.given(ch.model, 1, "on")
        && ch.model.condition(on).join_cond() != JoinCond::Always
    {
        return;
    }
    let (rs, os) = (ch.model.frame_size(sc.receiver), ch.model.frame_size(other));
    if rs.one_row() || os.one_row() {
        return; // scalar broadcast idiom
    }
    let small = rs.broadcastable() || os.broadcastable();
    let named = m == "crossJoin";
    // `a.crossJoin(F.broadcast(b))`: whoever wrote it says that `b` is small.
    let marked = matches!(other, Expr::Call(c)
        if ch.model.is_spark_function(&c.func, "broadcast"));
    let v = if named {
        &PRF003_CROSS_JOIN
    } else {
        &PRF003_JOIN
    };
    let d = msg!(v, method_range(expr));
    ch.report(if small || named && marked {
        d.with_severity(Severity::Info)
    } else if named {
        // Asked for by name, so no accident as a forgotten condition is.
        d.with_severity(Severity::Warning)
    } else {
        d
    });
}

// ------------------------------------------------------------------ PRF005

pub fn global_window(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    // SQL text of `F.expr(..)`, `df.selectExpr(..)` or `spark.sql(..)`: a window with
    // no partition keys, outside a grouped block (that one runs over the groups).
    let input = ch
        .model
        .sql_window_rows(expr)
        .iter()
        .filter(|(w, _)| w.global() && !w.grouped)
        .map(|(_, rows)| Input::of(rows))
        .max();
    if let Some(input) = input {
        return report_window(ch, expr, input, &PRF005_SQL);
    }
    let Some((_, _, m)) = method_call(expr) else {
        return;
    };
    if m != "over" {
        return;
    }
    let Some(w) = call_arg(c, 0, "window") else {
        return;
    };
    // Only a spec known to be unpartitioned on every path: one that is partitioned
    // when the caller supplies keys (`if keys: w = w.partitionBy(*keys)`) is global
    // only when there is a single series by design, and a parameter's origin is unknown.
    if !ch.model.window_keys(w).global() {
        return;
    }
    let input = Input::of(&ch.model.computed_over(expr));
    report_window(ch, expr, input, &PRF005);
}

/// What a global window runs over, least worth reporting first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Input {
    /// A frame the query cuts to a few rows (`limit(10)`, a one-row aggregate).
    Few,
    /// Rows counted in the code (`createDataFrame([(1, "a"), (2, "b")])`): few, but they
    /// may stand in for real data.
    Written,
    /// One row per group.
    Groups,
    /// Anything else, driver-built rows of an unknown number included.
    Rows,
}

impl Input {
    /// Of all the places the Column is computed at, the one most worth reporting.
    fn of(places: &[InputRows]) -> Input {
        let one = |p: &InputRows| {
            let s = p.size();
            if s.cut_to_few() {
                Input::Few
            } else if p.written_out() {
                Input::Written
            } else if s.per_key() == PerKey::Group {
                Input::Groups
            } else {
                Input::Rows
            }
        };
        places.iter().map(one).max().unwrap_or(Input::Rows)
    }
}

fn report_window(ch: &mut Checker, expr: &Expr, input: Input, m: &'static Msg) {
    match input {
        Input::Few => {}
        Input::Written => {
            ch.report(msg!(PRF005_WRITTEN, method_range(expr)).with_severity(Severity::Info));
        }
        Input::Groups => {
            ch.report(msg!(PRF005_GROUPS, method_range(expr)).with_severity(Severity::Info));
        }
        Input::Rows => ch.report(msg!(m, method_range(expr))),
    }
}

// ------------------------------------------------------------------ PRF031

/// A running array over at most this many rows is left alone: N rows make N·(N+1)/2 array
/// elements, half a million here. Ten times the rows make fifty million, so unlike PRF005
/// not every written-out `limit(n)` is few.
const RUNNING_ARRAY_ROWS: u64 = 1_000;

/// Every place the running array is computed at has at most [`RUNNING_ARRAY_ROWS`] rows.
fn few_arrays(places: &[InputRows]) -> bool {
    places.iter().all(|p| p.cut_to(RUNNING_ARRAY_ROWS))
}

/// `F.collect_list(x).over(w)` where `w` is ordered with the default frame (unbounded
/// preceding .. current row) or an explicit frame that starts unbounded preceding and
/// ends at a finite offset: every row gets its own, ever longer copy of the array, so a
/// partition of N rows materialises O(N²) elements. Whole-partition and bounded frames
/// are not reported. The same window in SQL text (`F.expr`, `selectExpr`, `spark.sql`)
/// is read through [`sparklint_semantic::SqlText::windows`]. Quiet when every place the
/// Column is computed at has few enough rows ([`RUNNING_ARRAY_ROWS`]); one row per group
/// is not few here: an array per group over all groups is still quadratic.
pub fn running_collect_list(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    if let Some((name, global)) = sql_running_collect(ch, expr) {
        let v = if global {
            &PRF031_SQL_GLOBAL
        } else {
            &PRF031_SQL
        };
        ch.report(msg!(v, method_range(expr), name));
        return;
    }
    let Some((_, recv, m)) = method_call(expr) else {
        return;
    };
    if m != "over" {
        return;
    }
    let Expr::Call(agg) = recv else {
        return;
    };
    let Some(q) = ch.model.qualified_name(&agg.func) else {
        return;
    };
    // An aggregate whose array grows with the group (the aggregates catalogue).
    let Some(name) = q
        .strip_prefix("pyspark.sql.functions.")
        .filter(|n| !n.contains('.') && sparklint_semantic::aggregates::collects(n))
    else {
        return;
    };
    let Some(w) = call_arg(c, 0, "window") else {
        return;
    };
    let t = ch.model.ty_of(w);
    let f = t.facts;
    if t.ty != Ty::WindowSpec || !f.win_ordered || (f.win_framed && !f.win_frame_growing) {
        return;
    }
    if few_arrays(&ch.model.computed_over(expr)) {
        return;
    }
    let v = if !ch.model.window_keys(w).partitioned() {
        &PRF031_GLOBAL
    } else {
        &PRF031
    };
    ch.report(msg!(v, method_range(expr), name));
}

/// The first running array aggregate over more than a few rows in the SQL text of
/// `F.expr(..)`, `df.selectExpr(..)` or `spark.sql(..)`: (function name, window is global).
fn sql_running_collect(ch: &Checker, expr: &Expr) -> Option<(String, bool)> {
    ch.model.sql_window_rows(expr).iter().find_map(|(w, rows)| {
        let name = w.running_collect()?;
        (!few_arrays(rows)).then(|| (name.to_string(), w.global()))
    })
}

// ------------------------------------------------------------------ PRF029

/// A cache made with a replicated storage level (`df.persist(StorageLevel.DISK_ONLY_2)`,
/// see [`sparklint_semantic::storage_level`] for the calls and levels read): every
/// cached block is stored (and sent over the network) twice, although recomputation
/// already makes every level fault-tolerant. Quiet unless every level the call may get
/// is replicated.
pub fn replicated_storage_level(ch: &mut Checker, _: &ast::ExprCall, expr: &Expr) {
    let Some(levels) = ch.model.cache_levels(expr) else {
        return;
    };
    if !levels.iter().all(StorageLevel::replicated) {
        return;
    }
    let v = if ch.model.runs(expr.start()).repeats() {
        &PRF029_LOOP
    } else {
        &PRF029
    };
    let level = either(levels.iter().map(|l| l.name.clone()));
    let times = either(levels.iter().map(|l| match l.replication {
        2 => "twice".to_string(),
        n => format!("{n} times"),
    }));
    let base = either(levels.iter().map(|l| {
        l.unreplicated_name()
            .unwrap_or("MEMORY_AND_DISK")
            .to_string()
    }));
    ch.report(msg!(v, method_range(expr), level, times, base));
}

/// The different texts, in order: `a`, `a or b`.
fn either(texts: impl Iterator<Item = String>) -> String {
    let mut out: Vec<String> = Vec::new();
    for t in texts {
        if !out.contains(&t) {
            out.push(t);
        }
    }
    out.join(" or ")
}
