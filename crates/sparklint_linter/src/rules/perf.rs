//! PRF — plan & shuffle performance: PRF001, PRF002, PRF003, PRF005, PRF029, PRF031.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr, Stmt};
use ruff_text_size::Ranged;
use sparklint_semantic::columns::mentions_name;
use sparklint_semantic::fold::{Fold, FoldStep};
use sparklint_semantic::transform::Narrow;
use sparklint_semantic::{Hops, SqlText, Ty, call_arg};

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
    Rule::new("PRF005").call(global_window).msgs(&[PRF005]),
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
.help("Add Window.partitionBy(<key>) — or use df.agg(...) for global totals.");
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
    let rep = fold.repetition;
    // One finding per loop (cylint parity): the fix is a single rewrite anyway.
    if !ch.state.prf001_loops.insert(rep.range) {
        return;
    }
    // A few iterations of a literal / constant iterable (the shared loop verdict).
    let small = rep.small(ch.settings.driver_loop_small_max as usize);
    let mut d = msg!(PRF001_LOOP, method_range(wc.expr)).with_site(rep.range);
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
    let rw = fold.loop_rewrite()?;
    let c = rw.call;
    if rw.method != "withColumn" || c.arguments.args.len() != 2 {
        return None;
    }
    let key = ch.slice(c.arguments.args[0].range());
    let val = ch.slice(c.arguments.args[1].range());
    let tgt = ch.slice(rw.for_stmt.target.range());
    let iter = ch.slice(rw.for_stmt.iter.range());
    if !one_line(&[key, val, tgt, iter])
        || !independent_items(
            ch,
            rw.for_stmt,
            (&c.arguments.args[0], &c.arguments.args[1]),
        )
    {
        return None;
    }
    let name = rw.target.id.as_str();
    let text = format!("{name} = {name}.withColumns({{{key}: {val} for {tgt} in {iter}}})");
    rewrites::WITH_COLUMNS.fix(ch, rw.for_stmt.range, text, false)
}

/// One `withColumns` dict gives the same frame as the loop only when every
/// iteration writes its own column from the loop's input columns: the name reads
/// the loop variable (a constant name accumulates, `total = total + c`), and the
/// value builds no other column name from it (`F.col(f"c{i - 1}")` reads an
/// earlier iteration's output, which the dict evaluates against the input frame).
fn independent_items(ch: &Checker, f: &ast::StmtFor, (key, val): (&Expr, &Expr)) -> bool {
    let mut targets = Vec::new();
    match &*f.target {
        Expr::Name(n) => targets.push(n.id.as_str()),
        Expr::Tuple(t) => {
            for e in &t.elts {
                let Expr::Name(n) = e else { return false };
                targets.push(n.id.as_str());
            }
        }
        _ => return false,
    }
    if !targets.iter().any(|t| mentions_name(key, t)) {
        return false;
    }
    struct V<'c, 'a, 't> {
        ch: &'c Checker<'a>,
        targets: &'t [&'t str],
        key: &'t str,
        other: bool,
    }
    impl<'e> Visitor<'e> for V<'_, '_, '_> {
        fn visit_expr(&mut self, e: &'e Expr) {
            let builds_name = match e {
                Expr::FString(_) => true,
                Expr::BinOp(b) => {
                    matches!(b.op, ast::Operator::Add | ast::Operator::Mod)
                        && [&*b.left, &*b.right]
                            .iter()
                            .any(|x| matches!(x, Expr::StringLiteral(_) | Expr::FString(_)))
                }
                Expr::Call(c) => matches!(&*c.func, Expr::Attribute(a)
                    if a.attr.as_str() == "format" && matches!(&*a.value, Expr::StringLiteral(_))),
                _ => false,
            };
            if builds_name {
                if self.targets.iter().any(|t| mentions_name(e, t))
                    && self.ch.slice(e.range()) != self.key
                {
                    self.other = true;
                }
            } else {
                visitor::walk_expr(self, e);
            }
        }
    }
    let mut v = V {
        ch,
        targets: &targets,
        key: ch.slice(key.range()),
        other: false,
    };
    v.visit_expr(val);
    !v.other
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
    let mut d = msg!(PRF002, method_range(step.expr), method = m).with_site(rep.range);
    if rep.small(ch.settings.driver_loop_small_max as usize) {
        d = d.with_severity(Severity::Info);
    }
    if let Some(fix) = column_op_fix(ch, fold) {
        d = d.with_fix(fix);
    }
    ch.report(d);
}

fn column_op_fix(ch: &Checker, fold: &Fold) -> Option<Fix> {
    let rw = fold.loop_rewrite()?;
    let (f, m) = (rw.for_stmt, rw.method);
    let name = rw.target.id.as_str();
    let tgt = ch.slice(f.target.range());
    let iter = ch.slice(f.iter.range());
    let (row, text) = match (m, rw.call.arguments.args.as_slice()) {
        ("withColumnRenamed", [old, new]) if rewrites::WITH_COLUMNS_RENAMED.available(ch) => {
            let (o, n) = (ch.slice(old.range()), ch.slice(new.range()));
            if !one_line(&[o, n]) {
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
    if fold
        .repetition
        .small(ch.settings.driver_loop_small_max as usize)
    {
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
    if fold
        .repetition
        .small(ch.settings.driver_loop_small_max as usize)
    {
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
    let (m, rt) = (sc.method, sc.receiver_ty);
    let Some(other) = sc.arg(0, "other") else {
        return;
    };
    if m == "join" {
        match sc.arg(1, "on") {
            // `on=None` is the same as no condition
            None | Some(Expr::NoneLiteral(_)) => {}
            Some(on) => {
                let lit_true = matches!(on, Expr::BooleanLiteral(b) if b.value)
                    || matches!(on, Expr::Call(lc) if ch.model.is_spark_function(&lc.func, "lit")
                        && matches!(lc.arguments.args.first(), Some(Expr::BooleanLiteral(b)) if b.value));
                if !lit_true {
                    return;
                }
            }
        }
    }
    let ot = ch.model.ty_of(other);
    let (rs, os) = (rt.size(), ot.size());
    if rs.one_row() || os.one_row() {
        return; // scalar broadcast idiom
    }
    let small = rs.broadcastable() || os.broadcastable();
    let v = if m == "crossJoin" {
        &PRF003_CROSS_JOIN
    } else {
        &PRF003_JOIN
    };
    let mut d = msg!(v, method_range(expr));
    if small {
        d = d.with_severity(Severity::Info);
    }
    ch.report(d);
}

// ------------------------------------------------------------------ PRF005

pub fn global_window(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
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
    ch.report(msg!(PRF005, method_range(expr)));
}

// ------------------------------------------------------------------ PRF031

/// `F.collect_list(x).over(w)` where `w` is ordered with the default frame (unbounded
/// preceding .. current row) or an explicit frame that starts unbounded preceding and
/// ends at a finite offset: every row gets its own, ever longer copy of the array, so a
/// partition of N rows materialises O(N²) elements. Whole-partition and bounded frames
/// are not reported. The same window in SQL text (`F.expr`, `selectExpr`, `spark.sql`)
/// is read through [`SqlText::running_collects`].
pub fn running_collect_list(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    if let Some(found) = sql_running_collect(ch, expr) {
        let name = found.name;
        let v = if found.partitioned {
            &PRF031_SQL
        } else {
            &PRF031_SQL_GLOBAL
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
    let v = if !ch.model.window_keys(w).partitioned() {
        &PRF031_GLOBAL
    } else {
        &PRF031
    };
    ch.report(msg!(v, method_range(expr), name));
}

/// The first running array aggregate in the SQL text of `F.expr(..)`,
/// `df.selectExpr(..)` or `spark.sql(..)`.
fn sql_running_collect(ch: &Checker, expr: &Expr) -> Option<sparklint_semantic::RunningCollect> {
    ch.model
        .sql_sites(expr)
        .into_iter()
        .filter_map(|s| s.text)
        .find_map(|q| q.running_collects().into_iter().next())
}

// ------------------------------------------------------------------ PRF029

/// `df.persist(StorageLevel.MEMORY_AND_DISK_2)` (any `*_2`/`*_3` level, or
/// `StorageLevel(.., replication>1)`), `spark.catalog.cacheTable(t, <replicated level>)`
/// and SQL `CACHE TABLE .. OPTIONS ('storageLevel' '.._2')`: every cached block is
/// stored (and sent over the network) twice, although recomputation already makes
/// every level fault-tolerant.
pub fn replicated_storage_level(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    let Some(sc) = ch
        .model
        .spark_call_named(expr, &["persist", "cacheTable", "sql"])
    else {
        return;
    };
    let level = match sc.method {
        "persist" if sc.is_dataframe() || sc.class() == Ty::Rdd => sc
            .arg(0, "storageLevel")
            .and_then(|a| replicated_level(ch, a, Hops::DEFAULT)),
        "cacheTable" if sc.class() == Ty::Catalog => sc
            .arg(1, "storageLevel")
            .and_then(|a| replicated_level(ch, a, Hops::DEFAULT)),
        "sql" if sc.class().is_session() => ch
            .model
            .sql_query(c)
            .and_then(|q| sql_cache_level(&q))
            .map(|l| {
                let n = replication_of(&l).unwrap_or(2);
                (l, n)
            }),
        _ => None,
    };
    let Some((name, n)) = level else {
        return;
    };
    let times = if n == 2 {
        "twice".to_string()
    } else {
        format!("{n} times")
    };
    let v = if ch.model.runs(expr.start()).repeats() {
        &PRF029_LOOP
    } else {
        &PRF029
    };
    let base = name
        .strip_suffix("_2")
        .or_else(|| name.strip_suffix("_3"))
        .filter(|b| !b.is_empty() && !b.starts_with("StorageLevel("))
        .unwrap_or("MEMORY_AND_DISK");
    ch.report(msg!(v, method_range(expr), level = name, times, base));
}

/// `MEMORY_AND_DISK_2` → 2, `DISK_ONLY_3` → 3.
fn replication_of(level: &str) -> Option<i64> {
    let (head, n) = level.rsplit_once('_')?;
    if head.is_empty() {
        return None;
    }
    match n {
        "2" => Some(2),
        "3" => Some(3),
        _ => None,
    }
}

/// A `pyspark.StorageLevel` expression with replication > 1 → (display name, replication).
fn replicated_level(ch: &Checker, e: &Expr, hops: Hops) -> Option<(String, i64)> {
    match e {
        Expr::Attribute(a) => {
            let q = ch.model.qualified_name(e)?;
            let (cls, attr) = q.rsplit_once('.')?;
            if !is_storage_level_class(cls) || attr != a.attr.as_str() {
                return None;
            }
            replication_of(attr).map(|n| (attr.to_string(), n))
        }
        Expr::Call(call) => {
            let q = ch.model.qualified_name(&call.func)?;
            if !is_storage_level_class(&q) {
                return None;
            }
            let n = i64::try_from(ch.model.const_int(call_arg(call, 4, "replication")?)?).ok()?;
            (n > 1).then(|| (format!("StorageLevel(..., replication={n})"), n))
        }
        Expr::Name(_) => {
            let (v, h) = ch.model.hop_one(e, hops)?;
            replicated_level(ch, v, h)
        }
        _ => None,
    }
}

fn is_storage_level_class(q: &str) -> bool {
    matches!(
        q,
        "pyspark.StorageLevel" | "pyspark.storagelevel.StorageLevel"
    )
}

/// `CACHE [LAZY] TABLE t OPTIONS ('storageLevel' 'MEMORY_AND_DISK_2')` → the
/// replicated level.
fn sql_cache_level(q: &SqlText) -> Option<String> {
    if q.keyword() != Some("CACHE") {
        return None;
    }
    let level = q
        .properties("OPTIONS")
        .into_iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("storageLevel"))?
        .1
        .to_ascii_uppercase();
    replication_of(&level).map(|_| level)
}

#[cfg(test)]
mod prf029_tests {
    use super::{replication_of, sql_cache_level};
    use sparklint_semantic::SqlText;

    #[test]
    fn replicated_levels() {
        assert_eq!(replication_of("MEMORY_AND_DISK_2"), Some(2));
        assert_eq!(replication_of("DISK_ONLY_3"), Some(3));
        assert_eq!(replication_of("MEMORY_AND_DISK"), None);
        assert_eq!(replication_of("_2"), None);
        assert_eq!(replication_of("OFF_HEAP"), None);
    }

    #[test]
    fn sql_cache_options() {
        let l = |s: &str| sql_cache_level(&SqlText::new(s));
        assert_eq!(
            l("CACHE TABLE t OPTIONS ('storageLevel' 'MEMORY_AND_DISK_2')").as_deref(),
            Some("MEMORY_AND_DISK_2")
        );
        assert_eq!(
            l("cache lazy table t options ('storagelevel'='disk_only_3') select * from s")
                .as_deref(),
            Some("DISK_ONLY_3")
        );
        assert_eq!(
            l("  CACHE TABLE t OPTIONS (\"storageLevel\" \"MEMORY_ONLY_2\")").as_deref(),
            Some("MEMORY_ONLY_2")
        );
        assert_eq!(
            l("CACHE TABLE t OPTIONS ('storageLevel' 'MEMORY_AND_DISK')"),
            None
        );
        assert_eq!(l("CACHE TABLE t"), None);
        assert_eq!(l("SELECT 'storageLevel' AS k, 'MEMORY_ONLY_2' AS v"), None);
        assert_eq!(l("UNCACHE TABLE t"), None);
    }
}
