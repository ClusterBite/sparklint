//! pandas-on-Spark rules: PDS005 ops-on-diff-frames (its Spark-conf form is a
//! `conf::Conf` row), PDS006 single-partition-op.

use ruff_python_ast::{self as ast, Expr, Stmt};
use ruff_text_size::Ranged;
use sparklint_semantic::{Const, Ty, call_arg, pandas_api};

use super::Rule;
use super::conf::{Conf, Finding, Setting};
use super::helpers::*;
use super::msg::Msg;
use crate::checker::Checker;
use crate::{finding, msg};

/// PDS005/006 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[
    // The Spark-conf form (`spark.conf.set`, builder `config`, `SparkConf`, SQL `SET`)
    // is a config-value row; `set_option` / `option_context` / `ps.options` are hooks.
    Rule::new("PDS005")
        .conf(&Conf::new(
            &[sparklint_source::spark_settings::Meaning::OpsOnDiffFrames],
            ops_on_diff_conf,
        ))
        .stmt(pds005_stmt)
        .call(ops_on_diff_frames_call)
        .msgs(&[PDS005]),
    Rule::new("PDS006")
        .call(single_partition_op)
        .msgs(&[PDS006, PDS006_NO_GROUP]),
];

const PDS006: Msg = Msg::new(
    "PDS006",
    "single-partition",
    "{method}() on an un-grouped pandas-on-Spark frame runs over a window with no partition: all rows move to a single partition.",
)
.help("Group first (psdf.groupby(key).{method}()) or use a Spark Window.partitionBy(...); fine on small frames (# noqa: PDS006).");

/// `interpolate` / `autocorr` have no grouped form in pandas-on-Spark (the
/// `pandas_api` row's `grouped_form`).
const PDS006_NO_GROUP: Msg = Msg::new(
    "PDS006",
    "single-partition-no-group",
    "{method}() on an un-grouped pandas-on-Spark frame runs over a window with no partition: all rows move to a single partition.",
)
.help("Compute it per key with a Spark Window.partitionBy(...); fine on small frames (# noqa: PDS006).");

fn pds005_stmt(ch: &mut Checker, stmt: &Stmt) {
    if let Stmt::Assign(a) = stmt {
        ops_on_diff_frames_assign(ch, a);
    }
}

// ------------------------------------------------------------------ PDS005

const OPS_ON_DIFF: &str = "compute.ops_on_diff_frames";
/// pandas-on-Spark stores its options in the Spark conf under this prefix
/// (`pyspark/pandas/config.py`: `_key_format = "pandas_on_Spark.{}".format`).
const OPS_ON_DIFF_ATTR: &str = "pyspark.pandas.options.compute.ops_on_diff_frames";

const PDS005: Msg = Msg::new(
    "PDS005",
    "ops-on-diff-frames",
    "compute.ops_on_diff_frames=True: every operation between two different pandas-on-Spark frames silently becomes a join (a shuffle per expression).",
)
.help("Keep the default (False) and combine the data explicitly once (merge/join, or ps.concat), so the cost is visible.");

fn pds005(ch: &mut Checker, range: ruff_text_size::TextRange) {
    if !on_by_default(ch.settings.spark_version) {
        ch.report(msg!(PDS005, range));
    }
}

/// Spark 4.0 turned the option on by default (PySpark upgrade guide), so setting it
/// to true changes nothing there.
fn on_by_default(spark_version: (u32, u32)) -> bool {
    spark_version >= (4, 0)
}

/// `pandas_on_Spark.compute.ops_on_diff_frames` set to true through the Spark conf.
fn ops_on_diff_conf(s: &Setting) -> Option<Finding> {
    (s.value.is_true() && !on_by_default(s.settings.spark_version)).then(|| finding!(PDS005))
}

fn is_true(ch: &Checker, e: &Expr) -> bool {
    ch.model.constant(e).and_then(Const::as_flag) == Some(true)
}

/// `ps.set_option("compute.ops_on_diff_frames", True)` and
/// `ps.option_context("compute.ops_on_diff_frames", True, ...)` (the Spark-conf form
/// is the rule's `Conf` row).
pub fn ops_on_diff_frames_call(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    let q = ch.model.qualified_name(&c.func);
    let hit = match q.as_deref() {
        Some("pyspark.pandas.set_option" | "pyspark.pandas.config.set_option") => {
            call_arg(c, 0, "key")
                .and_then(|k| ch.model.exact_text(k))
                .as_deref()
                == Some(OPS_ON_DIFF)
                && call_arg(c, 1, "value").is_some_and(|v| is_true(ch, v))
        }
        Some("pyspark.pandas.option_context" | "pyspark.pandas.config.option_context") => {
            let args = &c.arguments.args;
            args.iter().all(|a| !a.is_starred_expr())
                && args.chunks(2).any(|p| {
                    p.len() == 2
                        && ch.model.exact_text(&p[0]).as_deref() == Some(OPS_ON_DIFF)
                        && is_true(ch, &p[1])
                })
        }
        _ => false,
    };
    if hit {
        pds005(ch, method_range(expr));
    }
}

/// `ps.options.compute.ops_on_diff_frames = True`.
pub fn ops_on_diff_frames_assign(ch: &mut Checker, a: &ast::StmtAssign) {
    if !is_true(ch, &a.value) {
        return;
    }
    for t in &a.targets {
        if ch.model.qualified_name(t).as_deref() == Some(OPS_ON_DIFF_ATTR) {
            pds005(ch, t.range());
        }
    }
}

// ------------------------------------------------------------------ PDS006

/// `psdf.cumsum()` / `psdf["x"].shift(1)` on an un-grouped pandas-on-Spark frame: a
/// Spark Window without a partition spec, so every row goes through one task.
/// `psdf.groupby(k)...` results are not frames to the oracle and are never reported.
/// The ops are the `pandas_api` rows with a `window` column.
pub fn single_partition_op(ch: &mut Checker, _call: &ast::ExprCall, expr: &Expr) {
    let single = |m: &str| pandas_api::single_partition(m).is_some();
    let Some(sc) = ch.model.spark_call_where(expr, single) else {
        return;
    };
    if sc.class() != Ty::PandasOnSparkFrame || !sc.is_certain() {
        return;
    }
    let (recv, m) = (sc.receiver, sc.method);
    // `psdf.shift(1).cumsum()`: report the innermost op only (one shuffle to one task).
    if ch
        .model
        .spark_call_where(recv, single)
        .is_some_and(|inner| inner.class() == Ty::PandasOnSparkFrame)
    {
        return;
    }
    let grouped = pandas_api::single_partition(m).is_some_and(|w| w.grouped_form);
    let msg = if grouped { PDS006 } else { PDS006_NO_GROUP };
    ch.report(msg!(msg, method_range(expr), method = m));
}
