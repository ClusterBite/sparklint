//! ACT — more actions & driver rules: ACT003, ACT005, ACT008, ACT009, ACT011.

use ruff_python_ast::{self as ast, Expr};
use ruff_text_size::Ranged;
use sparklint_semantic::call_run::{self, Returns, RunKind, run_of_ty};
use sparklint_semantic::handle::Kind;
use sparklint_semantic::pulled::{Holds, PathStep, Pull, Pulled};
use sparklint_semantic::returns;
use sparklint_semantic::turns::Turn;
use sparklint_semantic::{SqlSiteKind, Ty};

use super::Rule;
use super::describe;
use super::helpers::*;
use super::msg::Msg;
use super::pulls::PullSites;
use crate::checker::Checker;
use crate::diagnostic::{Edit, Fix, Severity};
use crate::msg;

/// ACT003/005/008/009/011 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[
    Rule::new("ACT003").call(topandas_unbounded).msgs(&[
        ACT003,
        ACT003_ARROW,
        ACT003_MODEL,
        ACT003_PS,
        ACT003_REDUCED,
        ACT003_PS_REDUCED,
    ]),
    Rule::new("ACT005").call(action_in_loop).msgs(&[
        ACT005_ACTION,
        ACT005_WRITE,
        ACT005_COLUMN,
        ACT005_STEP,
    ]),
    Rule::new("ACT008")
        .call(collect_to_filter_roundtrip)
        .msgs(&[ACT008_ISIN, ACT008_SQL, ACT008_CONDITION]),
    Rule::new("ACT009")
        .call(collect_driver_compute)
        .expr(act009_expr)
        .msgs(&[ACT009_AGGREGATE, ACT009_INDEX, ACT009_LAST, ACT009_SLICE]),
    Rule::new("ACT011")
        .call(rdd_collect)
        .msgs(&[ACT011, ACT011_FEW, ACT011_STEPS]),
];

fn act009_expr(ch: &mut Checker, expr: &Expr) {
    if let Expr::Subscript(s) = expr {
        collect_subscript(ch, s, expr);
    }
}

// ------------------------------------------------------------------ ACT003

const ACT003_HELP: &str = "Select only the needed columns and bound the rows (.limit(n)) before converting, or write the result and read it elsewhere.";
const ACT003: Msg = Msg::new(
    "ACT003",
    "unbounded",
    ".{method}() on an unbounded DataFrame materialises it in driver memory (x2-3 for pandas).",
)
.help(ACT003_HELP);
const ACT003_ARROW: Msg = Msg::new(
    "ACT003",
    "unbounded-arrow",
    ".toArrow() on an unbounded DataFrame materialises it in driver memory as one Arrow table.",
)
.help(ACT003_HELP);
const ACT003_MODEL: Msg = Msg::new(
    "ACT003",
    "one-machine-model",
    ".{method}() on an unbounded DataFrame materialises it in driver memory for a model library that runs on one machine.",
)
.help("Fine while the rows fit the driver: select only the columns the model uses, and sample (`.sample(..)`) or train with pyspark.ml or a distributed trainer once the table outgrows it.");
const ACT003_PS: Msg = Msg::new(
    "ACT003",
    "unbounded-pandas-on-spark",
    ".{method}() on unbounded pandas-on-Spark data materialises it in driver memory (x2-3 for pandas).",
)
.help(ACT003_HELP);
const ACT003_REDUCED: Msg = Msg::new(
    "ACT003",
    "reduced",
    ".{method}() on a DataFrame with no known row bound materialises it in driver memory (filtered/aggregated — size unknown).",
)
.help(ACT003_HELP);
const ACT003_PS_REDUCED: Msg = Msg::new(
    "ACT003",
    "reduced-pandas-on-spark",
    ".{method}() on pandas-on-Spark data with no known row bound materialises it in driver memory (filtered/aggregated — size unknown).",
)
.help(ACT003_HELP);

pub fn topandas_unbounded(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    let Some(sc) = ch.model.spark_call(expr) else {
        return;
    };
    // A pull of a driver-side frame (`toPandas` / `toArrow` / `to_pandas` / `to_numpy`),
    // or of every value of a pandas-on-Spark frame (`to_list()`, `to_dict(orient)`:
    // their arguments shape the result, not the rows).
    let hit = match run_of_ty(sc.class(), sc.method).map(|r| r.returns) {
        Some(Returns::LocalFrame) => sc.has_no_args(),
        Some(Returns::Values) => true,
        _ => false,
    };
    if !hit || ch.model.frame_size(sc.receiver).fits_driver() || call_run::rejected_on_stream(&sc) {
        return;
    }
    let (mut m, mut sev) = topandas_message(
        sc.method,
        sc.receiver_ty.ty,
        sc.receiver_ty.size().cut_down(),
    );
    // sklearn and the like take their rows in driver memory: no Spark call to use instead.
    if sev == Severity::Warning && super::platform::feeds_model(ch, expr.range()) {
        (m, sev) = (&ACT003_MODEL, Severity::Info);
    }
    ch.report(
        msg!(m, method_range(expr), method = sc.method)
            .with_site(expr.range())
            .with_severity(sev),
    );
}

/// ACT003 message variant and severity for method `m` on a receiver of type `ty`;
/// `reduced` = [`Size::cut_down`](sparklint_semantic::Size::cut_down) (info).
fn topandas_message(m: &str, ty: Ty, reduced: bool) -> (&'static Msg, Severity) {
    let ps = ty == Ty::PandasOnSparkFrame;
    match (reduced, ps) {
        (true, true) => (&ACT003_PS_REDUCED, Severity::Info),
        (true, false) => (&ACT003_REDUCED, Severity::Info),
        (false, true) => (&ACT003_PS, Severity::Warning),
        (false, false) if m == "toArrow" => (&ACT003_ARROW, Severity::Warning),
        (false, false) => (&ACT003, Severity::Warning),
    }
}

// ------------------------------------------------------------------ ACT005

const ACT005_HELP: &str = "Compute all iterations in one job: groupBy the loop key (df.groupBy(\"k\").count()), or union the per-iteration frames and write once.";
const ACT005_ACTION: Msg = Msg::new(
    "ACT005",
    "action",
    "Spark action {call} inside a loop runs one job per iteration (N jobs, N scans).",
)
.help(ACT005_HELP);
const ACT005_WRITE: Msg = Msg::new(
    "ACT005",
    "write",
    "write {call} inside a loop runs one job per iteration (N jobs, N scans).",
)
.help(ACT005_HELP);
const ACT005_COLUMN: Msg = Msg::new(
    "ACT005",
    "action-per-column",
    "Spark action {call} inside a loop runs one job per column (N jobs, N scans).",
)
.help("Compute all columns in one job, with one expression per column: df.select([F.count(F.when(F.col(c).isNull(), 1)).alias(c) for c in df.columns]). For the values of each column, unpivot the columns first (df.unpivot, Spark 3.4+), then use one groupBy.");
const ACT005_STEP: Msg = Msg::new(
    "ACT005",
    "action-per-step",
    "{call} runs one job per turn of the loop, and each turn needs the result of the one before, so the jobs cannot be merged.",
)
.help("Cache what every turn reads before the loop (df.cache()), or it is read and computed again each time. If a DataFrame is built from itself every turn, also cut its growing plan with localCheckpoint() now and then. For k-means, regression or ALS, pyspark.ml has a ready version.");

pub fn action_in_loop(ch: &mut Checker, _call: &ast::ExprCall, expr: &Expr) {
    // A job, a pull, a write or a Delta table operation (`dt.vacuum()`,
    // `dt.merge(..)…execute()`); not a display, a stream start or a checkpoint.
    // `spark.sql(f"INSERT INTO {t} ..")` / `spark.sql(f"OPTIMIZE {t}")` too.
    let Some(run) = ch.model.call_run(expr).filter(|r| r.kind().runs_job()) else {
        return;
    };
    // `DeltaTable.convertToDelta(spark, ..)` runs on nothing but its arguments.
    let recv = run.on.unwrap_or(expr);
    let kind = run.kind();
    // Judged on the loop the action sits in (the shared loop verdict).
    let Some(site) = ch.model.repetition_at(expr, recv) else {
        return;
    };
    if site.polling {
        return;
    }
    // A few runs in all (the runs module's small-loop question).
    let small_literal = site.small(ch.settings.driver_loop_small_max as usize);
    let varies = site.source_varies;
    let bounded = ch.model.ty_of(recv).size().cheap_action();
    let turn = ch.model.turn_of(site.character.info(), recv);
    let m = match turn {
        Turn::Step => &ACT005_STEP,
        _ if kind == RunKind::Write => &ACT005_WRITE,
        Turn::Column => &ACT005_COLUMN,
        Turn::Other => &ACT005_ACTION,
    };
    let call = describe::call(ch, expr);
    let mut d = msg!(m, method_range(expr), call).with_site(expr.range());
    if small_literal || varies || bounded || turn == Turn::Step {
        d = d.with_severity(Severity::Info);
    }
    ch.report(d);
}

// ------------------------------------------------------------------ ACT008

/// Whether `e` holds values collected from a frame that may not fit the driver (a
/// list / set of rows or of values derived from them, a pandas column's values).
fn collected_list(ch: &Checker, e: &Expr) -> bool {
    ch.model
        .pulled_rows(e)
        .iter()
        .any(|p| p.holds.values() && !p.fits_driver())
}

/// Whether SQL text interpolates collected values (an f-string hole holding them, or a
/// string joined from them: `ids_sql = ",".join(map(str, ids))`).
fn holes_have_collected(ch: &Checker, holes: &[&Expr]) -> bool {
    holes.iter().any(|h| {
        ch.model
            .pulled_inside(h)
            .iter()
            .any(|p| p.holds.spelled_values() && !p.fits_driver())
    })
}

pub fn collect_to_filter_roundtrip(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    // F.expr(f"id IN ({..})"), df.filter(f"id IN ({..})") / df.where(..),
    // df.selectExpr(f"..."), spark.sql(f"... IN ({','.join(ids)})")
    let sites = ch.model.sql_sites(expr);
    if !sites.is_empty() {
        for s in &sites {
            if !holes_have_collected(ch, &s.holes) {
                continue;
            }
            match s.kind {
                SqlSiteKind::Query => ch.report(msg!(ACT008_SQL, method_range(expr))),
                SqlSiteKind::Expression => {
                    let sink = format!("{}()", ch.slice(c.func.range()));
                    report_sql_string(ch, expr, &sink);
                }
                _ => report_sql_string(ch, expr, &format!("{}()", s.method)),
            }
        }
        return;
    }
    // The values an `isin(..)` test holds ([`sparklint_semantic::membership`]).
    let Some(m) = ch.model.isin_test(expr) else {
        return;
    };
    if m.sources.iter().any(|a| collected_list(ch, a)) {
        ch.report(msg!(ACT008_ISIN, method_range(expr)));
    }
}

const ACT008_ISIN: Msg = Msg::new(
    "ACT008",
    "isin",
    "Values collected to the driver are fed back into isin() — use a semi join.",
)
.help("df.join(other.select(\"k\"), \"k\", \"left_semi\") runs as one job (broadcast it if small) instead of collect + a huge IN list.");
const ACT008_SQL: Msg = Msg::new(
    "ACT008",
    "spark-sql",
    "Values collected to the driver are interpolated back into spark.sql() — use a semi join.",
)
.help("Register the source as a view and use `WHERE k IN (SELECT k FROM v)` / a LEFT SEMI JOIN instead of a literal list.");
const ACT008_CONDITION: Msg = Msg::new(
    "ACT008",
    "condition-string",
    "Values collected to the driver are interpolated back into {sink} SQL text — use a semi join.",
)
.help("df.join(other.select(\"k\"), \"k\", \"left_semi\") runs as one job (broadcast it if small) instead of collect + a literal IN list.");

fn report_sql_string(ch: &mut Checker, expr: &Expr, sink: &str) {
    ch.report(msg!(ACT008_CONDITION, method_range(expr), sink));
}

// ------------------------------------------------------------------ ACT009

const ACT009_AGGREGATE: Msg = Msg::new(
    "ACT009",
    "driver-aggregate",
    "{function}() computed on the driver from {collect} — compute it in Spark.",
)
.help(
    "Use df.count() / df.agg(F.sum(..), F.max(..)).first() so only the scalar leaves the cluster.",
);
const ACT009_INDEX: Msg = Msg::new(
    "ACT009",
    "index-zero",
    "{call}[0] pulls every row to the driver to read one — use .first().",
);
const ACT009_LAST: Msg = Msg::new(
    "ACT009",
    "index-last",
    "{call}[-1] pulls every row to the driver to read the last one — use .tail(1).",
)
.help("df.tail(1)[0] returns the same row (Spark 3.0+); only the last partitions are read.");
const ACT009_SLICE: Msg = Msg::new(
    "ACT009",
    "slice",
    "{call}[:{n}] pulls every row to the driver to keep {n} — use .take({n}).",
)
.help("df.take(n) returns the same rows and stops after the first partitions that hold them.");

/// The ways rows pulled from a DataFrame that may not fit the driver reach `e` and
/// serve only it: every name on the way is read once (rows also used elsewhere are
/// on the driver anyway, so computing from them there is free).
fn unbounded_pulls<'e>(ch: &Checker<'e>, e: &'e Expr) -> Vec<(Pulled<'e>, Pull<'e>)> {
    ch.model
        .pulled_rows(e)
        .into_iter()
        .filter_map(|p| {
            let pull = p.pull?;
            (pull.recv == Ty::DataFrame && !p.fits_driver() && ch.model.serves_only_here(&p))
                .then_some((p, pull))
        })
        .collect()
}

/// Whether `call` is a driver-side aggregate builtin (the builtin table's `driver` flag).
fn is_driver_agg(ch: &Checker, c: &ast::ExprCall) -> bool {
    ch.model
        .qualified_name(&c.func)
        .is_some_and(|q| returns::driver_computes(&q))
        && c.arguments.args.len() == 1
}

pub fn collect_driver_compute(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    if !is_driver_agg(ch, c) {
        return;
    }
    let arg = &c.arguments.args[0];
    let len = ch.model.qualified_name(&c.func).as_deref() == Some("builtins.len");
    // One finding per pull: an aggregate over another one (`sorted(set(..))`, `len(s)`
    // with `s = set(..)`) leaves it to the inner one.
    let hits: Vec<_> = unbounded_pulls(ch, arg)
        .into_iter()
        .filter(|(p, _)| {
            (if len {
                p.holds.counted_by_len()
            } else {
                p.holds.walked_per_row()
            }) && !p.path.iter().any(|(st, w)| {
                *st == PathStep::Wrap && matches!(w, Expr::Call(wc) if is_driver_agg(ch, wc))
            })
        })
        .collect();
    let Some((first, pull)) = hits.first() else {
        return;
    };
    let fname = ch.slice(c.func.range()).to_string();
    let mut fix = None;
    // `len(df.collect())` / `len(df.toPandas())` → `df.count()`.
    if hits.len() == 1 && first.direct() && len {
        let text = format!("{}.count()", paren_src(ch, pull.frame));
        fix = Some(Fix::unsafe_(
            format!("Replace with `{text}`"),
            vec![Edit::replace(expr.range(), text)],
        ));
    }
    let collect = describe::call(ch, pull.call);
    // Overlap sites: the pull calls (one finding per collect, see crate::overlap).
    let mut d = PullSites::of(ch.model, hits.iter().map(|(p, _)| p)).tag(msg!(
        ACT009_AGGREGATE,
        expr.range(),
        function = fname,
        collect
    ));
    if let Some(f) = fix {
        d = d.with_fix(f);
    }
    ch.report(d.with_severity(act009_severity(ch)));
}

/// A test usually pulls a few rows it made itself, often by way of other files where the
/// linter cannot see how many: there the finding is a note.
fn act009_severity(ch: &Checker) -> Severity {
    if sparklint_source::is_test_path(&ch.source.path) {
        Severity::Info
    } else {
        Severity::Warning
    }
}

/// `df.collect()[0]`, `[-1]` and `[:n]` (also through a name bound once to the
/// collect and used only there; no fix then).
pub fn collect_subscript(ch: &mut Checker, s: &ast::ExprSubscript, expr: &Expr) {
    enum Pick {
        First,
        Last,
        /// The bound as written (`5`, `TOP_N`).
        Take(String),
    }
    // Index and bounds are constants: literals or names holding one (`[:TOP_N]`).
    let int = |e: &Expr| ch.model.const_int(e);
    let pick = match &*s.slice {
        Expr::Slice(sl) => {
            let lower_zero = sl.lower.as_deref().is_none_or(|l| int(l) == Some(0));
            match sl.upper.as_deref() {
                Some(u) if int(u).is_some_and(|n| n > 0) && lower_zero && sl.step.is_none() => {
                    Pick::Take(ch.slice(u.range()).to_string())
                }
                _ => return,
            }
        }
        e => match int(e) {
            Some(0) => Pick::First,
            Some(-1) => Pick::Last,
            _ => return,
        },
    };
    // The collected list itself, directly or through names only.
    let hits: Vec<_> = unbounded_pulls(ch, &s.value)
        .into_iter()
        .filter(|(p, _)| p.holds == Holds::RowList && p.through_names())
        .collect();
    let Some((first, pull)) = hits.first() else {
        return;
    };
    let (recv, direct) = (pull.frame, first.direct());
    let call = describe::call(ch, pull.call);
    let base = paren_src(ch, recv);
    let (d, text) = match pick {
        Pick::First => (
            msg!(ACT009_INDEX, expr.range(), call),
            format!("{base}.first()"),
        ),
        Pick::Last => (
            msg!(ACT009_LAST, expr.range(), call),
            format!("{base}.tail(1)[0]"),
        ),
        Pick::Take(n) => (
            msg!(ACT009_SLICE, expr.range(), call, n = n.clone()),
            format!("{base}.take({n})"),
        ),
    };
    let mut d = PullSites::of(ch.model, hits.iter().map(|(p, _)| p)).tag(d);
    if direct {
        d = d.with_fix(Fix::unsafe_(
            format!("Replace with `{text}`"),
            vec![Edit::replace(expr.range(), text)],
        ));
    }
    ch.report(d.with_severity(act009_severity(ch)));
}

// ------------------------------------------------------------------ ACT011

const ACT011: Msg = Msg::new(
    "ACT011",
    "rdd-collect",
    "{call} converts the DataFrame to an RDD only to read rows back; `{fixed}` returns the same rows without the detour.",
)
.help(".rdd is unavailable on Spark Connect, serverless and standard access mode; the DataFrame method also keeps the query in the SQL plan.");

const ACT011_STEPS: Msg = Msg::new(
    "ACT011",
    "rdd-steps",
    "{call} runs the RDD steps in Python workers: every row is pickled out of the JVM and back, one row at a time.",
)
.help("Write the steps as DataFrame operations (select, pyspark.sql.functions, groupBy().agg()) or mapInPandas / mapInArrow (Arrow batches), then collect; .rdd is also unavailable on Spark Connect, serverless and standard access mode.");

const ACT011_FEW: Msg = Msg::new(
    "ACT011",
    "rdd-steps-few-rows",
    "{call} runs the RDD steps in Python workers, for the few rows it returns.",
)
.help("Write the steps as DataFrame operations (select, pyspark.sql.functions); .rdd is unavailable on Spark Connect, serverless and standard access mode.");

pub fn rdd_collect(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    let Some(sc) = ch.model.spark_call(expr) else {
        return;
    };
    let m = sc.method;
    // An RDD pull of rows to the driver; a `row_action` has a DataFrame pull of the same
    // name and signature (the direct `df.rdd.<m>(..)` form gets a fix). The others
    // (`collectAsMap`, `top`, `takeOrdered`, `takeSample`) are reported only after RDD
    // steps (`df.rdd.map(..).collectAsMap()`): directly on `df.rdd` they run no Python
    // worker.
    let pull = |t: Ty| run_of_ty(t, m).is_some_and(|r| r.kind == RunKind::DriverPull);
    if sc.class() != Ty::Rdd || !pull(Ty::Rdd) {
        return;
    }
    let row_action = pull(Ty::DataFrame);
    let recv = sc.receiver;
    // The frame under the RDD handle, through RDD steps, names (every reaching binding)
    // and if-expression arms (`pairs = df.rdd.map(..)` then `pairs.collectAsMap()`):
    // every action on such a name runs the steps again. Every path must start at
    // `<frame>.rdd`. `held` = a name or branch was crossed, so the fix (which rewrites
    // only this expression) is not offered.
    let Some(under) = ch.model.handle_through(recv, &[Kind::Rdd], &mut |e| {
        ch.model
            .spark_call(e)
            .filter(|sc| sc.class() == Ty::Rdd)
            .map(|sc| sc.receiver)
    }) else {
        return;
    };
    let (held, steps, base) = (under.held(), under.steps, under.first().frame);
    // A frame that fits on the driver (row bound, catalog metadata, local data) costs
    // nothing either way; DBX002 still reports the `.rdd` access.
    if under.any_fits_driver(ch.model) {
        return;
    }
    let direct = !steps;
    if direct && !row_action {
        return;
    }
    let call = describe::call(ch, expr);
    // `take(5)` right on the frame's rows, or after per-row steps, reads a few of them.
    let few = run_of_ty(Ty::Rdd, m).is_some_and(|r| r.probe) && ch.model.rdd_steps_stop_early(recv);
    let d = if direct && held {
        let fixed = describe::method(ch, base, m, Some(&c.arguments));
        msg!(ACT011, method_range(expr), call, fixed)
    } else if direct {
        let args = ch.slice(c.arguments.range);
        let text = format!("{}.{m}{args}", paren_src(ch, base));
        let fixed = describe::method(ch, base, m, Some(&c.arguments));
        msg!(ACT011, method_range(expr), call, fixed).with_fix(Fix::unsafe_(
            format!("Replace with `{text}`"),
            vec![Edit::replace(expr.range(), text)],
        ))
    } else if few {
        msg!(ACT011_FEW, method_range(expr), call)
    } else {
        msg!(ACT011_STEPS, method_range(expr), call)
    };
    let d = if few {
        d.with_severity(Severity::Info)
    } else {
        d
    };
    ch.report(d);
}

#[cfg(test)]
mod act003_tests {
    use super::*;

    #[test]
    fn topandas_message_table() {
        let cases: &[(&str, Ty, bool, &str, Severity)] = &[
            (
                "toPandas",
                Ty::DataFrame,
                false,
                ".toPandas() on an unbounded DataFrame materialises it in driver memory (x2-3 for pandas).",
                Severity::Warning,
            ),
            (
                "toArrow",
                Ty::DataFrame,
                false,
                ".toArrow() on an unbounded DataFrame materialises it in driver memory as one Arrow table.",
                Severity::Warning,
            ),
            (
                "to_pandas",
                Ty::PandasOnSparkFrame,
                false,
                ".to_pandas() on unbounded pandas-on-Spark data materialises it in driver memory (x2-3 for pandas).",
                Severity::Warning,
            ),
            (
                "toPandas",
                Ty::DataFrame,
                true,
                ".toPandas() on a DataFrame with no known row bound materialises it in driver memory (filtered/aggregated — size unknown).",
                Severity::Info,
            ),
            (
                "to_numpy",
                Ty::PandasOnSparkFrame,
                true,
                ".to_numpy() on pandas-on-Spark data with no known row bound materialises it in driver memory (filtered/aggregated — size unknown).",
                Severity::Info,
            ),
        ];
        for (m, ty, reduced, msg, sev) in cases {
            let (v, got_sev) = topandas_message(m, *ty, *reduced);
            assert_eq!(
                (crate::msg_text!(v, method = m), got_sev),
                (msg.to_string(), *sev),
                "{m}"
            );
        }
    }
}
