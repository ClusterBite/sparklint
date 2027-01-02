//! ACT — actions & driver rules: ACT001, ACT002, ACT004, ACT006, ACT007, ACT010.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, CmpOp, Expr, ExprContext, Stmt, UnaryOp};
use ruff_text_size::{Ranged, TextRange};
use sparklint_semantic::call_run::{self, Recv, Returns, RunKind};
use sparklint_semantic::dropped::{Lost, result_action};
use sparklint_semantic::evidence::reports_on;
use sparklint_semantic::facts::PerKey;
use sparklint_semantic::handle::Kind;
use sparklint_semantic::pulled::PathStep;
use sparklint_semantic::transform::{PYTHON_FUNCTION, Rerun};
use sparklint_semantic::{BindingKind, Confidence, Const, SparkCall, Ty};

use super::CountVar;
use super::Rule;
use super::describe::{self, short};
use super::helpers::*;
use super::msg::Msg;
use super::pulls::{self, PullSites, RowLoop};
use super::truth_use::TruthUse;
use crate::checker::{Checker, Node};
use crate::diagnostic::{Edit, Fix, Severity};
use crate::msg;
use crate::rewrites;

/// ACT001/002/004/006/007/010/015 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[
    Rule::new("ACT001").call(spark_action).msgs(&[ACT001]),
    Rule::new("ACT002")
        .call(collect_unbounded)
        .msgs(&[ACT002, ACT002_REDUCED]),
    Rule::new("ACT004")
        .stmt(act004_stmt)
        .expr(act004_expr)
        .finish(finish_row_loops)
        .msgs(&[ACT004, ACT004_N_PLUS_ONE, ACT004_PER_KEY]),
    Rule::new("ACT006")
        .call(act006_call)
        .expr(act006_expr)
        .msgs(&[
            ACT006,
            ACT006_HELD,
            ACT006_EXPECTED,
            ACT006_METADATA,
            ACT006_RDD,
        ]),
    Rule::new("ACT007")
        .stmt(act007_stmt)
        .call(act007_call)
        .msgs(&[
            ACT007_LOGGED,
            ACT007_LOGGED_METADATA,
            ACT007_LOGGED_FEW,
            ACT007_DISCARDED,
            ACT007_DISCARDED_FEW,
            ACT007_TIMED,
            ACT007_STATEMENT,
        ]),
    Rule::new("ACT010")
        .call(debug_action_expr)
        .msgs(&[ACT010, ACT010_PLAN, ACT010_SINK]),
    Rule::new("ACT015")
        .call(approx_quantile_exact)
        .msgs(&[ACT015, ACT015_LOOP]),
];

fn act004_stmt(ch: &mut Checker, stmt: &Stmt) {
    if let Stmt::For(f) = stmt {
        driver_row_iteration_for(ch, f);
    }
}

fn act004_expr(ch: &mut Checker, expr: &Expr) {
    if matches!(
        expr,
        Expr::ListComp(_) | Expr::SetComp(_) | Expr::DictComp(_) | Expr::Generator(_)
    ) {
        driver_row_iteration_comp(ch, expr);
    }
}

fn act006_call(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    rdd_is_empty(ch, c, expr);
    count_in_bool_context(ch, expr);
}

fn act006_expr(ch: &mut Checker, expr: &Expr) {
    match expr {
        Expr::Compare(c) => count_compare(ch, c, expr),
        Expr::UnaryOp(u) => not_count(ch, u, expr),
        _ => {}
    }
}

fn act007_stmt(ch: &mut Checker, stmt: &Stmt) {
    // A value the notebook displays (cell-final) is used, not discarded.
    for d in ch.discarded(stmt) {
        if !d.displayed() {
            discarded_action(ch, d.value);
        }
    }
}

fn act007_call(ch: &mut Checker, c: &ast::ExprCall, _expr: &Expr) {
    action_in_logging(ch, c);
}

// ------------------------------------------------------------------ ACT001

const ACT001: Msg = Msg::new(
    "ACT001",
    "action",
    "Spark action: {call} triggers a job (kind: {kind}).",
);

pub fn spark_action(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    let Some(run) = ch.model.call_run(expr) else {
        return;
    };
    let kind = match run.kind() {
        // A `spark.sql(..)` statement that runs at once (a write, table maintenance, a
        // catalog change), `WITH .. INSERT` included.
        _ if run.recv == Recv::Sql => "eager-sql",
        // A Delta table operation changes (or maintains) the table: worded as a write.
        RunKind::DeltaOp => "write",
        k => k.as_str(),
    };
    let range = if run.recv == Recv::Function && run.kind() == RunKind::Display {
        expr.range()
    } else {
        method_range(expr)
    };
    let call = describe::call(ch, expr);
    ch.report(msg!(ACT001, range, call, kind));
}

// ------------------------------------------------------------------ ACT002

const ACT002_HELP: &str = "Keep the work in Spark (aggregate/write), or bound the result with .limit(n) before collecting.";
const ACT002: Msg = Msg::new(
    "ACT002",
    "unbounded",
    ".collect() on a DataFrame with no known row bound pulls everything to the driver.",
)
.help(ACT002_HELP);
const ACT002_REDUCED: Msg = Msg::new(
    "ACT002",
    "reduced",
    ".collect() on a DataFrame with no known row bound pulls everything to the driver (filtered/aggregated — size unknown).",
)
.help(ACT002_HELP);

/// `df.collect()` as a statement that ACT007 only mentions: a statement whose text is not
/// in sight, or an action run to be timed. The rows are not what it is for. Where the
/// notebook displays them (the last value of a cell), they are.
fn runs_for_itself(ch: &Checker, expr: &Expr) -> bool {
    matches!(ch.parent(), Some(Node::Stmt(s @ Stmt::Expr(_))) if !ch.is_cell_final(s))
        && (matches!(expr, Expr::Call(c) if matches!(&*c.func, Expr::Attribute(a)
            if ch.model.unread_statement(&a.value)))
            || ch.experiment().only_timed(ch, expr))
}

pub fn collect_unbounded(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    let Some(sc) = ch.model.spark_call_named(expr, &["collect"]) else {
        return;
    };
    if !sc.has_no_args()
        || !sc.is_dataframe()
        || ch.model.frame_size(sc.receiver).fits_driver()
        || call_run::rejected_on_stream(&sc)
        || ch.model.makes_expectations(expr.start())
        || runs_for_itself(ch, expr)
    {
        return;
    }
    let recv = sc.receiver;
    let (m, sev) = if sc.receiver_ty.size().cut_down() {
        (&ACT002_REDUCED, Severity::Info)
    } else {
        (&ACT002, Severity::Warning)
    };
    let limit = ch.settings.collect_limit;
    let fix = Fix::unsafe_(
        format!("Insert .limit({limit}) before .collect()"),
        vec![Edit::insert(recv.range().end(), format!(".limit({limit})"))],
    );
    ch.report(
        msg!(m, method_range(expr))
            .with_site(expr.range())
            .with_severity(sev)
            .with_fix(fix),
    );
}

// ------------------------------------------------------------------ ACT004

const ACT004_HELP: &str = "Use select/withColumn/groupBy (or mapInPandas/applyInPandas for arbitrary Python) so the work runs on the executors.";
const ACT004: Msg = Msg::new(
    "ACT004",
    "rows",
    "Iterating rows on the driver ({source}) — express this as a DataFrame transformation.",
)
.help(ACT004_HELP);
const ACT004_N_PLUS_ONE: Msg = Msg::new(
    "ACT004",
    "rows-n-plus-one",
    "Iterating rows on the driver ({source}) — express this as a DataFrame transformation. The loop body also runs a Spark action per row (N+1 jobs).",
)
.help(ACT004_HELP);

const ACT004_PER_KEY: Msg = Msg::new(
    "ACT004",
    "rows-per-key",
    "Iterating rows on the driver ({source}): one row per group or distinct value. Fine while there are few of them; the number grows with the data.",
)
.help(ACT004_HELP);

fn body_has_action(ch: &Checker, body: &[Stmt]) -> bool {
    struct V<'c, 'a> {
        ch: &'c Checker<'a>,
        found: bool,
    }
    impl<'b> Visitor<'b> for V<'_, '_> {
        fn visit_stmt(&mut self, s: &'b Stmt) {
            if !matches!(s, Stmt::FunctionDef(_) | Stmt::ClassDef(_)) && !self.found {
                visitor::walk_stmt(self, s);
            }
        }
        fn visit_expr(&mut self, e: &'b Expr) {
            if self.found {
                return;
            }
            if self
                .ch
                .model
                .call_run(e)
                // A catalog change (`DROP TABLE`) runs no job.
                .is_some_and(|r| {
                    r.recv != Recv::Ty(Ty::PandasOnSparkFrame) && r.kind() != RunKind::Command
                })
            {
                self.found = true;
                return;
            }
            if !matches!(e, Expr::Lambda(_)) {
                visitor::walk_expr(self, e);
            }
        }
    }
    let mut v = V { ch, found: false };
    for s in body {
        v.visit_stmt(s);
    }
    v.found
}

/// A driver-side row iteration source, if `iter` is one: how a message names it, the
/// pulls whose rows it walks and what one row stands for. With several pulls, one that
/// has all its rows decides: the loop is as long as the longest of them.
fn row_iteration_source(ch: &Checker, iter: &Expr) -> Option<(String, PullSites, PerKey)> {
    let mut ways = ch.model.pulled_rows(iter);
    ways.retain(|p| p.holds.rows() && !p.fits_driver());
    let hit = (ways.iter())
        .find(|p| p.size.per_key() == PerKey::No)
        .or(ways.first())?;
    // `enumerate(x)` / `zip(x, ..)` / `list(x)` / `sorted(x)` iterate `x`.
    let i = hit.path.iter().position(|(s, _)| *s != PathStep::Wrap);
    let iterated = i.map_or(hit.at, |i| hit.path[i].1);
    let desc = match i.map(|i| hit.path[i].0) {
        // `pdf.iterrows()` / `.to_dict("records")` / `table.to_pylist()`.
        Some(PathStep::FrameRows) => describe::call(ch, iterated),
        // `psdf.iterrows()` / `psdf.to_dict("records")`: the pull is the row method.
        None if hit.pull.is_some_and(|p| p.recv == Ty::PandasOnSparkFrame) => {
            describe::call(ch, iterated)
        }
        Some(PathStep::Name(_)) => name_source(ch, iterated),
        _ if hit.pull.is_some() => format!("for row in {}", describe::call(ch, iterated)),
        _ => name_source(ch, iterated),
    };
    let pulls = PullSites::of(ch.model, &ways);
    Some((desc, pulls, hit.size.per_key()))
}

/// How the rows behind a name were pulled: `rows from df.collect()` when every binding
/// reaching the use is the same call shape, the generic wording otherwise.
fn name_source(ch: &Checker, name: &Expr) -> String {
    let Expr::Name(n) = name else {
        return "rows collected from a DataFrame".into();
    };
    let mut found: Option<String> = None;
    for b in ch.model.reaching(n) {
        let desc = ch
            .model
            .binding(*b)
            .value
            .filter(|v| {
                ch.model.pull_call(v).is_some_and(|p| {
                    matches!(p.run.returns, Returns::Rows | Returns::RowIter)
                        || p.recv == Ty::PandasOnSparkFrame
                })
            })
            .map(|v| format!("rows from {}", describe::call(ch, v)));
        match (desc, &found) {
            (Some(d), None) => found = Some(d),
            (Some(d), Some(f)) if &d == f => {}
            _ => return "rows collected from a DataFrame".into(),
        }
    }
    found.unwrap_or_else(|| "rows collected from a DataFrame".into())
}

fn report_row_iteration(ch: &mut Checker, iter: &Expr, body: Option<&[Stmt]>) {
    let Some((desc, pulls, per_key)) = row_iteration_source(ch, iter) else {
        return;
    };
    // The rules of a pipeline's expectations are a Python dict by definition.
    if ch.model.makes_expectations(iter.start()) {
        return;
    }
    let job_per_row = body.is_some_and(|b| body_has_action(ch, b));
    let (m, sev) = if job_per_row {
        (&ACT004_N_PLUS_ONE, Severity::Warning)
    } else if per_key != PerKey::No {
        (&ACT004_PER_KEY, Severity::Info)
    } else {
        (&ACT004, Severity::Warning)
    };
    let finding = msg!(m, iter.range(), source = desc).with_severity(sev);
    ch.state.row_loops.push(RowLoop {
        pulls,
        job_per_row,
        finding,
    });
}

/// One finding per pull ([`pulls::once_per_pull`]).
fn finish_row_loops(ch: &mut Checker) {
    let loops = std::mem::take(&mut ch.state.row_loops);
    for d in pulls::once_per_pull(loops) {
        ch.report(d);
    }
}

pub fn driver_row_iteration_for(ch: &mut Checker, f: &ast::StmtFor) {
    report_row_iteration(ch, &f.iter, Some(&f.body));
}

pub fn driver_row_iteration_comp(ch: &mut Checker, expr: &Expr) {
    let gens = match expr {
        Expr::ListComp(c) => &c.generators[..],
        Expr::SetComp(c) => &c.generators[..],
        Expr::Generator(c) => &c.generators[..],
        Expr::DictComp(c) => &c.generators[..],
        _ => return,
    };
    for g in gens {
        report_row_iteration(ch, &g.iter, None);
    }
}

// ------------------------------------------------------------------ ACT006

const ACT006_HELP: &str = "isEmpty() (Spark 3.3+) runs a job that stops at the first row; on older versions use len(df.take(1)) == 0. Keep count() only when the number itself is needed.";
const ACT006: Msg = Msg::new(
    "ACT006",
    "count-check",
    "{count} used as an emptiness check scans every row — use {receiver}.isEmpty().",
)
.help(ACT006_HELP);
const ACT006_HELD: Msg = Msg::new(
    "ACT006",
    "held-count",
    "{call} is only used as an emptiness check — use {receiver}.isEmpty() (stops at the first row).",
)
.help(ACT006_HELP);
const ACT006_EXPECTED: Msg = Msg::new(
    "ACT006",
    "expected-empty",
    "{call} checks that there are no rows — isEmpty() would read all the input as well when there are none.",
)
.help("Fine to keep: isEmpty() stops early only when it finds a row. Each check of this kind is a full pass over the frame, so put several in one aggregate: df.agg(F.count_if(cond1), F.count_if(cond2)) (count_if needs Spark 3.5+).");
const ACT006_METADATA: Msg = Msg::new(
    "ACT006",
    "metadata-count",
    "{call} used as an emptiness check: a short job while the count comes from the table's file metadata.",
)
.help("Fine to keep; it reads every row once a filter or a join is added before it, where isEmpty() (Spark 3.3+) still stops at the first row.");
const ACT006_RDD: Msg = Msg::new(
    "ACT006",
    "rdd-is-empty",
    "{call} converts the DataFrame to an RDD first — use {receiver}.isEmpty().",
)
.help(ACT006_HELP);

/// Normalised comparison `count OP k` → Some(true) = "is empty", Some(false) =
/// "is not empty", None = not an emptiness check.
fn emptiness_of(op: CmpOp, k: i64) -> Option<bool> {
    match (op, k) {
        (CmpOp::Gt, 0) | (CmpOp::NotEq, 0) | (CmpOp::GtE, 1) => Some(false),
        (CmpOp::Eq, 0) | (CmpOp::LtE, 0) | (CmpOp::Lt, 1) => Some(true),
        _ => None,
    }
}

fn flip(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::LtE => CmpOp::GtE,
        CmpOp::GtE => CmpOp::LtE,
        other => other,
    }
}

/// The 0 or 1 a count is compared with: a number literal or a name holding one
/// on every path (`ZERO = 0`), int or float (`0.0` compares the same).
fn zero_or_one(ch: &Checker, e: &Expr) -> Option<i64> {
    let n = ch.model.constant(e)?.as_num()?;
    if n == 0.0 {
        Some(0)
    } else if n == 1.0 {
        Some(1)
    } else {
        None
    }
}

/// If `cmp` compares `subject` (by range) against 0 or 1 as an emptiness check,
/// return whether it tests "is empty".
fn compare_emptiness(ch: &Checker, cmp: &ast::ExprCompare, subject: TextRange) -> Option<bool> {
    if cmp.ops.len() != 1 || cmp.operands.len() != 2 {
        return None;
    }
    let (l, r) = (&cmp.operands[0], &cmp.operands[1]);
    let op = cmp.ops[0];
    if l.range() == subject {
        emptiness_of(op, zero_or_one(ch, r)?)
    } else if r.range() == subject {
        emptiness_of(flip(op), zero_or_one(ch, l)?)
    } else {
        None
    }
}

/// `recv` is the count's receiver, written at the site: the rewrite is direct.
fn is_empty_fix(ch: &Checker, recv: &Expr, empty: bool, range: TextRange) -> Option<Fix> {
    let r = paren_src(ch, recv);
    let mut text = if empty {
        format!("{r}.isEmpty()")
    } else {
        format!("not {r}.isEmpty()")
    };
    if !empty && crate::fix_text::not_needs_parens(ch.parent()) {
        text = format!("({text})");
    }
    rewrites::FRAME_IS_EMPTY
        .fix(ch, range, text, true)
        .or_else(|| {
            let text = if empty {
                format!("len({r}.take(1)) == 0")
            } else {
                format!("len({r}.take(1)) > 0")
            };
            rewrites::FRAME_TAKE_ONE.fix(ch, range, text, true)
        })
}

fn with_fix(d: crate::Diagnostic, fix: Option<Fix>) -> crate::Diagnostic {
    match fix {
        Some(f) => d.with_fix(f),
        None => d,
    }
}

/// An emptiness check for which `isEmpty()` saves nothing: info, with the reason.
/// `from_metadata`: the count reads no rows; `expects_none`: the code goes on only when
/// there is no row, and then `isEmpty()` looks through all of them too.
fn no_gain(
    range: TextRange,
    call: &str,
    from_metadata: bool,
    expects_none: bool,
) -> Option<crate::Diagnostic> {
    let d = if from_metadata {
        msg!(ACT006_METADATA, range, call)
    } else if expects_none {
        msg!(ACT006_EXPECTED, range, call)
    } else {
        return None;
    };
    Some(d.with_severity(Severity::Info))
}

/// Reports the emptiness check `expr` of `recv.count()`; `empty`: it is true when there is
/// no row. Not when the count fills a cache that is read later: `isEmpty()` would leave
/// the rest of that work to the next reader.
fn report_emptiness(ch: &mut Checker, recv: &Expr, expr: &Expr, empty: bool, fixable: bool) {
    if fills_cache(ch, recv) {
        return;
    }
    let count = describe::method(ch, recv, "count", None);
    let from_metadata = ch.model.counted_from_metadata(recv);
    let expects_none = ch.required(expr) == Some(empty);
    let range = expr.range();
    let d = no_gain(range, &count, from_metadata, expects_none).unwrap_or_else(|| {
        let receiver = describe::receiver(ch, recv);
        msg!(ACT006, range, count, receiver)
    });
    let fix = (fixable && (from_metadata || !expects_none))
        .then(|| is_empty_fix(ch, recv, empty, range))
        .flatten();
    ch.report(with_fix(d, fix));
}

pub fn count_compare(ch: &mut Checker, c: &ast::ExprCompare, expr: &Expr) {
    for operand in c.operands.iter() {
        let Some(recv) = df_count_call(ch, operand) else {
            continue;
        };
        let Some(empty) = compare_emptiness(ch, c, operand.range()) else {
            continue;
        };
        report_emptiness(ch, recv, expr, empty, true);
        return;
    }
}

pub fn not_count(ch: &mut Checker, u: &ast::ExprUnaryOp, expr: &Expr) {
    if u.op != UnaryOp::Not {
        return;
    }
    let Some(recv) = df_count_call(ch, &u.operand) else {
        return;
    };
    report_emptiness(ch, recv, expr, true, true);
}

pub fn count_in_bool_context(ch: &mut Checker, expr: &Expr) {
    let Some(recv) = df_count_call(ch, expr) else {
        return;
    };
    // `not df.count()` is reported (and fixed as a whole) by `not_count`.
    if matches!(ch.parent(), Some(Node::Expr(Expr::UnaryOp(u))) if u.op == UnaryOp::Not) {
        return;
    }
    let Some(TruthUse::Test { named }) = ch.truth_use(expr) else {
        return;
    };
    // Through a walrus the count is also kept in a name: no rewrite of the value.
    report_emptiness(ch, recv, expr, false, !named);
}

pub fn rdd_is_empty(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    let Some((_, recv, m)) = method_call(expr) else {
        return;
    };
    if m != "isEmpty" || !has_no_args(c) {
        return;
    }
    // The frame under the RDD handle (written out, held in a name, on every path): a
    // frame that fits the driver costs nothing either way (ACT011 agrees; DBX002 still
    // reports the `.rdd` access).
    let Some(under) = ch.model.handle(recv, &[Kind::Rdd]) else {
        return;
    };
    if under.any_fits_driver(ch.model) {
        return;
    }
    let frame = under.first().frame;
    let (call, receiver) = (describe::call(ch, expr), describe::receiver(ch, frame));
    let d = msg!(ACT006_RDD, expr.range(), call, receiver);
    let fix = rewrites::rdd_is_empty_fix(ch, recv, expr.range());
    ch.report(with_fix(d, fix));
}

// ------------------------------------------------------------------ ACT006/ACT007 T2

pub fn init_count_vars(ch: &mut Checker) {
    let model = ch.model;
    for (i, b) in model.bindings().iter().enumerate() {
        if !matches!(b.kind, BindingKind::Assign | BindingKind::AnnAssign) {
            continue;
        }
        let Some(v) = b.value else { continue };
        let Some(recv) = df_count_call(ch, v) else {
            continue;
        };
        let cv = CountVar {
            fills_cache: fills_cache(ch, recv),
            from_metadata: ch.model.counted_from_metadata(recv),
            call_range: method_range(v),
            recv: describe::receiver(ch, recv),
            call: describe::method(ch, recv, "count", None),
            uses: 0,
            emptiness_uses: 0,
            expects_none: false,
            logging_uses: 0,
        };
        ch.state.count_vars.insert(i as u32, cv);
    }
}

pub fn count_var_use(ch: &mut Checker, n: &ast::ExprName, expr: &Expr) {
    if n.ctx != ExprContext::Load {
        return;
    }
    let reaching: Vec<u32> = ch
        .model
        .reaching(n)
        .iter()
        .copied()
        .filter(|b| ch.state.count_vars.contains_key(b))
        .collect();
    if reaching.is_empty() {
        return;
    }
    // Compared with 0 / 1, tested or converted to bool: an emptiness check.
    let (emptiness, expects_none) = match ch.parent() {
        Some(Node::Expr(check @ Expr::Compare(c))) => {
            let empty = compare_emptiness(ch, c, expr.range());
            (
                empty.is_some(),
                empty.is_some() && ch.required(check) == empty,
            )
        }
        _ => (
            ch.truth_use(expr).is_some(),
            ch.required(expr) == Some(false),
        ),
    };
    let logging = !emptiness && inside_logging_sink(ch, expr);
    for b in reaching {
        if let Some(cv) = ch.state.count_vars.get_mut(&b) {
            cv.uses += 1;
            if emptiness {
                cv.emptiness_uses += 1;
            }
            cv.expects_none |= expects_none;
            if logging {
                cv.logging_uses += 1;
            }
        }
    }
}

pub fn finish_count_vars(ch: &mut Checker) {
    let mut vars: Vec<CountVar> = ch.state.count_vars.values().cloned().collect();
    vars.sort_by_key(|v| v.call_range.start());
    for v in vars {
        if v.uses == 0 {
            continue;
        }
        if v.fills_cache {
            continue;
        }
        if v.emptiness_uses == v.uses {
            let d = no_gain(v.call_range, &v.call, v.from_metadata, v.expects_none);
            ch.report(d.unwrap_or_else(|| {
                msg!(ACT006_HELD, v.call_range, call = v.call, receiver = v.recv)
            }));
        } else if v.logging_uses == v.uses {
            ch.report(logged(v.call_range, v.call, v.from_metadata));
        }
    }
}

// ------------------------------------------------------------------ ACT007

const ACT007_LOGGED: Msg = Msg::new(
    "ACT007",
    "logged",
    "{call} is computed only to be logged — a full job for a log line.",
)
.help("Drop it, read numOutputRows from the Delta commit, or use df.observe() to compute the metric in the same job.");
const ACT007_LOGGED_METADATA: Msg = Msg::new(
    "ACT007",
    "logged-metadata",
    "{call} is computed only to be logged: a job for a log line, a short one while the count comes from the table's file metadata.",
)
.help("Fine to keep; it reads every row once a filter or a join is added before it.");
const ACT007_LOGGED_FEW: Msg = Msg::new(
    "ACT007",
    "logged-few-rows",
    "{call} is computed only to be logged: an extra job for a log line, though it stops after a few rows.",
)
.help("Remove it where nobody reads the output.");
const ACT007_DISCARDED_FEW: Msg = Msg::new(
    "ACT007",
    "discarded-few-rows",
    "{call} result is discarded: an extra job for nothing, though it stops after a few rows.",
)
.help("Remove the call.");
const ACT007_TIMED: Msg = Msg::new(
    "ACT007",
    "timed",
    "{call} runs only to be timed: its result is discarded and the code around it reads the clock.",
)
.help("Fine in a benchmark. Remove it from a job: it is a full Spark job for one timing.");
const ACT007_STATEMENT: Msg = Msg::new(
    "ACT007",
    "discarded-statement",
    "{call} result is discarded: a full Spark job for nothing if the SQL text, which is not in sight here, is a query.",
)
.help("Fine for a command (REFRESH, CALL ..) or where running the query is the point, as in a benchmark. Otherwise remove the call.");
const ACT007_DISCARDED: Msg = Msg::new(
    "ACT007",
    "discarded",
    "{call} result is discarded — a full Spark job whose result is never used.",
)
.help("Remove the call; use df.observe() or the write's Delta history for row counts.");

/// The call stops after a few rows of a plan with nothing to finish first (`take(3)` on
/// projections and filters).
fn few_rows(ch: &Checker, sc: &SparkCall) -> bool {
    call_run::run_of_ty(sc.class(), sc.method).is_some_and(|r| r.probe)
        && !matches!(ch.model.rerun(sc.receiver), Some(Rerun::Work(steps))
            if steps.iter().any(|s| *s != PYTHON_FUNCTION))
}

/// A count of the frame `e` fills a cache other code reads (or reads one). Not
/// `df.cache().count()` when `df` is not used after it: nothing reads that cache.
fn fills_cache(ch: &Checker, e: &Expr) -> bool {
    let model = ch.model;
    if !model.ty_of(e).facts.cached {
        return false;
    }
    let Some(site) = model.cache_site(e) else {
        return true; // held in a name: PRF008 knows its readers
    };
    let frame = site.receiver();
    match frame {
        Expr::Name(n) => {
            let bindings = model.bindings();
            // A parameter or a name of another scope: its other readers are out of sight.
            let held = !model.reaching(n).is_empty()
                && model.reaching(n).iter().all(|b| {
                    let b = model.binding(*b);
                    b.kind != BindingKind::Param
                        && model.function_scope_of(b.scope)
                            == model.function_scope_at(n.range.start())
                });
            // SQL over a view of the same plan reads the cache.
            let mut viewed = false;
            for stmt in &ch.module.body {
                super::platform::walk_stmt_exprs(stmt, &mut |e| {
                    viewed |= matches!(e, Expr::Call(c)
                        if matches!(&*c.func, Expr::Attribute(a)
                            if matches!(&*a.value, Expr::Name(v) if v.id == n.id
                                && model.reaching(v).iter().any(|b| model.reaching(n).contains(b))))
                            && model.registered_view(c).is_some());
                });
            }
            !held
                || viewed
                || (bindings.iter().enumerate()).any(|(i, b)| {
                    b.kind == BindingKind::CacheMarker
                        && b.value.is_some_and(|v| v.range() == e.range())
                        && model.binding_uses(i as u32).next().is_some()
                })
        }
        // `spark.table("t").cache().count()`: nothing holds the cached frame.
        Expr::Call(_) => false,
        _ => true,
    }
}

/// A result only written to a log; `from_metadata`: a count that reads no rows
/// ([`sparklint_semantic::SemanticModel::counted_from_metadata`]).
fn logged(at: TextRange, call: String, from_metadata: bool) -> crate::Diagnostic {
    if from_metadata {
        msg!(ACT007_LOGGED_METADATA, at, call).with_severity(Severity::Info)
    } else {
        msg!(ACT007_LOGGED, at, call)
    }
}

/// A value thrown away by a statement ([`Checker::discarded`]): reported when it is a
/// lost job ([`Lost::Job`]) that fills no `Observation`.
pub fn discarded_action(ch: &mut Checker, value: &Expr) {
    if ch.model.dropped(value) != Lost::Job {
        return;
    }
    let Some(sc) = ch.model.spark_call(value) else {
        return;
    };
    // `df.head()` ends many pandas notebook cells: a name like `df` alone does not make
    // it a Spark frame.
    if sc.method == "head" && sc.has_no_args() && sc.confidence() != Confidence::Certain {
        return;
    }
    // The action that fills a `df.observe(obs, ..)` Observation is the point of the
    // observe pattern (the rule's own advice), not discarded work.
    if fills_observation(ch, value, sc.receiver) {
        return;
    }
    let call = describe::call(ch, value);
    ch.report(if few_rows(ch, &sc) {
        msg!(ACT007_DISCARDED_FEW, method_range(value), call).with_severity(Severity::Info)
    } else if ch.experiment().only_timed(ch, value) {
        msg!(ACT007_TIMED, method_range(value), call).with_severity(Severity::Info)
    } else if ch.model.unread_statement(sc.receiver) {
        msg!(ACT007_STATEMENT, method_range(value), call).with_severity(Severity::Info)
    } else {
        msg!(ACT007_DISCARDED, method_range(value), call)
    });
}

/// A discarded action runs to fill a Spark `Observation` when its function (or the
/// module, for top-level code) holds a value typed `pyspark.sql.Observation`
/// (constructed there or an annotated parameter), or when the action's DataFrame was
/// unpacked from the same call as a value whose `.get` property is read afterwards
/// (`checked_df, observation = engine.apply_checks(df, ..)`; `checked_df.count()`;
/// `observation.get`).
fn fills_observation(ch: &Checker, action: &Expr, recv: &Expr) -> bool {
    let model = ch.model;
    let at = action.range().start();
    let scope = model.function_scope_at(at);
    let in_scope = |r: TextRange| model.function_scope_at(r.start()) == scope;
    if model
        .bindings()
        .iter()
        // A parameter sits in the def header, outside its function's range: use its scope.
        .any(|b| b.ty.ty == Ty::Observation && (b.scope == scope || in_scope(b.range)))
    {
        return true;
    }
    let Some(name) = root_name(recv) else {
        return false;
    };
    let unpacked: Vec<TextRange> = model
        .reaching(name)
        .iter()
        .map(|&b| model.binding(b))
        .filter(|b| b.kind == BindingKind::Assign)
        .map(|b| b.stmt_range)
        .collect();
    model.bindings().iter().enumerate().any(|(i, b)| {
        b.kind == BindingKind::Assign
            && b.name != name.id.as_str()
            && unpacked.contains(&b.stmt_range)
            && model.binding_uses(i as u32).any(|u| {
                u.range.start() > at
                    && in_scope(u.range)
                    && u.attr.as_deref() == Some("get")
                    && !u.called
            })
    })
}

pub fn action_in_logging(ch: &mut Checker, c: &ast::ExprCall) {
    if !is_logging_sink(ch, c) {
        return;
    }
    let mut found: Vec<(TextRange, crate::Diagnostic)> = Vec::new();
    let args: Vec<&Expr> = c
        .arguments
        .args
        .iter()
        .chain(c.arguments.keywords.iter().map(|k| &k.value))
        .collect();
    for a in args {
        walk_exprs(a, &mut |e| {
            let Some(sc) = ch.model.spark_call(e) else {
                return;
            };
            let m = sc.method;
            let hit = if m == "getNumPartitions" {
                // Planning only, except that adaptive execution runs the shuffles first.
                sc.class() == Ty::Rdd && matches!(ch.model.rerun(sc.receiver), Some(Rerun::Work(_)))
            } else {
                result_action(&sc)
                    && !(m == "count" && !sc.has_no_args())
                    && sc.is_dataframe()
                    && !sc.size().cheap_action()
                    // The count of a cached frame fills the cache its other readers use
                    // (or reads it): what [`Lost::Job`] says of a dropped one.
                    && !(m == "count" && fills_cache(ch, sc.receiver))
            };
            if hit {
                let (at, call) = (method_range(e), describe::call(ch, e));
                let d = if m != "getNumPartitions" && few_rows(ch, &sc) {
                    msg!(ACT007_LOGGED_FEW, at, call).with_severity(Severity::Info)
                } else {
                    let metadata = m == "count" && ch.model.counted_from_metadata(sc.receiver);
                    logged(at, call, metadata)
                };
                found.push((at, d));
            }
        });
    }
    found.sort_by_key(|(r, ..)| r.start());
    found.dedup_by_key(|(r, ..)| *r);
    for (_, d) in found {
        ch.report(d);
    }
}

// ------------------------------------------------------------------ ACT010

const ACT010_HELP: &str = "Delete it before the code runs as a job; where someone reads the output, keep it with `# noqa: ACT010`.";
const ACT010: Msg = Msg::new(
    "ACT010",
    "debug-action",
    "{call} left in pipeline code triggers extra jobs (nobody reads the output in a scheduled run).",
)
.help(ACT010_HELP);
const ACT010_PLAN: Msg = Msg::new(
    "ACT010",
    "debug-plan",
    "{call} left in pipeline code prints to the driver log: it runs no job, but it is noise in a scheduled run (and a server round trip on Spark Connect).",
)
.help(ACT010_HELP);
const ACT010_SINK: Msg = Msg::new(
    "ACT010",
    "debug-sink",
    "{call} is a debug sink: the stream's output is printed to the driver log (console) or kept in driver memory (memory), not stored.",
)
.help("Write the stream to a durable sink such as a Delta table; for a benchmark use the `noop` format.");

pub fn debug_action_expr(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    use sparklint_semantic::reader::SinkKind;
    let mut always_info = false;
    let mut sink = false;
    let mut variant = &ACT010;
    let what: String;
    // The unsafe fix deletes the statement: only offered when the DataFrame is proven.
    // A named exception to the Spark-call verdict (`evidence::reports_on`): this is fix
    // safety, not whether to report.
    let certain;
    if matches!(&*c.func, Expr::Attribute(_)) {
        let Some(sc) = ch.model.spark_call(expr) else {
            return;
        };
        let (m, rt) = (sc.method, sc.receiver_ty);
        certain = rt.is_certain();
        match m {
            // A cheap preview (`df.limit(10).show()`, driver-built data; not a one-row
            // aggregate that reads the whole frame) is a deliberate small look, the
            // same answer as the global `display(x)` below.
            "show" | "display" if rt.is_dataframe() => {
                // Not on a SQL statement's own result (`spark.sql("OPTIMIZE t").show()`):
                // call_run says that shows rows computed already.
                if rt.size().cheap_preview() || ch.model.call_run(expr).is_none() {
                    return;
                }
                what = describe::call(ch, expr);
            }
            "printSchema" | "explain" if rt.is_dataframe() => {
                always_info = true;
                variant = &ACT010_PLAN;
                what = describe::call(ch, expr);
            }
            // A streaming query started on a debug sink, once per chain: the format the
            // query ends up with (the last `.format()`, or `start(.., format=..)` /
            // `toTable(.., format=..)`), any case.
            "start" | "toTable" if rt.ty == Ty::DataStreamWriter => {
                let chain = sparklint_semantic::reader::Chain::read(ch.model, &sc);
                if !chain.is_some_and(|w| w.sink_kind() == SinkKind::Debug) {
                    return;
                }
                variant = &ACT010_SINK;
                sink = true;
                what = describe::call(ch, expr);
            }
            _ => return,
        }
    } else {
        // `display(x)` runs a Spark job only for a Spark DataFrame (call_run): not for
        // `display(dbutils.fs.ls(..))`, a pandas frame, a figure, `display(df.head(5))`
        // or a SQL statement's own result (`display(spark.sql("OPTIMIZE t"))`), and a
        // cheap preview (`df.limit(10)`, driver-built data, catalog metadata; not
        // `df.agg(..)`, which reads every row) is a deliberate small look.
        // `displayHTML(..)` renders a string and never runs a job.
        let Some(arg) = ch
            .model
            .call_run(expr)
            .filter(|r| r.recv == Recv::Function && r.kind() == RunKind::Display)
            .and_then(|r| r.on)
        else {
            return;
        };
        let t = ch.model.ty_of(arg);
        if t.size().cheap_preview() {
            return;
        }
        certain = t.is_certain();
        what = describe::call(ch, expr);
    }
    let severity = if always_info || ch.is_notebook() {
        Severity::Info
    } else {
        Severity::Warning
    };
    let mut d = msg!(variant, method_range(expr), call = what).with_severity(severity);
    // No fix for a debug sink (as documented): the query needs another sink, not deleting.
    if certain
        && !sink
        && let Some(Node::Stmt(stmt @ Stmt::Expr(se))) = ch.parent()
        && se.value.range() == expr.range()
    {
        d = d.with_fix(delete_stmt_fix(ch, stmt));
    }
    ch.report(d);
}

// ------------------------------------------------------------------ ACT015

/// `df.approxQuantile(col, probs, 0)` / `df.stat.approxQuantile(..., relativeError=0.0)`:
/// a relative error of 0 computes exact quantiles, which the docs warn "could be very
/// expensive".
pub fn approx_quantile_exact(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    let Some(sc) = ch.model.spark_call_named(expr, &["approxQuantile"]) else {
        return;
    };
    let (recv, rt) = (sc.receiver, sc.receiver_ty);
    // The frame the quantiles are computed over: the receiver, or the DataFrame under
    // the `df.stat` handle (written out or held in a name).
    let frame = (rt.ty == Ty::StatFunctions)
        .then(|| ch.model.handle(recv, &[Kind::Stat]))
        .flatten()
        .map(|u| u.first().info);
    // The Spark-call verdict (approxQuantile exists only on DataFrames and their stat
    // handle, so a Likely receiver is enough).
    let spark = match rt.ty {
        Ty::DataFrame => reports_on(&rt, sc.method),
        Ty::StatFunctions => {
            reports_on(&rt, sc.method)
                || frame.is_some_and(|t| t.ty == Ty::DataFrame && reports_on(&t, sc.method))
        }
        _ => false,
    };
    if !spark || c.arguments.keywords.iter().any(|k| k.arg.is_none()) {
        return;
    }
    // Exact quantiles of a frame that fits the driver (driver-built data, `limit(n)`,
    // a one-row aggregate) are a cheap pass.
    let small = match frame {
        Some(t) if t.ty == Ty::DataFrame => t.size().fits_driver(),
        _ => sc.size().fits_driver(),
    };
    if small {
        return;
    }
    let Some(err) = sc.arg(2, "relativeError") else {
        return;
    };
    if ch.model.constant(err).and_then(Const::as_num) != Some(0.0) {
        return;
    }
    let m = if ch.model.runs(expr.start()).repeats() {
        &ACT015_LOOP
    } else {
        &ACT015
    };
    let error = short(ch, err);
    ch.report(msg!(m, method_range(expr), error));
}

// ------------------------------------------------------------------ ACT015

const ACT015_HELP: &str =
    "Use a small relative error (0.001-0.01 is plenty for thresholds and outlier bounds).";
const ACT015: Msg = Msg::new(
    "ACT015",
    "exact",
    "approxQuantile(..., relativeError={error}) computes exact quantiles: a full pass over the data that the Spark docs call \"very expensive\".",
)
.help(ACT015_HELP);
const ACT015_LOOP: Msg = Msg::new(
    "ACT015",
    "exact-in-loop",
    "approxQuantile(..., relativeError={error}) computes exact quantiles: a full pass over the data that the Spark docs call \"very expensive\". Inside a loop it runs on every iteration.",
)
.help(ACT015_HELP);
