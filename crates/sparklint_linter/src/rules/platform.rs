//! DBX — platform compatibility: DBX001 spark-context-access, DBX002 rdd-access,
//! DBX003 input-file-name, DBX016 list-tables-existence-check.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr, ExprContext, OperatorPrecedence, Stmt};
use ruff_text_size::{Ranged, TextRange, TextSize};
use sparklint_semantic::Hops;
use sparklint_semantic::chain::{End, Tree, Walk};
use sparklint_semantic::columns::ColumnRefs;
use sparklint_semantic::pulled::Holds;
use sparklint_semantic::{CatalogListing, ScopeKind, Ty, condition, str_literal};

use super::Rule;
use super::describe;
use super::exec_context::{Probe, Run};
use super::helpers::*;
use super::msg::Msg;
use crate::checker::{Checker, Node};
use crate::diagnostic::{Diagnostic, Edit, Fix, Severity};
use crate::fix_text::{Named, fresh_name, one_line};
use crate::msg;
use crate::rewrites;

/// DBX001/002/003/016 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[
    Rule::new("DBX001")
        .expr(dbx001_expr)
        .msgs(&[DBX001, DBX001_GLOBAL]),
    Rule::new("DBX002").expr(dbx002_expr).msgs(&[DBX002]),
    Rule::new("DBX003")
        .call(input_file_name)
        .msgs(&[DBX003, DBX003_BLOCK]),
    Rule::new("DBX016")
        .expr(list_tables_existence_check)
        .stmt(list_tables_existence_loop)
        .call(show_tables_filter)
        .msgs(&[DBX016, DBX016_LOOP]),
];

const DBX001_HELP: &str = "Use SparkSession APIs: spark.createDataFrame(rows) for parallelize, spark.conf.get(k) for getConf, F.broadcast(df) for broadcast joins. Delete sc.setLogLevel(..): serverless has no Spark log to set.";
const DBX001: Msg = Msg::new(
    "DBX001",
    "context",
    "{what} is unavailable on Spark Connect and serverless; on standard access mode most of its functions (parallelize, textFile, getConf, …) are blocked on every runtime.",
)
.help(DBX001_HELP);
const DBX001_GLOBAL: Msg = Msg::new(
    "DBX001",
    "context-global",
    "The `{name}` global is unavailable on Spark Connect and serverless; on standard access mode most of its functions (parallelize, textFile, getConf, …) are blocked on every runtime.",
)
.help(DBX001_HELP);
const DBX002: Msg = Msg::new(
    "DBX002",
    "rdd",
    "{call} is not supported on Spark Connect, serverless or standard access mode.",
)
.help("Use DataFrame APIs: df.isEmpty(), df.collect(), mapInPandas/applyInPandas for row-wise Python.");
const DBX003_HELP: &str = "Read the file-metadata column instead: F.col(\"_metadata.{field}\") on a file-source DataFrame, or _metadata.{field} in SQL over a file-based table.";
const DBX003: Msg = Msg::new(
    "DBX003",
    "input-file-name",
    "input_file_name() is not available on Unity Catalog, deprecated since Databricks Runtime 13.3 LTS and no longer supported from 17.3 LTS — use the _metadata.file_path column.",
)
.help(DBX003_HELP);
const DBX003_BLOCK: Msg = Msg::new(
    "DBX003",
    "input-file-block",
    "{func}() is not available on Unity Catalog and is deprecated since Databricks Runtime 13.3 LTS — use the _metadata.{field} column.",
)
.help(DBX003_HELP);
const DBX016_HELP: &str = "Use {api} — one lookup. A pattern argument (listTables(db, pattern) / SHOW TABLES LIKE) also keeps the listing small.";
const DBX016: Msg = Msg::new(
    "DBX016",
    "listing-lookup",
    "Existence check for one {what} by listing every {what}: the driver fetches the whole listing (one metastore round trip per page on Unity Catalog) to test a single name.",
)
.help(DBX016_HELP);
const DBX016_LOOP: Msg = Msg::new(
    "DBX016",
    "listing-lookup-in-loop",
    "Existence check for one {what} by listing every {what}: the driver fetches the whole listing (one metastore round trip per page on Unity Catalog) to test a single name. Inside a loop, the full listing is fetched on every iteration.",
)
.help(DBX016_HELP);

fn dbx001_expr(ch: &mut Checker, expr: &Expr) {
    if matches!(expr, Expr::Call(_) | Expr::Attribute(_) | Expr::Name(_)) {
        spark_context_access(ch, expr);
    }
}

fn dbx002_expr(ch: &mut Checker, expr: &Expr) {
    if let Expr::Attribute(a) = expr {
        rdd_access(ch, a, expr);
    }
}

// ------------------------------------------------------------------ DBX001

/// Every expression of a statement, nested statements included.
pub(super) fn walk_stmt_exprs<'a>(stmt: &'a Stmt, f: &mut dyn FnMut(&'a Expr)) {
    struct V<'f, 'a>(&'f mut dyn FnMut(&'a Expr));
    impl<'a> Visitor<'a> for V<'_, 'a> {
        fn visit_expr(&mut self, e: &'a Expr) {
            (self.0)(e);
            visitor::walk_expr(self, e);
        }
    }
    V(f).visit_stmt(stmt);
}

/// What ties a file to a cluster of its own, whatever platform it is moved to.
#[derive(Debug, Default)]
pub(crate) struct OwnCluster {
    /// The file sets a master, known or not.
    sets_master: bool,
    /// The file brings its own Spark ([`installs_spark`]), or its driver answers on
    /// `localhost` only, whichever way it runs: no executor on another machine could
    /// reach it. Not a file that uses `dbutils`: that one runs on Databricks.
    own_spark: bool,
    /// Code that runs in AWS Glue only ([`needing`] `awsglue`): that library runs nowhere
    /// else.
    glue: Vec<TextRange>,
    /// Every master the file sets is a local one (`local`, `local[2]`), and it sets one
    /// whichever way it runs ([`on_every_path`]); without one, the file brings its own
    /// Spark ([`installs_spark`]).
    local_master: bool,
    /// RDDs a context makes for something else than the RDD-only libraries.
    other_rdds: bool,
    /// Arguments of the RDD-only libraries: `pyspark.mllib`, DStreams.
    rdd_only: Vec<TextRange>,
    /// Arguments of model libraries that run on one machine.
    one_machine: Vec<TextRange>,
}

/// Libraries that take RDDs and have no DataFrame version of the call.
const RDD_ONLY: &[&str] = &["pyspark.mllib.", "pyspark.streaming."];

/// Model libraries that take their rows in driver memory. Scores alone
/// (`sklearn.metrics`) do not count: `pyspark.ml.evaluation` works them out on the cluster.
const ONE_MACHINE: &[&str] = &[
    "sklearn.",
    "xgboost.",
    "lightgbm.",
    "catboost.",
    "statsmodels.",
    "prophet.",
];

/// Whether `c` calls a library of [`ONE_MACHINE`], or a method of an object it made
/// (`LogisticRegression().fit(x, y)`).
fn on_one_machine(ch: &Checker, c: &ast::ExprCall) -> bool {
    let of_library = |f: &Expr| {
        ch.model.qualified_name(f).is_some_and(|q| {
            !["xgboost.spark.", "sklearn.metrics."]
                .iter()
                .any(|p| q.starts_with(p))
                && ONE_MACHINE.iter().any(|p| q.starts_with(p))
        })
    };
    if of_library(&c.func) {
        return true;
    }
    let Expr::Attribute(a) = &*c.func else {
        return false;
    };
    let (made, _) = ch.model.known_values(&a.value, Hops::DEFAULT);
    made.iter()
        .any(|(e, _)| matches!(e, Expr::Call(m) if of_library(&m.func)))
}

impl OwnCluster {
    fn read(ch: &Checker) -> Self {
        let mut masters: Vec<(TextRange, bool)> = Vec::new();
        let (mut rdds, mut starts) = (Vec::new(), Vec::new());
        let (mut local_drivers, mut dbutils) = (Vec::new(), false);
        let (mut rdd_only, mut one_machine, mut scores) = (Vec::new(), Vec::new(), Vec::new());
        for stmt in &ch.module.body {
            walk_stmt_exprs(stmt, &mut |e| {
                dbutils |= e.is_name_expr() && ch.model.ty_of(e).ty == Ty::DbUtils;
                let Expr::Call(c) = e else { return };
                if let Some(m) = master_set(ch, c) {
                    let local = |m: String| m.trim().to_ascii_lowercase().starts_with("local");
                    masters.push((c.range(), ch.model.exact_text(m).is_some_and(local)));
                }
                if local_driver(ch, c) {
                    local_drivers.push(c.range());
                }
                if let Expr::Attribute(a) = &*c.func {
                    let made = || ch.model.ty_of(e);
                    if ch.model.ty_of(&a.value).ty == Ty::SparkContext
                        && made().ty == Ty::Rdd
                        && !made().size().fits_driver()
                    {
                        rdds.push(c.range());
                    }
                    if a.attr.as_str() == "getOrCreate" {
                        starts.push(e);
                    }
                }
                if ch
                    .model
                    .qualified_name(&c.func)
                    .is_some_and(|q| RDD_ONLY.iter().any(|p| q.starts_with(p)))
                {
                    rdd_only.push(c.arguments.range);
                }
                if on_one_machine(ch, c) {
                    one_machine.push(c.arguments.range);
                } else if (ch.model.qualified_name(&c.func))
                    .is_some_and(|q| q.starts_with("sklearn.metrics."))
                {
                    scores.push(c.arguments.range);
                }
            });
        }
        // The labels of a model that runs on this machine are scored here too.
        if !one_machine.is_empty() {
            one_machine.append(&mut scores);
        }
        let local: Vec<TextRange> = masters.iter().map(|(at, _)| *at).collect();
        // A session started in another function than the one with the master. One the
        // module itself starts is running already: `getOrCreate()` returns it.
        let model = ch.model;
        let scope = |at: TextRange| model.function_scope_at(at.start());
        let of_module = |s| model.scope(s).kind == ScopeKind::Module;
        let bare_start = starts.iter().any(|e| {
            !(local.iter()).any(|m| of_module(scope(*m)) || scope(*m) == scope(e.range()))
                && names_no_master(ch, e)
        });
        let own_spark =
            !dbutils && (installs_spark(ch) || on_every_path(&ch.module.body, &local_drivers));
        OwnCluster {
            sets_master: !masters.is_empty(),
            own_spark,
            glue: if dbutils {
                Vec::new()
            } else {
                needing(ch, "awsglue")
            },
            local_master: if masters.is_empty() {
                own_spark
            } else {
                masters.iter().all(|(_, local)| *local)
                    && !bare_start
                    && on_every_path(&ch.module.body, &local)
            },
            other_rdds: rdds.iter().any(|r| !feeds(ch, *r, &rdd_only)),
            rdd_only,
            one_machine,
        }
    }
}

/// Whether `body` reaches one of the calls `sites` whichever way it runs: not one that
/// only one side of an `if` has (`if dev: builder = builder.master("local[*]")`), where
/// the other side runs on a cluster. A function counts as run.
fn on_every_path(body: &[Stmt], sites: &[TextRange]) -> bool {
    body.iter().any(|s| {
        let has = |r: TextRange| sites.iter().any(|m| r.contains_range(*m));
        if !has(s.range()) {
            return false;
        }
        match s {
            Stmt::If(i) if is_main_guard(&i.test) => on_every_path(&i.body, sites),
            Stmt::If(i) => {
                has(i.test.range())
                    || (i.elif_else_clauses.last().is_some_and(|c| c.test.is_none())
                        && on_every_path(&i.body, sites)
                        && (i.elif_else_clauses.iter()).all(|c| on_every_path(&c.body, sites)))
            }
            Stmt::FunctionDef(f) => on_every_path(&f.body, sites),
            Stmt::ClassDef(c) => on_every_path(&c.body, sites),
            Stmt::With(w) => {
                w.items.iter().any(|i| has(i.range())) || on_every_path(&w.body, sites)
            }
            Stmt::For(f) => on_every_path(&f.body, sites),
            Stmt::While(w) => on_every_path(&w.body, sites),
            Stmt::Try(t) => on_every_path(&t.body, sites) || on_every_path(&t.finalbody, sites),
            Stmt::Match(_) => false,
            _ => {
                // `b.master("local") if dev else b`
                let mut chosen: Vec<TextRange> = Vec::new();
                walk_stmt_exprs(s, &mut |e| {
                    if let Expr::If(i) = e
                        && has(i.body.range()) != has(i.orelse.range())
                    {
                        chosen.push(i.range());
                    }
                });
                sites.iter().any(|m| {
                    s.range().contains_range(*m) && !chosen.iter().any(|c| c.contains_range(*m))
                })
            }
        }
    })
}

/// `__name__ == "__main__"`: true when the file is run, which is what it is read for.
fn is_main_guard(test: &Expr) -> bool {
    matches!(test, Expr::Compare(c)
        if c.operands.iter().any(|o| matches!(o, Expr::Name(n) if n.id.as_str() == "__name__")))
}

/// Whether the session start `e` = `<builder>.getOrCreate()` shows all of its settings and
/// no master among them.
fn names_no_master(ch: &Checker, e: &Expr) -> bool {
    let steps = ch.model.chain(e, Walk::DEFAULT, &mut |s| match s {
        Expr::Call(c) => Some(&*c.func.as_attribute_expr()?.value),
        Expr::Attribute(a) => Some(&*a.value),
        _ => None,
    });
    !steps.any_step(&mut |s| {
        matches!(s, Expr::Call(c) if master_set(ch, c).is_some()
            || c.arguments.find_keyword("conf").is_some())
    })
}

/// Whether a file sets up Spark on the machine it runs on: it looks for an installation
/// (`findspark`; not in a `try` that goes on without it), or a shell line installs PySpark
/// (`!pip install pyspark`). A cluster has both.
fn installs_spark(ch: &Checker) -> bool {
    struct Finds<'c, 'a> {
        ch: &'c Checker<'a>,
        found: bool,
    }
    impl<'a> Visitor<'a> for Finds<'_, 'a> {
        fn visit_stmt(&mut self, s: &'a Stmt) {
            let named = match s {
                Stmt::Import(i) => i.names.iter().any(|a| a.name.as_str() == "findspark"),
                Stmt::ImportFrom(i) => i.module.as_ref().is_some_and(|m| m == "findspark"),
                _ => false,
            };
            let missing = ["ImportError", "ModuleNotFoundError", "Exception"];
            self.found |= named && !self.ch.caught_at(s.range(), &missing);
            visitor::walk_stmt(self, s);
        }
    }
    let mut finds = Finds { ch, found: false };
    finds.visit_body(&ch.module.body);
    finds.found
        || ch.source.raw_text().lines().any(|line| {
            // An `.ipynb` keeps its lines as JSON strings.
            let line = line.trim_start_matches([' ', '\t', '"']);
            let mut words = line.split(|c: char| c.is_whitespace() || "\"\\,;=<>~".contains(c));
            line.starts_with('!') && line.contains("pip") && words.any(|w| w == "pyspark")
        })
}

/// `config("spark.driver.host", "localhost")`, also the address it binds to.
fn local_driver(ch: &Checker, c: &ast::ExprCall) -> bool {
    let is = |i: usize, any: &[&str]| {
        (c.arguments.args.get(i))
            .and_then(|e| ch.model.exact_text(e))
            .is_some_and(|t| any.iter().any(|a| t.eq_ignore_ascii_case(a)))
    };
    matches!(&*c.func, Expr::Attribute(a) if matches!(a.attr.as_str(), "config" | "set"))
        && is(0, &["spark.driver.host", "spark.driver.bindAddress"])
        && is(1, &["localhost", "127.0.0.1"])
}

/// The code that cannot run without `package`: the whole file when the module itself
/// imports it, else the function or the `if` that does. Not a `try` that goes on where
/// it is missing (`except ImportError: GlueContext = None`): that file runs elsewhere too.
fn needing(ch: &Checker, package: &str) -> Vec<TextRange> {
    struct Needing<'c, 'a> {
        ch: &'c Checker<'a>,
        package: &'c str,
        within: TextRange,
        out: Vec<TextRange>,
    }
    impl<'a> Visitor<'a> for Needing<'_, 'a> {
        fn visit_stmt(&mut self, s: &'a Stmt) {
            let of = |m: &str| m.split('.').next() == Some(self.package);
            let found = match s {
                Stmt::Import(i) => i.names.iter().any(|a| of(&a.name)),
                Stmt::ImportFrom(i) => i.level == 0 && i.module.as_ref().is_some_and(|m| of(m)),
                _ => false,
            };
            let module = self.within == self.ch.module.range;
            let missing = ["ImportError", "ModuleNotFoundError"];
            if found && !(module && self.ch.caught_at(s.range(), &missing)) {
                self.out.push(self.within);
            }
            let outer = self.within;
            match s {
                Stmt::FunctionDef(f) => self.within = f.range,
                Stmt::If(i) if module && !is_main_guard(&i.test) => self.within = i.range,
                _ => {}
            }
            visitor::walk_stmt(self, s);
            self.within = outer;
        }
    }
    let mut v = Needing {
        ch,
        package,
        within: ch.module.range,
        out: Vec::new(),
    };
    v.visit_body(&ch.module.body);
    v.out
}

/// The master a call sets: `builder.master("local")`, `SparkConf().setMaster(..)`,
/// `config("spark.master", ..)` / `set(..)`, `SparkContext("local[2]")`.
fn master_set<'a>(ch: &Checker, c: &'a ast::ExprCall) -> Option<&'a Expr> {
    let args = &c.arguments;
    // `make_conf(master="local[*]")`: a helper that hands it on.
    if let Some(k) = args.find_keyword("master") {
        return Some(&k.value);
    }
    if let Expr::Attribute(a) = &*c.func {
        let value = match a.attr.as_str() {
            "master" | "setMaster" => args.args.first(),
            "config" | "set"
                if args
                    .args
                    .first()
                    .and_then(|k| ch.model.exact_text(k))
                    .is_some_and(|k| k.eq_ignore_ascii_case("spark.master")) =>
            {
                args.args.get(1)
            }
            _ => None,
        };
        if value.is_some() {
            return value;
        }
    }
    let q = ch.model.qualified_name(&c.func)?;
    (q == "pyspark.SparkContext")
        .then(|| args.find_argument_value("master", 0))
        .flatten()
}

/// Whether the file is written to start a session of its own: it sets the master, or
/// brings its own Spark.
pub(crate) fn starts_own_session(ch: &Checker) -> bool {
    let own = ch.state.own_cluster.get_or_init(|| OwnCluster::read(ch));
    own.sets_master || own.own_spark
}

/// Whether the code at `at` runs in an AWS Glue job: what Databricks compute supports says
/// nothing about it, and `GlueContext` needs a `SparkContext`.
fn runs_on_glue(ch: &Checker, at: TextRange) -> bool {
    let own = ch.state.own_cluster.get_or_init(|| OwnCluster::read(ch));
    own.glue.iter().any(|g| g.contains_range(at))
}

/// Whether the pulled rows at `at` go into a model library that runs on one machine.
pub(crate) fn feeds_model(ch: &Checker, at: TextRange) -> bool {
    let own = ch.state.own_cluster.get_or_init(|| OwnCluster::read(ch));
    feeds(ch, at, &own.one_machine)
}

/// How a use of the RDD API at `at` ranks: a note where moving to serverless is not what
/// the code is for. It sets a local master, or the value goes (through names) into a
/// library that only takes RDDs. A context (`context`) that also makes RDDs for other work
/// is a warning, as is everything else.
fn rdd_api_severity(ch: &Checker, at: TextRange, context: bool) -> Severity {
    let own = ch.state.own_cluster.get_or_init(|| OwnCluster::read(ch));
    let library = || feeds(ch, at, &own.rdd_only) && !(context && own.other_rdds);
    if own.local_master || library() {
        Severity::Info
    } else {
        Severity::Warning
    }
}

/// A frame of at most this many rows is an example, not data.
const SAMPLE_ROWS: u64 = 100;

/// How many names [`feeds`] follows.
const FEEDS_NAMES: usize = 32;

/// Whether the value of the expression at `at` reaches one of `sinks`: written there, or
/// held in a name used there, or in a name made from such a name.
fn feeds(ch: &Checker, at: TextRange, sinks: &[TextRange]) -> bool {
    if sinks.is_empty() {
        return false;
    }
    let mut todo = vec![at];
    let mut seen: Vec<usize> = Vec::new();
    while let Some(at) = todo.pop() {
        if sinks.iter().any(|s| s.contains_range(at)) {
            return true;
        }
        for (i, b) in ch.model.bindings().iter().enumerate() {
            if b.value.is_some_and(|v| v.range().contains_range(at))
                && !seen.contains(&i)
                && seen.len() < FEEDS_NAMES
            {
                seen.push(i);
                todo.extend(ch.model.binding_uses(i as u32).map(|u| u.range));
            }
        }
    }
    false
}

fn report_context(ch: &mut Checker, d: crate::Diagnostic, fix: Option<Fix>) {
    if runs_on_glue(ch, d.range) {
        return;
    }
    let severity = rdd_api_severity(ch, d.range, true);
    let mut d = d.with_severity(severity);
    if let Some(f) = fix {
        d = d.with_fix(f);
    }
    ch.report(d);
}

/// Fixes for common `<ctx>.X` uses: `ctx.setLogLevel(..)` statements and
/// `ctx.applicationId`. `session` is the source of the SparkSession expression.
fn context_use_fix(ch: &Checker, session: Option<&str>) -> Option<Fix> {
    let Some(Node::Expr(Expr::Attribute(pa))) = ch.parent() else {
        return None;
    };
    if pa.ctx != ExprContext::Load {
        return None;
    }
    match pa.attr.as_str() {
        // Read-only properties the session answers itself: `SparkContext.version`
        // is the session's `version`, `appName` / `applicationId` are conf reads.
        "version" | "appName" | "applicationId" => {
            let s = session?;
            let (row, text) = match pa.attr.as_str() {
                "version" => (rewrites::SESSION_VERSION, format!("{s}.version")),
                "appName" => (
                    rewrites::SESSION_APP_NAME,
                    format!("{s}.conf.get(\"spark.app.name\")"),
                ),
                _ => (
                    rewrites::SESSION_APP_ID,
                    format!("{s}.conf.get(\"spark.app.id\")"),
                ),
            };
            row.fix(ch, pa.range, text, false)
        }
        "setLogLevel" => {
            let Some(Node::Expr(Expr::Call(c))) = ch.ancestor(1) else {
                return None;
            };
            // The call must be a whole statement.
            match ch.ancestor(2) {
                Some(Node::Stmt(stmt @ Stmt::Expr(se))) if se.value.range() == c.range() => {
                    Some(delete_stmt_fix(ch, stmt))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Exceptions an unavailable context raises: `PySparkNotImplementedError` on Spark
/// Connect / serverless (a `NotImplementedError`, so a `RuntimeError`), a Py4J
/// security error on standard access mode. A handler catching one of these (or a
/// bare `except:`) is a deliberate fallback.
const CONTEXT_ERRORS: &[&str] = &[
    "Exception",
    "BaseException",
    "RuntimeError",
    "NotImplementedError",
    "PySparkException",
    "PySparkNotImplementedError",
    "PySparkRuntimeError",
    "Py4JError",
    "Py4JJavaError",
];
/// The notebook globals are simply undefined where they are unavailable.
const GLOBAL_ERRORS: &[&str] = &[
    "Exception",
    "BaseException",
    "NameError",
    "RuntimeError",
    "NotImplementedError",
    "PySparkException",
    "PySparkNotImplementedError",
];

/// The access is written to fail or to fall back: inside a `try:` whose handler
/// catches the unavailable-context error, or in a block a test expects to raise.
fn context_guarded(ch: &Checker, site: TextRange, errors: &[&str]) -> bool {
    ch.caught_at(site, errors) || ch.run_at(site) == Run::Probe(Probe::Raises)
}

pub fn spark_context_access(ch: &mut Checker, expr: &Expr) {
    match expr {
        Expr::Attribute(a) if a.attr.as_str() == "sparkContext" => {
            if !ch.model.ty_of(&a.value).ty.is_session() {
                return;
            }
            if context_guarded(ch, a.range, CONTEXT_ERRORS) {
                return;
            }
            let session = paren_src(ch, &a.value);
            let fix = context_use_fix(ch, Some(&session));
            let what = describe::call(ch, expr);
            report_context(ch, msg!(DBX001, a.range, what), fix);
        }
        Expr::Name(n) if n.ctx == ExprContext::Load => {
            let name = n.id.as_str();
            if !sparklint_semantic::notebook_global(name)
                .is_some_and(|g| matches!(g.ty, Ty::SparkContext | Ty::SqlContext))
            {
                return;
            }
            if !ch.model.use_site(n).is_some_and(|u| u.reaching.is_empty()) {
                return;
            }
            let t = ch.model.ty_of(expr).ty;
            if !matches!(t, Ty::SparkContext | Ty::SqlContext) {
                return;
            }
            if context_guarded(ch, n.range, GLOBAL_ERRORS) {
                return;
            }
            // `sc` is the notebook session's context: its reads become the session's,
            // spelled by whatever name holds that session here (none: no rewrite).
            let fix = if name == "sc" && ch.is_notebook() {
                let session = ch.fix_text().name_for(Named::Session, n.range);
                context_use_fix(ch, session.as_deref())
            } else {
                None
            };
            report_context(ch, msg!(DBX001_GLOBAL, n.range, name), fix);
        }
        Expr::Call(c) => {
            let Some(q) = ch.model.qualified_name(&c.func) else {
                return;
            };
            let what = match q.as_str() {
                "pyspark.SparkContext" | "pyspark.SparkContext.getOrCreate" => "SparkContext",
                "pyspark.sql.SQLContext" | "pyspark.sql.SQLContext.getOrCreate" => "SQLContext",
                "pyspark.sql.HiveContext" => "HiveContext",
                _ => return,
            };
            if context_guarded(ch, expr.range(), CONTEXT_ERRORS) {
                return;
            }
            report_context(ch, msg!(DBX001, expr.range(), what), None);
        }
        _ => {}
    }
}

// ------------------------------------------------------------------ DBX002

pub fn rdd_access(ch: &mut Checker, a: &ast::ExprAttribute, expr: &Expr) {
    if a.attr.as_str() != "rdd" || a.ctx != ExprContext::Load || !ch.model.is_dataframe(&a.value) {
        return;
    }
    if runs_on_glue(ch, expr.range()) {
        return;
    }
    let base = paren_src(ch, &a.value);
    let mut fix = None;
    if let Some(Node::Expr(Expr::Attribute(pa))) = ch.parent()
        && let Some(Node::Expr(Expr::Call(pc))) = ch.ancestor(1)
        && pc.func.range() == pa.range
    {
        match pa.attr.as_str() {
            // ACT006's edit, with its safety: the frame is written at the site.
            "isEmpty" if has_no_args(pc) => {
                fix = rewrites::rdd_is_empty_fix(ch, expr, pc.range());
            }
            // Same count as the RDD's: the frame's own action, without pickling rows.
            "count" if has_no_args(pc) => {
                let text = format!("{base}.count()");
                fix = rewrites::FRAME_COUNT.fix(ch, pc.range(), text, false);
            }
            "map" | "flatMap" => {
                if let [Expr::Lambda(l)] = pc.arguments.args.as_slice()
                    && pc.arguments.keywords.is_empty()
                    && let Some(params) = &l.parameters
                    && params.len() == 1
                    && let Some(p) = params.iter_non_variadic_params().next()
                    && let Some(Node::Expr(Expr::Attribute(ca))) = ch.ancestor(2)
                    && (ca.attr.as_str() == "collect"
                        || (ca.attr.as_str() == "collectAsMap" && pa.attr.as_str() == "map"))
                    && let Some(Node::Expr(Expr::Call(cc))) = ch.ancestor(3)
                    && cc.func.range() == ca.range
                    && has_no_args(cc)
                {
                    let body = ch.slice(l.body.range());
                    let pname = p.parameter.name.as_str();
                    // `flatMap` flattens what the lambda returns: one more `for`;
                    // `collectAsMap` builds a dict from the (key, value) pairs.
                    let text = if ca.attr.as_str() == "collectAsMap" {
                        let pair = ch.fix_text().at_least(&l.body, OperatorPrecedence::Or);
                        Some(format!("dict({pair} for {pname} in {base}.collect())"))
                    } else if pa.attr.as_str() == "map" {
                        Some(format!("[{body} for {pname} in {base}.collect()]"))
                    } else {
                        fresh_name(body, &[pname], FLAT_NAMES).map(|v| {
                            let iter = ch.fix_text().at_least(&l.body, OperatorPrecedence::Or);
                            format!("[{v} for {pname} in {base}.collect() for {v} in {iter}]")
                        })
                    };
                    if one_line(&[body])
                        && let Some(text) = text
                    {
                        fix = rewrites::FRAME_COLLECT.fix(ch, cc.range(), text, false);
                    }
                }
            }
            _ => {}
        }
    }
    let call = describe::call(ch, expr);
    // A few rows written in the code are a sample, not a job to move.
    let sample = |n: u64| n <= SAMPLE_ROWS;
    let severity = if ch.model.frame_size(&a.value).rows().is_some_and(sample) {
        Severity::Info
    } else {
        rdd_api_severity(ch, expr.range(), false)
    };
    let mut d = msg!(DBX002, expr.range(), call).with_severity(severity);
    if let Some(f) = fix {
        d = d.with_fix(f);
    }
    ch.report(d);
}

/// Names for the flattened value of `flatMap(lambda <pname>: <body>)`'s list
/// comprehension: the first one no word of the lambda uses.
const FLAT_NAMES: &[&str] = &["v", "value", "item", "_v"];

// ------------------------------------------------------------------ DBX003

/// The file-name functions Unity Catalog does not offer, with the `_metadata` field that
/// replaces each.
const FILE_FUNCS: [(&str, &str); 3] = [
    ("input_file_name", "file_path"),
    ("input_file_block_start", "file_block_start"),
    ("input_file_block_length", "file_block_length"),
];

fn file_func_msg(func: &str, field: &str, range: TextRange) -> Diagnostic {
    if func == "input_file_name" {
        msg!(DBX003, range, field = field)
    } else {
        msg!(DBX003_BLOCK, range, func = func, field = field)
    }
}

pub fn input_file_name(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    for (func, field) in FILE_FUNCS {
        if !ch.model.is_spark_function(&c.func, func) {
            continue;
        }
        let mut d = file_func_msg(func, field, expr.range());
        let col = ch
            .fix_text()
            .name_for(Named::Function("pyspark.sql.functions.col"), expr.range());
        if let Some(col) = col {
            let text = format!("{col}(\"_metadata.{field}\")");
            d = d.with_fix(Fix::unsafe_(
                format!("Replace with `{text}`"),
                vec![Edit::replace(expr.range(), text)],
            ));
        }
        ch.report(d);
        return;
    }
    // F.call_function("input_file_name") (Spark 3.5+) calls the SQL function by name.
    if ch.model.is_spark_function(&c.func, "call_function") {
        let name = c
            .arguments
            .find_argument_value("funcName", 0)
            .and_then(|a| ch.model.const_str(a));
        if let Some((func, field)) = name.and_then(|n| {
            FILE_FUNCS
                .into_iter()
                .find(|(f, _)| n.eq_ignore_ascii_case(f))
        }) {
            ch.report(file_func_msg(func, field, expr.range()));
        }
        return;
    }
    // SQL text: spark.sql(...) (the query it runs; an EXPLAIN only plans), F.expr(...),
    // selectExpr(...), filter("...").
    for s in ch.model.sql_sites(expr) {
        let Some(text) = &s.text else { continue };
        for (func, field) in FILE_FUNCS {
            if text.calls(func) {
                ch.report(file_func_msg(func, field, s.range));
            }
        }
    }
}

// ------------------------------------------------------------------ DBX016

/// What a full catalog listing enumerates (the SQL listings are
/// [`sparklint_semantic::SqlText::catalog_listing`]).
type Listed = CatalogListing;

fn exists_api(kind: Listed) -> &'static str {
    match kind {
        Listed::Tables => "spark.catalog.tableExists(\"catalog.schema.table\")",
        Listed::Schemas => "spark.catalog.databaseExists(\"catalog.schema\")",
    }
}

/// Fields of a listing row that hold the listed object's name.
const NAME_FIELDS: &[&str] = &["name", "tableName", "databaseName", "namespace"];

/// Columns of a `SHOW TABLES` / `SHOW SCHEMAS` result that hold a name.
const NAME_COLUMNS: &[&str] = &["tableName", "databaseName", "namespace"];

/// `spark.catalog.listTables(db)` / `listDatabases()` without a pattern, or
/// the rows of `spark.sql("SHOW TABLES [IN db]")` (no pattern), optionally
/// `.select(..)`, pulled to the driver (`.collect()` / `.toLocalIterator()`, see
/// [`sparklint_semantic::pulled`]). Returns the listed kind and the range of the
/// listing call.
fn listing(ch: &Checker, e: &Expr) -> Option<(Listed, TextRange)> {
    if let Some(found) = held_catalog_listing(ch, e) {
        return Some(found);
    }
    // Every listed row pulled to the driver, directly or through `list(..)` /
    // `sorted(..)` and names read only here (rows also used elsewhere are needed).
    ch.model.pulled_rows(e).into_iter().find_map(|p| {
        let pull = p.pull?;
        let way = p.through_names_and_wraps() && ch.model.serves_only_here(&p);
        (way && pull.recv == Ty::DataFrame && matches!(p.holds, Holds::RowList | Holds::RowIter))
            .then(|| show_listing(ch, pull.frame))
            .flatten()
    })
}

/// `spark.catalog.listTables(db)` / `listDatabases()` without a pattern, written out or
/// held in names (every reaching binding and if-expression arm) read only here (a
/// listing also used elsewhere is needed anyway). The range is the first path's call.
fn held_catalog_listing(ch: &Checker, e: &Expr) -> Option<(Listed, TextRange)> {
    let tree = ch.model.chain(e, Walk::DEFAULT, &mut |_| None);
    if !read_once(ch, &tree) {
        return None;
    }
    let mut found: Option<(Listed, TextRange)> = None;
    for p in tree.paths() {
        let kind = catalog_listing(ch, p.root?)?;
        match found {
            Some((k, _)) if k != kind.0 => return None,
            Some(_) => {}
            None => found = Some(kind),
        }
    }
    found
}

/// Every name crossed in `t` is read at exactly one place.
fn read_once(ch: &Checker, t: &Tree) -> bool {
    match &t.end {
        End::Names(_, bs) => bs
            .iter()
            .all(|(b, t)| ch.model.binding_uses(*b).count() == 1 && read_once(ch, t)),
        End::Arms(arms) => arms.iter().all(|t| read_once(ch, t)),
        End::Root(_) | End::Unknown(_) => true,
    }
}

/// One `listTables` / `listDatabases` call without a pattern.
fn catalog_listing(ch: &Checker, e: &Expr) -> Option<(Listed, TextRange)> {
    if let Some(sc) = ch
        .model
        .spark_call_named(e, &["listTables", "listDatabases"])
    {
        if sc.class() != Ty::Catalog {
            return None;
        }
        let (kind, pat_pos) = if sc.method == "listTables" {
            (Listed::Tables, 1)
        } else {
            (Listed::Schemas, 0)
        };
        if sc.arg(pat_pos, "pattern").is_some()
            || sc.call.arguments.args.iter().any(|a| a.is_starred_expr())
            || sc.call.arguments.keywords.iter().any(|k| k.arg.is_none())
        {
            return None;
        }
        return Some((kind, method_range(e)));
    }
    None
}

/// `spark.sql("SHOW TABLES ...")` (no pattern), through `select(..)` calls, names
/// (every reaching binding) and if-expression arms: every path must be the same kind of
/// listing. The range is the first path's `spark.sql` call.
fn show_listing(ch: &Checker, e: &Expr) -> Option<(Listed, TextRange)> {
    let paths = ch
        .model
        .chain(e, Walk::DEFAULT, &mut |e| {
            ch.model
                .spark_call_named(e, &["select"])
                .filter(|sc| sc.is_dataframe())
                .map(|sc| sc.receiver)
        })
        .paths();
    let mut found: Option<(Listed, TextRange)> = None;
    for p in &paths {
        let root = p.root?;
        let sc = ch.model.spark_call_named(root, &["sql"])?;
        if !sc.class().is_session() {
            return None;
        }
        let kind = ch.model.sql_query(sc.call)?.catalog_listing()?;
        match found {
            Some((k, _)) if k != kind => return None,
            Some(_) => {}
            None => found = Some((kind, method_range(root))),
        }
    }
    found
}

/// `t.name`, `t.tableName`, `t["tableName"]`, optionally `.lower()`/`.upper()`/
/// `.strip()`/`.casefold()` on it, where `t` is one of `targets`.
fn is_name_ref(e: &Expr, targets: &[&str]) -> bool {
    match e {
        Expr::Attribute(a) => {
            NAME_FIELDS.contains(&a.attr.as_str())
                && matches!(&*a.value, Expr::Name(n) if targets.contains(&n.id.as_str()))
        }
        Expr::Subscript(s) => {
            matches!(&*s.value, Expr::Name(n) if targets.contains(&n.id.as_str()))
                && str_literal(&s.slice).is_some_and(|k| NAME_FIELDS.contains(&k))
        }
        Expr::Call(c) if has_no_args(c) => match &*c.func {
            Expr::Attribute(a)
                if matches!(a.attr.as_str(), "lower" | "upper" | "strip" | "casefold") =>
            {
                is_name_ref(&a.value, targets)
            }
            _ => false,
        },
        _ => false,
    }
}

/// `e` contains `<name ref> == <something else>` (either order).
fn has_name_equality(e: &Expr, targets: &[&str]) -> bool {
    let mut found = false;
    walk_exprs(e, &mut |x| {
        let Expr::Compare(cmp) = x else { return };
        let Some((l, ast::CmpOp::Eq, r)) = cmp.as_single() else {
            return;
        };
        if is_name_ref(l, targets) != is_name_ref(r, targets) {
            found = true;
        }
    });
    found
}

fn comp_targets(t: &Expr) -> Vec<&str> {
    match t {
        Expr::Name(n) => vec![n.id.as_str()],
        _ => Vec::new(),
    }
}

/// Reports the listing at `range` for a lookup at `at`. A listing held in a name and
/// looked up inside a loop that does not repeat the listing itself (listed once, many
/// lookups) is not reported.
fn report_listing_lookup(ch: &mut Checker, kind: Listed, range: TextRange, at: TextSize) {
    if ch.model.runs_since(at, range.start()).repeats() {
        return;
    }
    let what = match kind {
        Listed::Tables => "table",
        Listed::Schemas => "schema",
    };
    let api = exists_api(kind);
    // The listing call is a comprehension's iterable (evaluated once), so only
    // enclosing loops count.
    let d = if ch.model.runs(range.start()).repeats() {
        msg!(DBX016_LOOP, range, what, api).with_severity(Severity::Warning)
    } else {
        msg!(DBX016, range, what, api)
    };
    ch.report(d);
}

/// The single generator of a comprehension over a full listing, with its kind.
fn comp_over_listing<'e>(
    ch: &Checker,
    gens: &'e [ast::Comprehension],
) -> Option<(&'e ast::Comprehension, Listed, TextRange)> {
    let [g] = gens else { return None };
    let (k, r) = listing(ch, &g.iter)?;
    Some((g, k, r))
}

pub fn list_tables_existence_check(ch: &mut Checker, expr: &Expr) {
    match expr {
        // any(t.name == x for t in spark.catalog.listTables(db)),
        // [t for t in spark.catalog.listTables(db) if t.name == x]
        Expr::ListComp(ast::ExprListComp {
            elt, generators, ..
        })
        | Expr::SetComp(ast::ExprSetComp {
            elt, generators, ..
        })
        | Expr::Generator(ast::ExprGenerator {
            elt, generators, ..
        }) => {
            let Some((g, kind, range)) = comp_over_listing(ch, generators) else {
                return;
            };
            let targets = comp_targets(&g.target);
            if targets.is_empty() {
                return;
            }
            if has_name_equality(elt, &targets)
                || g.ifs.iter().any(|i| has_name_equality(i, &targets))
            {
                report_listing_lookup(ch, kind, range, g.iter.start());
            }
        }
        // x in [t.name for t in spark.catalog.listTables(db)]
        Expr::Compare(cmp) => {
            let Some((_, ast::CmpOp::In | ast::CmpOp::NotIn, rhs)) = cmp.as_single() else {
                return;
            };
            let hit = match rhs {
                Expr::ListComp(ast::ExprListComp {
                    elt, generators, ..
                })
                | Expr::SetComp(ast::ExprSetComp {
                    elt, generators, ..
                })
                | Expr::Generator(ast::ExprGenerator {
                    elt, generators, ..
                }) => comp_over_listing(ch, generators.as_slice()).and_then(|(g, k, r)| {
                    let targets = comp_targets(&g.target);
                    // The comprehension itself already reports an equality lookup.
                    let own = g.ifs.iter().any(|i| has_name_equality(i, &targets))
                        || has_name_equality(elt.as_ref(), &targets);
                    (!own && is_name_ref(elt.as_ref(), &targets)).then_some((k, r, g.iter.start()))
                }),
                _ => listing(ch, rhs).map(|(k, r)| (k, r, rhs.start())),
            };
            if let Some((kind, range, at)) = hit {
                report_listing_lookup(ch, kind, range, at);
            }
        }
        _ => {}
    }
}

/// `for t in spark.catalog.listTables(db): if t.name == x: ...`. The loop body must do
/// nothing but name tests: every statement is an `if` / `elif` / `else` chain whose
/// branches either test a name with `==` or only `continue` / `pass` (skipping
/// temporary views). Any other work per row (an `else` that processes the rest, a
/// statement after the test) means the loop handles every table, not one.
pub fn list_tables_existence_loop(ch: &mut Checker, stmt: &Stmt) {
    let Stmt::For(f) = stmt else { return };
    let Some((kind, range)) = listing(ch, &f.iter) else {
        return;
    };
    let targets = comp_targets(&f.target);
    if targets.is_empty() {
        return;
    }
    let skips = |body: &[Stmt]| {
        body.iter()
            .all(|s| matches!(s, Stmt::Continue(_) | Stmt::Pass(_)))
    };
    let mut hit = false;
    for s in &f.body {
        let Stmt::If(i) = s else { return };
        let clauses = std::iter::once((Some(&*i.test), i.body.as_slice())).chain(
            i.elif_else_clauses
                .iter()
                .map(|c| (c.test.as_ref(), c.body.as_slice())),
        );
        for (test, body) in clauses {
            if test.is_some_and(|t| has_name_equality(t, &targets)) {
                hit = true;
            } else if !skips(body) {
                return;
            }
        }
    }
    if hit {
        report_listing_lookup(ch, kind, range, f.iter.start());
    }
}

/// `spark.sql("SHOW TABLES IN db").filter(col("tableName") == x)` /
/// `.where("tableName = 'x'")`.
pub fn show_tables_filter(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    let Some(sc) = ch.model.spark_call_named(expr, &["filter", "where"]) else {
        return;
    };
    if !sc.is_dataframe() {
        return;
    }
    let Some((kind, listed)) = show_listing(ch, sc.receiver) else {
        return;
    };
    let sites = ch.model.sql_sites(expr);
    let Some(site) = sites.first() else {
        return;
    };
    let Some(cond) = site.arg else {
        return;
    };
    let hit = if let Some(text) = &site.text {
        text.name_equality(NAME_COLUMNS)
    } else {
        // `col("tableName") == x` / `col("tableName").eqNullSafe(x)` anywhere in the
        // condition (through AND / OR / NOT and Column variables).
        ch.model.condition(cond).comparisons().iter().any(|k| {
            matches!(k.op, condition::Op::Eq | condition::Op::NullSafeEq)
                && matches!(k.sides, condition::Sides::Py(l, r)
                    if names_column(ch, l) != names_column(ch, r))
        })
    };
    if hit {
        // Reported on the filter; the loop check asks where the listing ran.
        if ch.model.runs_since(expr.start(), listed.start()).repeats() {
            return;
        }
        report_listing_lookup(ch, kind, method_range(expr), expr.start());
    }
}

/// A side of a Column comparison reads a name column of the listing.
fn names_column(ch: &Checker, e: &Expr) -> bool {
    ColumnRefs::of(ch.model, e)
        .names
        .iter()
        .any(|n| NAME_COLUMNS.iter().any(|f| f.eq_ignore_ascii_case(n)))
}
