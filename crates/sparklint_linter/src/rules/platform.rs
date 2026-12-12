//! DBX — platform compatibility: DBX001 spark-context-access, DBX002 rdd-access,
//! DBX003 input-file-name, DBX016 list-tables-existence-check.

use ruff_python_ast::{self as ast, Expr, ExprContext, OperatorPrecedence, Stmt};
use ruff_text_size::{Ranged, TextRange, TextSize};
use sparklint_semantic::chain::{End, Tree, Walk};
use sparklint_semantic::columns::ColumnRefs;
use sparklint_semantic::pulled::Holds;
use sparklint_semantic::{CatalogListing, Ty, condition, str_literal};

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

const DBX001_HELP: &str = "Use SparkSession APIs: spark.createDataFrame(rows) for parallelize, spark.conf.get(k) for getConf, F.broadcast(df) for broadcast joins.";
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

fn report_context(ch: &mut Checker, d: crate::Diagnostic, fix: Option<Fix>) {
    let mut d = d;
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
    let mut d = msg!(DBX002, expr.range(), call);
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
