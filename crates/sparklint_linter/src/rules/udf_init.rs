//! UDF011 pandas-udf-per-batch-init, UDF012 per-row-external-connection.
//!
//! Both rules look for expensive set-up (model loads, clients, connections) inside a
//! function Spark calls many times on the executors: once per Arrow batch / group
//! (UDF011) or once per row (UDF012). A load that reads the row or the group (a model
//! per store, a file per path) is another one each time and is left alone. Calls of
//! same-file functions and methods are followed ([`MAX_HELPERS`] in a row), except ones
//! decorated with `functools.lru_cache` / `cache`.
//!
//! Set-up that is kept for the next call is left alone too: its value ends up in something
//! that outlives the call (a global, a module-level dict, an attribute of a function, a
//! class or the object a method is bound to), directly or through a local name, and it runs
//! only behind a test (`if _model is None:`). Without a test every call loads it again.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr, Stmt};
use ruff_text_size::{Ranged, TextRange};
use sparklint_semantic::callback::{Makes, Passes, Runs};
use sparklint_semantic::fn_body::Func;
use sparklint_semantic::functions::{Function, Functions};
use sparklint_semantic::{BindingId, BindingKind, Hops, MODULE_SCOPE, ScopeId};

use super::Rule;
use super::helpers::*;
use super::msg::Msg;
use super::udf_target::{Factory, PandasKind, decorated_udf, shown_name, udf_target};
use crate::checker::Checker;
use crate::msg;

/// UDF011/012 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[
    Rule::new("UDF011")
        .stmt(udf011_stmt)
        .call(pandas_udf_call)
        .msgs(&[
            UDF011_SERIES,
            UDF011_GROUPED,
            UDF011_BATCH_LOOP,
            UDF011_PER_GROUP,
        ]),
    Rule::new("UDF012")
        .stmt(udf012_stmt)
        .call(row_sink_call)
        .msgs(&[UDF012, UDF012_LOAD]),
];

const UDF011_SERIES: Msg = Msg::new(
    "UDF011",
    "series-udf",
    "{call} inside pandas UDF {name} runs for every Arrow batch (~10k rows) on every task.",
)
.help("Use the Iterator[pd.Series] -> Iterator[pd.Series] form and load once before the `for batch in it:` loop, or cache the loader at module level (functools.lru_cache).");
const UDF011_GROUPED: Msg = Msg::new(
    "UDF011",
    "grouped-udf",
    "{call} inside grouped pandas UDF {name} runs once per group.",
)
.help("Cache the loader at module level (functools.lru_cache / a global) so each Python worker loads it once.");
const UDF011_BATCH_LOOP: Msg = Msg::new(
    "UDF011",
    "batch-loop",
    "{call} inside the batch loop of {api} function {name} runs once per batch.",
)
.help("Move the load above the `for batch in iterator:` loop so it runs once per partition.");
const UDF011_PER_GROUP: Msg = Msg::new(
    "UDF011",
    "per-group-function",
    "{call} inside {api} function {name} runs once per group.",
)
.help("Cache the loader at module level (functools.lru_cache / a global), or use mapInPandas and load before the batch loop.");
const UDF012: Msg = Msg::new(
    "UDF012",
    "per-record-connection",
    "{call} in {sink} function {name} opens an external connection for every record.",
)
.help("Open the client once per partition (foreachPartition / mapPartitions / mapInPandas, ForeachWriter.open) or reuse a pooled module-level client.");
const UDF012_LOAD: Msg = Msg::new(
    "UDF012",
    "per-record-load",
    "{call} in {sink} function {name} runs again for every record.",
)
.help("Load once per Python worker: in a functools.lru_cache function or a module-level global, or in mapInPandas / an iterator pandas_udf before the batch loop.");

fn udf011_stmt(ch: &mut Checker, stmt: &Stmt) {
    if let Stmt::FunctionDef(f) = stmt {
        pandas_udf_decorator(ch, f);
    }
}

fn udf012_stmt(ch: &mut Checker, stmt: &Stmt) {
    match stmt {
        Stmt::FunctionDef(f) => row_udf_decorator(ch, f),
        Stmt::ClassDef(c) => foreach_writer_classdef(ch, c),
        _ => {}
    }
}

// ------------------------------------------------------------------ API tables

fn db_connect(q: &str) -> bool {
    matches!(
        q,
        "psycopg2.connect"
            | "psycopg.connect"
            | "pyodbc.connect"
            | "pymysql.connect"
            | "mysql.connector.connect"
            | "cx_Oracle.connect"
            | "oracledb.connect"
            | "snowflake.connector.connect"
            | "databricks.sql.connect"
            | "sqlalchemy.create_engine"
            | "pymongo.MongoClient"
            | "redis.Redis"
            | "redis.StrictRedis"
            | "redis.from_url"
    )
}

fn aws_client(q: &str) -> bool {
    matches!(
        q,
        "boto3.client" | "boto3.resource" | "boto3.Session" | "boto3.session.Session"
    )
}

/// Calls that read a model (or a tokenizer, a metric) into memory.
fn model_load(q: &str) -> bool {
    (q.starts_with("mlflow.") && q.ends_with(".load_model"))
        || q.ends_with(".from_pretrained")
        || matches!(
            q,
            "joblib.load"
                | "pickle.load"
                | "cloudpickle.load"
                | "dill.load"
                | "torch.load"
                | "transformers.pipeline"
                | "tensorflow.keras.models.load_model"
                | "keras.models.load_model"
                | "keras.saving.load_model"
                | "sentence_transformers.SentenceTransformer"
                | "onnxruntime.InferenceSession"
                | "evaluate.load"
                | "spacy.load"
        )
}

/// Heavy initialisers for UDF011 (model loads, cloud clients, DB connections).
fn heavy_init(q: &str) -> bool {
    model_load(q) || aws_client(q) || db_connect(q)
}

/// Network clients / connections for UDF012.
fn external_conn(q: &str) -> bool {
    if let Some(m) = q.strip_prefix("requests.") {
        return matches!(
            m,
            "get"
                | "post"
                | "put"
                | "patch"
                | "delete"
                | "head"
                | "request"
                | "Session"
                | "session"
        );
    }
    if let Some(m) = q.strip_prefix("httpx.") {
        return matches!(
            m,
            "get"
                | "post"
                | "put"
                | "patch"
                | "delete"
                | "head"
                | "request"
                | "stream"
                | "Client"
                | "AsyncClient"
        );
    }
    matches!(
        q,
        "urllib.request.urlopen"
            | "urllib3.PoolManager"
            | "socket.socket"
            | "socket.create_connection"
    ) || aws_client(q)
        || db_connect(q)
}

/// What UDF012 looks for in a function that runs per row.
fn row_init(q: &str) -> bool {
    external_conn(q) || model_load(q)
}

// ------------------------------------------------------------------ body scan

/// Where in the body set-up is repeated.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Every statement of the body runs per call.
    Anywhere,
    /// The function receives an iterator of batches: only code inside a loop (or
    /// comprehension) over that parameter repeats.
    InsideLoopOverFirstParam,
}

struct Hit {
    range: TextRange,
    api: String,
    via: Option<String>,
    /// The arguments are computed from the function's own parameters.
    per_input: bool,
    /// The value ends up in something that outlives the call.
    stored: bool,
    /// It runs only behind a test.
    tested: bool,
}

/// Same-file functions followed in a row (`load()` -> `open_model()`).
const MAX_HELPERS: u8 = 2;

struct Scan<'c, 'a> {
    ch: &'c Checker<'a>,
    is_api: fn(&str) -> bool,
    mode: Mode,
    /// Inside the repeated region (always true for `Mode::Anywhere`).
    active: bool,
    /// Helper depth (0 = the target itself).
    depth: u8,
    /// Where the parameters Spark fills are written (not an instance the method is
    /// bound to), the iterator of batches first.
    params: Vec<TextRange>,
    /// The scope of the body.
    scope: ScopeId,
    /// The values the body keeps for the next call.
    kept: Vec<TextRange>,
    /// Behind a test that is no branch: `a or <here>`, `while t:`, `except E:`.
    tested: bool,
    hits: Vec<Hit>,
}

impl<'c, 'a> Scan<'c, 'a> {
    fn new(ch: &'c Checker<'a>, is_api: fn(&str) -> bool, mode: Mode, depth: u8) -> Self {
        Self {
            ch,
            is_api,
            mode,
            active: mode == Mode::Anywhere,
            depth,
            params: Vec::new(),
            scope: MODULE_SCOPE,
            kept: Vec::new(),
            tested: false,
            hits: Vec::new(),
        }
    }

    fn run(mut self, f: &Function) -> Vec<Hit> {
        self.params = f.inputs().map(|p| p.name.range()).collect();
        if self.mode == Mode::InsideLoopOverFirstParam && f.params().next().is_none() {
            return Vec::new();
        }
        match f.func {
            Func::Def(d) => {
                if let Some(first) = d.body.first() {
                    self.scope = self.ch.model.function_scope_at(first.start());
                }
                self.kept = self.kept_values(|v| v.visit_body(&d.body));
                self.visit_body(&d.body);
            }
            Func::Lambda(l) => {
                self.scope = self.ch.model.function_scope_at(l.body.start());
                self.kept = self.kept_values(|v| v.visit_expr(&l.body));
                self.visit_expr(&l.body);
            }
        }
        self.hits
    }

    /// Made by this call: a name of this function, not an instance it is bound to.
    fn local(&self, b: BindingId) -> bool {
        let b = self.ch.model.binding(b);
        self.ch.model.function_scope_of(b.scope) == self.scope
            && (b.kind != BindingKind::Param || self.params.contains(&b.range))
    }

    /// An assignment target that outlives the call.
    fn outlives(&self, t: &Expr) -> bool {
        let model = self.ch.model;
        match t {
            Expr::Name(n) => model.binding_at(n.range).is_some_and(|b| !self.local(b)),
            Expr::Tuple(t) => t.elts.iter().any(|e| self.outlives(e)),
            Expr::List(t) => t.elts.iter().any(|e| self.outlives(e)),
            _ => root_name(t).is_some_and(|n| !model.reaching(n).iter().any(|b| self.local(*b))),
        }
    }

    /// The values the body puts into something that outlives the call, and the values of
    /// the local names those read (`m = load(); _MODEL = m`).
    fn kept_values<'e>(&self, body: impl FnOnce(&mut Stores<'_, 'e>)) -> Vec<TextRange> {
        let mut stores = Stores {
            outlives: &|t| self.outlives(t),
            values: Vec::new(),
        };
        body(&mut stores);
        let model = self.ch.model;
        let mut values: Vec<&Expr> = stores.values;
        let mut kept: Vec<TextRange> = Vec::new();
        while let Some(v) = values.pop() {
            if kept.contains(&v.range()) {
                continue;
            }
            kept.push(v.range());
            walk_exprs(v, &mut |e| {
                if let Expr::Name(n) = e {
                    let local = model.reaching(n).iter().filter(|b| self.local(**b));
                    values.extend(local.filter_map(|b| model.held_value(*b)));
                }
            });
        }
        kept
    }

    fn over_loop_param(&self, iter: &Expr) -> bool {
        self.reads(iter, &self.params[..1])
    }

    /// Whether `e` is computed from one of the parameters written at `params`.
    fn reads(&self, e: &Expr, params: &[TextRange]) -> bool {
        let model = self.ch.model;
        let mut read = model.depends_on(e).params.into_iter();
        read.any(|b| params.contains(&model.binding(b).range))
    }

    fn call_per_input(&self, c: &ast::ExprCall) -> bool {
        let mut args = c.arguments.iter_source_order();
        args.any(|a| self.reads(a.value(), &self.params))
    }

    fn behind_test(&mut self, visit: impl FnOnce(&mut Self)) {
        let before = std::mem::replace(&mut self.tested, true);
        visit(self);
        self.tested = before;
    }

    /// Note the set-up at `c`, unless it is kept for the next call.
    fn hit(&mut self, c: &ast::ExprCall, mut h: Hit) {
        let branches = self.ch.model.branches().iter();
        let body = self.ch.model.scope(self.scope).range;
        h.stored |= self.kept.iter().any(|k| k.contains_range(c.range()));
        h.tested |= self.tested
            || (branches.filter(|b| body.contains_range(b.range)))
                .any(|b| b.arm_at(c.start()).is_some());
        if !(h.stored && h.tested) {
            self.hits.push(h);
        }
    }

    fn check_call(&mut self, c: &ast::ExprCall) {
        if !self.active {
            return;
        }
        let ch = self.ch;
        if let Some(q) = ch.model.qualified_name(&c.func) {
            if (self.is_api)(&q) {
                let hit = Hit {
                    range: c.range(),
                    api: q,
                    via: None,
                    per_input: self.call_per_input(c),
                    stored: false,
                    tested: false,
                };
                self.hit(c, hit);
            }
            return;
        }
        // Into same-file helpers that are not memoised.
        if self.depth == MAX_HELPERS {
            return;
        }
        let name = match &*c.func {
            Expr::Name(n) => n.id.as_str(),
            Expr::Attribute(a) => a.attr.as_str(),
            _ => return,
        };
        let called = ch.model.functions_of(&c.func, Hops::ONE);
        let Some(helper) = called.single() else {
            return;
        };
        if helper.def().is_none_or(|f| is_memoised(ch, f)) {
            return;
        }
        let inner = Scan::new(ch, self.is_api, Mode::Anywhere, self.depth + 1).run(helper);
        if let Some(h) = inner.into_iter().next() {
            let hit = Hit {
                range: c.range(),
                via: Some(name.to_string()),
                per_input: h.per_input && self.call_per_input(c),
                ..h
            };
            self.hit(c, hit);
        }
    }
}

/// The values a body puts into something that outlives the call.
struct Stores<'s, 'e> {
    outlives: &'s dyn Fn(&Expr) -> bool,
    values: Vec<&'e Expr>,
}

impl<'e> Visitor<'e> for Stores<'_, 'e> {
    fn visit_stmt(&mut self, s: &'e Stmt) {
        match s {
            Stmt::FunctionDef(_) | Stmt::ClassDef(_) => return,
            Stmt::Assign(a) if a.targets.iter().any(self.outlives) => self.values.push(&a.value),
            Stmt::AnnAssign(a) if (self.outlives)(&a.target) => {
                self.values.extend(a.value.as_deref())
            }
            _ => {}
        }
        visitor::walk_stmt(self, s);
    }

    fn visit_expr(&mut self, e: &'e Expr) {
        if let Expr::Call(c) = e
            && matches!(&*c.func, Expr::Attribute(a)
                if a.attr.as_str() == "setdefault" && (self.outlives)(&c.func))
        {
            self.values.extend(&c.arguments.args);
        }
        visitor::walk_expr(self, e);
    }
}

impl<'b> Visitor<'b> for Scan<'_, '_> {
    fn visit_stmt(&mut self, s: &'b Stmt) {
        match s {
            Stmt::FunctionDef(_) | Stmt::ClassDef(_) => {}
            Stmt::For(f) if !self.active && self.over_loop_param(&f.iter) => {
                self.visit_expr(&f.iter);
                self.active = true;
                self.visit_body(&f.body);
                self.active = false;
                self.visit_body(&f.orelse);
            }
            Stmt::While(_) => self.behind_test(|v| visitor::walk_stmt(v, s)),
            _ => visitor::walk_stmt(self, s),
        }
    }

    fn visit_except_handler(&mut self, h: &'b ast::ExceptHandler) {
        self.behind_test(|v| visitor::walk_except_handler(v, h));
    }

    fn visit_expr(&mut self, e: &'b Expr) {
        match e {
            Expr::Call(c) => {
                self.check_call(c);
                visitor::walk_expr(self, e);
            }
            // `_CACHE.get("m") or _CACHE.setdefault("m", load())`
            Expr::BoolOp(b) => {
                self.visit_expr(&b.values[0]);
                self.behind_test(|v| b.values[1..].iter().for_each(|e| v.visit_expr(e)));
            }
            Expr::Generator(ast::ExprGenerator {
                elt, generators, ..
            })
            | Expr::ListComp(ast::ExprListComp {
                elt, generators, ..
            })
            | Expr::SetComp(ast::ExprSetComp {
                elt, generators, ..
            }) if !self.active && generators.iter().any(|g| self.over_loop_param(&g.iter)) => {
                for g in generators {
                    self.visit_expr(&g.iter);
                }
                self.active = true;
                for g in generators {
                    for i in &g.ifs {
                        self.visit_expr(i);
                    }
                }
                self.visit_expr(elt);
                self.active = false;
            }
            _ => visitor::walk_expr(self, e),
        }
    }
}

fn is_memoised(ch: &Checker, f: &ast::StmtFunctionDef) -> bool {
    f.decorator_list.iter().any(|d| {
        let callee = match &d.expression {
            Expr::Call(c) => &*c.func,
            other => other,
        };
        matches!(
            ch.model.qualified_name(callee).as_deref(),
            Some("functools.lru_cache" | "functools.cache" | "functools.cached_property")
        )
    })
}

fn scan(ch: &Checker, f: &Function, is_api: fn(&str) -> bool, mode: Mode) -> Vec<Hit> {
    Scan::new(ch, is_api, mode, 0).run(f)
}

fn hit_text(h: &Hit) -> String {
    match &h.via {
        Some(helper) => format!("{helper}() (which calls {}())", h.api),
        None => format!("{}()", h.api),
    }
}

// ------------------------------------------------------------------ UDF011

#[derive(Clone, Copy)]
enum Kind {
    SeriesUdf,
    IterLoop(&'static str),
    PerGroup(&'static str),
    /// A grouped-aggregate (Series -> scalar) or legacy GROUPED_MAP / GROUPED_AGG pandas UDF.
    GroupedUdf,
}

fn report_udf011(ch: &mut Checker, hits: Vec<Hit>, kind: Kind, name: &str) {
    for h in hits {
        // one model per group: each group has to load its own
        if h.per_input && matches!(kind, Kind::PerGroup(_) | Kind::GroupedUdf) {
            continue;
        }
        if !ch.state.udf_init_seen.insert((h.range, "UDF011")) {
            continue;
        }
        let call = hit_text(&h);
        let d = match kind {
            Kind::SeriesUdf => msg!(UDF011_SERIES, h.range, call, name),
            Kind::IterLoop(api) => msg!(UDF011_BATCH_LOOP, h.range, call, api, name),
            Kind::PerGroup(api) => msg!(UDF011_PER_GROUP, h.range, call, api, name),
            Kind::GroupedUdf => msg!(UDF011_GROUPED, h.range, call, name),
        };
        ch.report(d);
    }
}

/// `@pandas_udf(...)` on a def.
pub fn pandas_udf_decorator(ch: &mut Checker, f: &ast::StmtFunctionDef) {
    let Some(t) = decorated_udf(ch, f, Factory::PandasUdf) else {
        return;
    };
    let func = Function::from(Func::Def(f));
    let kind = t.pandas_kind(ch, Some(&func));
    pandas_udf_fn(ch, &func, kind, f.name.as_str());
}

/// `f` is a def under `@pandas_udf(..)`.
fn is_pandas_udf(ch: &Checker, f: &Function) -> bool {
    f.def()
        .is_some_and(|f| decorated_udf(ch, f, Factory::PandasUdf).is_some())
}

/// A function a pandas UDF of `kind` runs (scalar when unknown).
fn pandas_udf_fn(ch: &mut Checker, func: &Function, kind: Option<PandasKind>, name: &str) {
    let (mode, kind) = match kind {
        Some(PandasKind::ScalarIter) => (
            Mode::InsideLoopOverFirstParam,
            Kind::IterLoop("iterator pandas_udf"),
        ),
        Some(k) if k.per_group() => (Mode::Anywhere, Kind::GroupedUdf),
        _ => (Mode::Anywhere, Kind::SeriesUdf),
    };
    let hits = scan(ch, func, heavy_init, mode);
    report_udf011(ch, hits, kind, name);
}

/// `pandas_udf(fn, ...)`, `df.mapInPandas(fn, ...)`, `grouped.applyInPandas(fn, ...)`.
pub fn pandas_udf_call(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    if let Some(ut) = udf_target(ch, expr)
        && ut.factory == Factory::PandasUdf
    {
        let Some(arg) = ut.arg else {
            return;
        };
        // every function the argument may be (each binding of a name)
        for f in &ut.resolved.known {
            if is_pandas_udf(ch, f) {
                continue; // reported by the decorator path
            }
            let kind = ut.pandas_kind(ch, Some(f));
            let name = shown_name(Some(arg), f);
            pandas_udf_fn(ch, f, kind, &name);
        }
        return;
    }
    // `df.mapInPandas(fn, ...)` / `grouped.applyInPandas(fn, ...)`: how Spark calls the
    // function comes from its callback row.
    let Some(site) = ch.model.callback(expr) else {
        return;
    };
    let row = site.row;
    let (mode, kind) = match (row.runs, row.passes, row.makes) {
        (Runs::PerPartition, Passes::Batches, Makes::Call) => {
            (Mode::InsideLoopOverFirstParam, Kind::IterLoop(row.shown))
        }
        (Runs::PerGroup, _, Makes::Call) => (Mode::Anywhere, Kind::PerGroup(row.shown)),
        _ => return,
    };
    let Some(arg) = site.func else {
        return;
    };
    for f in ch.model.functions_of(arg, Hops::ONE).known {
        let hits = scan(ch, &f, heavy_init, mode);
        let name = shown_name(Some(arg), &f);
        report_udf011(ch, hits, kind, &name);
    }
}

// ------------------------------------------------------------------ UDF012

fn report_udf012(ch: &mut Checker, hits: Vec<Hit>, sink: &str, name: &str) {
    for h in hits {
        let load = !external_conn(&h.api);
        // a file per row is data, not a model loaded again
        if load && h.per_input {
            continue;
        }
        if !ch.state.udf_init_seen.insert((h.range, "UDF012")) {
            continue;
        }
        let call = hit_text(&h);
        ch.report(if load {
            msg!(UDF012_LOAD, h.range, call, sink, name)
        } else {
            msg!(UDF012, h.range, call, sink, name)
        });
    }
}

/// A decorator this file neither imports nor defines (its import is in another
/// notebook): the name may hold a pandas UDF, which works on batches.
fn unknown_decorator(ch: &Checker, f: &ast::StmtFunctionDef) -> bool {
    f.decorator_list
        .iter()
        .filter_map(|d| root_name(&d.expression))
        .any(|n| ch.model.reaching(n).is_empty())
}

/// Every function `arg` may be, scanned per row.
fn row_target(ch: &mut Checker, arg: &Expr, fns: Functions, sink: &str) {
    for f in &fns.known {
        // a pandas UDF works on batches (UDF011)
        if is_pandas_udf(ch, f)
            || f.decorated() && f.def().is_some_and(|f| unknown_decorator(ch, f))
        {
            continue;
        }
        let hits = scan(ch, f, row_init, Mode::Anywhere);
        let name = shown_name(Some(arg), f);
        report_udf012(ch, hits, sink, &name);
    }
}

/// `@udf` / `@udf(...)` on a def.
pub fn row_udf_decorator(ch: &mut Checker, f: &ast::StmtFunctionDef) {
    if decorated_udf(ch, f, Factory::Udf).is_none() {
        return;
    }
    let hits = scan(ch, &Func::Def(f).into(), row_init, Mode::Anywhere);
    let name = f.name.as_str().to_string();
    report_udf012(ch, hits, "udf", &name);
}

/// A class used as a streaming foreach writer: its `process` runs per row.
fn foreach_writer_class(ch: &mut Checker, class: &ast::StmtClassDef) {
    let Some(process) = class.body.iter().find_map(|s| match s {
        Stmt::FunctionDef(f) if f.name.as_str() == "process" => Some(f),
        _ => None,
    }) else {
        return;
    };
    let process = Function::from(Func::Def(process)).bound();
    let hits = scan(ch, &process, row_init, Mode::Anywhere);
    let name = format!("{}.process", class.name.as_str());
    report_udf012(ch, hits, "ForeachWriter", &name);
}

fn has_method(class: &ast::StmtClassDef, name: &str) -> bool {
    class
        .body
        .iter()
        .any(|s| matches!(s, Stmt::FunctionDef(f) if f.name.as_str() == name))
}

/// A class with `open`, `process` and `close` (the ForeachWriter protocol).
pub fn foreach_writer_classdef(ch: &mut Checker, class: &ast::StmtClassDef) {
    if has_method(class, "open") && has_method(class, "process") && has_method(class, "close") {
        foreach_writer_class(ch, class);
    }
}

fn find_class(body: &[Stmt], start: ruff_text_size::TextSize) -> Option<&ast::StmtClassDef> {
    for s in body {
        match s {
            Stmt::ClassDef(c) if c.name.range.start() == start => return Some(c),
            Stmt::ClassDef(c) => {
                if let Some(x) = find_class(&c.body, start) {
                    return Some(x);
                }
            }
            Stmt::FunctionDef(f) => {
                if let Some(x) = find_class(&f.body, start) {
                    return Some(x);
                }
            }
            Stmt::If(i) => {
                if let Some(x) = find_class(&i.body, start) {
                    return Some(x);
                }
                for e in &i.elif_else_clauses {
                    if let Some(x) = find_class(&e.body, start) {
                        return Some(x);
                    }
                }
            }
            Stmt::Try(t) => {
                if let Some(x) = find_class(&t.body, start) {
                    return Some(x);
                }
            }
            _ => {}
        }
    }
    None
}

/// The class of `Writer()` or of a name bound to `Writer()`.
fn writer_class<'a>(ch: &Checker<'a>, arg: &Expr) -> Option<&'a ast::StmtClassDef> {
    let Expr::Call(call) = ch.model.value_of(arg, Hops::DEFAULT) else {
        return None;
    };
    let Expr::Name(cls) = &*call.func else {
        return None;
    };
    let b = ch.model.single_binding(cls)?;
    find_class(&ch.module.body, ch.model.binding(b).range.start())
}

/// `udf(fn)`, `spark.udf.register("n", fn)`, `df.foreach(fn)`, `rdd.map(fn)`,
/// `df.writeStream.foreach(fn_or_writer)`.
pub fn row_sink_call(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    if let Some(t) = udf_target(ch, expr) {
        // `udf(fn)` / `spark.udf.register("n", fn)` (a pandas UDF works on batches: UDF011)
        if t.factory == Factory::Udf
            && let Some(arg) = t.arg
        {
            row_target(ch, arg, t.resolved, "udf");
        }
        return;
    }
    // `df.foreach(fn)`, `rdd.map(fn)`, `writeStream.foreach(fn_or_writer)`: a callback row
    // that runs the function per row.
    let Some(site) = ch.model.callback(expr) else {
        return;
    };
    let row = site.row;
    if row.runs != Runs::PerRow || row.makes != Makes::Call {
        return;
    }
    let Some(arg) = site.func else {
        return;
    };
    if row.object.is_some()
        && let Some(class) = writer_class(ch, arg)
    {
        foreach_writer_class(ch, class);
    } else {
        let fns = ch.model.functions_of(arg, Hops::ONE);
        row_target(ch, arg, fns, row.shown);
    }
}
