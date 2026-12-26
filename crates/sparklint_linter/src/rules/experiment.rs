//! "Does this file measure Spark, or run a job?": the one reading of benchmark and lab
//! code ([`Experiment`]). What it does on purpose (a setting switched off, a table read
//! once per run, a count nobody reads) is a mistake in a job.
//!
//! Only what the code does counts, never the name of a file, folder or table. Two
//! questions:
//!
//! - [`Experiment::compares_runs`]: the file is there to compare runs or query plans. It
//!   writes to Spark's benchmark sink (`format("noop")`) at least as often as it stores
//!   anything, and not to fill a cache of what it stores; or it stores nothing and prints
//!   two or more plans, or tries several values of a setting and times two runs. One plan,
//!   a job that logs how long its steps took, or a setting tuned per step of a job is no
//!   comparison. Code in a function nothing in the file uses shows nothing: a helper
//!   module does not say what its callers are for.
//! - [`Experiment::only_timed`]: the clock is read right before and right after a call
//!   (`t = time.time()` .. `time.time() - t`, or a function under a decorator of this
//!   file that does so and hands no result on), with nothing stored in between, also not by
//!   a function of this file: the call runs for its time. Not when the frame is stored
//!   further down: then the job computes it twice to know how long once took.
//!
//! "Stores" is also what a file does when it hands its frame or rows to code not seen here
//! (`save(df)` of another module, `model.fit(df)`, `rows = df.collect()`, `return df` from
//! a function nothing here calls, `dbutils.notebook.run(..)`): a job whose write sits in a
//! helper looks like a lab otherwise.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr, Operator, Stmt};
use ruff_text_size::{Ranged, TextRange, TextSize};
use rustc_hash::{FxHashMap, FxHashSet};
use sparklint_semantic::call_run::WriteHow;
use sparklint_semantic::fn_body::{Func, Value as Returned};
use sparklint_semantic::reader::{Chain, SinkKind};
use sparklint_semantic::{BindingId, BindingKind, Ty};

use super::settings::{SettingId, timeline};
use crate::checker::Checker;

/// Calls that read the clock.
const CLOCKS: &[&str] = &[
    "time.time",
    "time.time_ns",
    "time.perf_counter",
    "time.perf_counter_ns",
    "time.monotonic",
    "time.monotonic_ns",
    "time.process_time",
    "timeit.default_timer",
    "datetime.datetime.now",
    "datetime.datetime.utcnow",
];

/// Functions that only look at what they are given.
const LOOKS: &[&str] = &[
    "print",
    "display",
    "displayHTML",
    "len",
    "type",
    "isinstance",
    "hasattr",
    "getattr",
    "id",
    "str",
    "repr",
    "bool",
];

/// Methods that keep a value in this file (containers), write a log line, or give back a
/// new frame (`model.transform(df)`).
const KEEPS: &[&str] = &[
    "append",
    "extend",
    "insert",
    "add",
    "setdefault",
    "update",
    "format",
    "debug",
    "info",
    "warning",
    "error",
    "transform",
];

/// The names an expression reads frames from.
type Names = FxHashSet<BindingId>;

/// See the module docs.
#[derive(Debug, Default)]
pub(crate) struct Experiment {
    compares: bool,
    /// Where a setting the file tries several values of is set: a new run starts.
    run_starts: Vec<TextSize>,
    /// Code between two readings of the clock.
    timed: Vec<TextRange>,
    /// Where something is stored (tables, files, streams, Delta operations) or handed to
    /// code not seen here.
    stored: Vec<TextRange>,
    /// The names behind what each of [`Self::stored`] stores, and behind every frame a
    /// function returns.
    stored_names: Vec<(TextSize, Names)>,
}

impl Experiment {
    pub(crate) fn read(ch: &Checker) -> Self {
        let mut seen = Seen::default();
        seen.visit_body(&ch.module.body);
        let mut v = Reader {
            ch,
            out: Experiment::default(),
            seen,
            idle: 0,
            looked_at: Vec::new(),
            benchmarks: Vec::new(),
            views: Vec::new(),
            plans: 0,
            timings: 0,
            decorated: Vec::new(),
            calls: Vec::new(),
        };
        v.visit_body(&ch.module.body);
        let (plans, timings) = (v.plans, v.timings);
        let mut benchmarks = std::mem::take(&mut v.benchmarks);
        let views = std::mem::take(&mut v.views);
        let decorated = std::mem::take(&mut v.decorated);
        let calls = std::mem::take(&mut v.calls);
        let mut out = v.out;
        for f in decorated {
            if out.times_its_function(ch, f) {
                out.timed.extend(body_range(&f.body));
            }
        }
        out.run_starts = tried_values(ch);
        let stores = out.stored.len();
        // `df.cache()`, a `noop` write that fills it, `df.write.saveAsTable(..)`: a job.
        // So may be one of a frame the function was given.
        let given = |b: &Names| {
            (b.iter()).any(|b| ch.model.binding(*b).kind == BindingKind::Param) && stores > 0
        };
        benchmarks.retain(|b| {
            !given(b) && (out.stored_names.iter()).all(|(_, names)| names.is_disjoint(b))
        });
        out.compares = (!benchmarks.is_empty() && benchmarks.len() >= stores)
            || (stores == 0 && (plans >= 2 || (!out.run_starts.is_empty() && timings >= 2)));
        // A call of a function of this file that stores something stores it.
        let mut left = calls;
        loop {
            let (storing, rest): (Vec<_>, Vec<_>) = (left.into_iter())
                .partition(|(_, body, _)| out.stored.iter().any(|s| body.contains_range(*s)));
            if storing.is_empty() {
                break;
            }
            for (call, _, names) in storing {
                out.stored.push(call);
                out.stored_names.push((call.start(), names));
            }
            left = rest;
        }
        if !out.stored.is_empty() {
            out.stored_names.extend(views);
        }
        out
    }

    /// The file compares runs or query plans.
    pub(crate) fn compares_runs(&self) -> bool {
        self.compares
    }

    /// Where the file sets one of several values of a setting for its next run (empty
    /// for a file that compares nothing).
    #[allow(dead_code)] // not every build reads it
    pub(crate) fn run_starts(&self) -> &[TextSize] {
        if self.compares { &self.run_starts } else { &[] }
    }

    /// The action `e` runs only for the time it takes.
    pub(crate) fn only_timed(&self, ch: &Checker, e: &Expr) -> bool {
        let at = e.range();
        let timed = (self.timed.iter())
            .filter(|t| t.contains_range(at))
            .any(|t| !self.stored.iter().any(|s| t.contains_range(*s)));
        timed && {
            let mut read = NamesOf::new(ch, 0);
            read.visit_expr(e);
            // Whose frame it is, only the caller or another method knows.
            let given = read.on_object
                || (read.found.iter()).any(|b| ch.model.binding(*b).kind == BindingKind::Param);
            !(given && !self.stored.is_empty())
                && !(self.stored_names.iter())
                    .any(|(s, names)| *s > at.end() && !names.is_disjoint(&read.found))
        }
    }

    /// `f` hands no value on, and a decorator of this file reads the clock before and
    /// after the call of the function it is given.
    fn times_its_function(&self, ch: &Checker, f: &ast::StmtFunctionDef) -> bool {
        let gives = |f| {
            (ch.model.fn_body(Func::Def(f)).returns.iter())
                .any(|r| matches!(r.value, Returned::Expr(_)))
        };
        let timer = |d: &ast::Decorator| {
            let Expr::Name(n) = &d.expression else {
                return false;
            };
            let Some(def) = (ch.model.single_binding(n))
                .and_then(|b| ch.fn_defs.get(&ch.model.binding(b).range.start()))
            else {
                return false;
            };
            let Some(given) = def.parameters.iter_non_variadic_params().next() else {
                return false;
            };
            let mut calls = CallsOf {
                name: given.name().as_str(),
                at: Vec::new(),
            };
            calls.visit_body(&def.body);
            (calls.at.iter()).any(|c| self.timed.iter().any(|t| t.contains_range(*c)))
        };
        !gives(f) && f.decorator_list.iter().any(timer)
    }
}

/// The frames an expression reads by name, and with `depth` the ones those are made of.
struct NamesOf<'c, 'a> {
    ch: &'c Checker<'a>,
    depth: u8,
    found: Names,
    /// It reads a frame kept on an object (`self.df`).
    on_object: bool,
}

impl<'c, 'a> NamesOf<'c, 'a> {
    /// How many assignments back a stored frame is followed.
    const STEPS: u8 = 8;

    fn new(ch: &'c Checker<'a>, depth: u8) -> Self {
        NamesOf {
            ch,
            depth,
            found: Names::default(),
            on_object: false,
        }
    }

    /// The names behind `e`, [`Self::STEPS`] back.
    fn behind(ch: &'c Checker<'a>, e: &Expr) -> Names {
        let mut names = NamesOf::new(ch, Self::STEPS);
        names.visit_expr(e);
        names.found
    }
}

impl<'b> Visitor<'b> for NamesOf<'_, '_> {
    fn visit_expr(&mut self, e: &'b Expr) {
        self.on_object |= matches!(e, Expr::Attribute(a) if a.value.is_name_expr())
            && self.ch.model.ty_of(e).ty == Ty::DataFrame;
        if let Expr::Name(n) = e
            && self.ch.model.ty_of(e).ty == Ty::DataFrame
        {
            for b in self.ch.model.reaching(n) {
                if self.found.insert(*b)
                    && self.depth > 0
                    && let Some(value) = self.ch.model.binding(*b).value
                {
                    self.depth -= 1;
                    NamesOf::visit_expr(self, value);
                    self.depth += 1;
                }
            }
        }
        visitor::walk_expr(self, e);
    }
}

/// The calls of the name `name`.
struct CallsOf<'n> {
    name: &'n str,
    at: Vec<TextRange>,
}

impl<'b> Visitor<'b> for CallsOf<'_> {
    fn visit_expr(&mut self, e: &'b Expr) {
        if let Expr::Call(c) = e
            && matches!(&*c.func, Expr::Name(n) if n.id.as_str() == self.name)
        {
            self.at.push(c.range());
        }
        visitor::walk_expr(self, e);
    }
}

fn body_range(body: &[Stmt]) -> Option<TextRange> {
    Some(TextRange::new(body.first()?.start(), body.last()?.end()))
}

/// The writes of every session setting the running session gets two or more different
/// constant values of, one way through the file: settings that tune or switch Spark (the
/// catalogue's meanings), not a time zone or a name.
fn tried_values(ch: &Checker) -> Vec<TextSize> {
    let mut by: FxHashMap<&SettingId, Vec<(TextSize, &str)>> = FxHashMap::default();
    for e in timeline(ch).entries() {
        if let (SettingId::Session(_), true, true, Some(value)) = (
            &e.setting,
            e.write.via.is_runtime(),
            e.counts(),
            e.write.value.as_deref(),
        ) {
            let at = e.write.at.start();
            by.entry(&e.setting).or_default().push((at, value));
        }
    }
    let mut out: Vec<TextSize> = by
        .into_values()
        .filter(|w| {
            w.iter().any(|(a, x)| {
                (w.iter()).any(|(b, y)| {
                    !x.eq_ignore_ascii_case(y) && !ch.model.mutually_exclusive(*a, *b)
                })
            })
        })
        .flatten()
        .map(|(at, _)| at)
        .collect();
    out.sort_unstable();
    out
}

/// The functions of the file and every name and attribute it reads.
#[derive(Default)]
struct Seen<'b> {
    defs: FxHashMap<&'b str, Vec<&'b ast::StmtFunctionDef>>,
    read: FxHashSet<&'b str>,
}

impl<'b> Visitor<'b> for Seen<'b> {
    fn visit_stmt(&mut self, s: &'b Stmt) {
        if let Stmt::FunctionDef(f) = s {
            self.defs.entry(f.name.as_str()).or_default().push(f);
        }
        visitor::walk_stmt(self, s);
    }

    fn visit_expr(&mut self, e: &'b Expr) {
        match e {
            Expr::Name(n) => _ = self.read.insert(n.id.as_str()),
            Expr::Attribute(a) => _ = self.read.insert(a.attr.as_str()),
            _ => {}
        }
        visitor::walk_expr(self, e);
    }
}

struct Reader<'c, 'a, 'b> {
    ch: &'c Checker<'a>,
    out: Experiment,
    seen: Seen<'b>,
    /// How many functions around the current code nothing in the file uses.
    idle: usize,
    /// Values thrown away, or given to a function that only looks at them ([`LOOKS`]).
    looked_at: Vec<TextRange>,
    /// The names behind each write to the benchmark sink.
    benchmarks: Vec<Names>,
    /// Frames registered as a temp view.
    views: Vec<(TextSize, Names)>,
    plans: usize,
    timings: usize,
    decorated: Vec<&'b ast::StmtFunctionDef>,
    /// Calls of functions of this file, the function's body and the names behind its
    /// arguments.
    calls: Vec<(TextRange, TextRange, Names)>,
}

impl<'b> Reader<'_, '_, 'b> {
    fn call(&mut self, c: &ast::ExprCall, e: &Expr) {
        let model = self.ch.model;
        if let Some(w) = model.write_site(e) {
            let sink = match (&w.how, &w.typed) {
                (WriteHow::Frame(_), Some(sc)) => {
                    Chain::read(model, sc).map_or(SinkKind::Stored, |c| c.sink_kind())
                }
                _ => SinkKind::Stored,
            };
            match sink {
                SinkKind::Stored => self.stores(e),
                SinkKind::Benchmark if self.idle == 0 => {
                    let mut names = NamesOf::new(self.ch, 0);
                    names.visit_expr(e);
                    self.benchmarks.push(names.found);
                }
                SinkKind::Benchmark | SinkKind::Debug => {}
            }
        } else if self.hands_on(c, e) {
            self.stores(e);
        }
        if let Some(f) = self.function_here(c, e) {
            let names = NamesOf::behind(self.ch, e);
            self.calls.push((c.range(), f.range(), names));
        }
        if let Some(sc) = model.spark_call_named(e, &["createOrReplaceTempView", "createTempView"])
        {
            let names = NamesOf::behind(self.ch, sc.receiver);
            self.views.push((c.start(), names));
        }
        let plan = model
            .spark_call_named(e, &["explain"])
            .is_some_and(|sc| sc.class() == Ty::DataFrame)
            || (model.spark_call_named(e, &["sql"]))
                .and_then(|sc| model.sql_statement(sc.call))
                .is_some_and(|q| q.explain());
        self.plans += usize::from(plan && self.idle == 0);
    }

    fn stores(&mut self, e: &Expr) {
        self.out.stored.push(e.range());
        let names = NamesOf::behind(self.ch, e);
        self.out.stored_names.push((e.start(), names));
    }

    /// The function of this file the call runs: by its name, or the one method called so.
    fn function_here(&self, c: &ast::ExprCall, e: &Expr) -> Option<&'b ast::StmtFunctionDef> {
        let name = match &*c.func {
            Expr::Name(n) => n.id.as_str(),
            Expr::Attribute(a) if self.ch.model.spark_call(e).is_none() => a.attr.as_str(),
            _ => return None,
        };
        match self.seen.defs.get(name)?.as_slice() {
            [f] => Some(f),
            _ => None,
        }
    }

    fn is_frame(&self, e: &Expr) -> bool {
        match e {
            Expr::List(l) => l.elts.iter().any(|x| self.is_frame(x)),
            Expr::Tuple(t) => t.elts.iter().any(|x| self.is_frame(x)),
            Expr::Dict(d) => d.items.iter().any(|x| self.is_frame(&x.value)),
            Expr::Starred(s) => self.is_frame(&s.value),
            _ => matches!(self.ch.model.ty_of(e).ty, Ty::DataFrame | Ty::Rdd),
        }
    }

    /// The call hands a frame or its rows to code this file does not show, or runs
    /// something else that may store.
    fn hands_on(&self, c: &ast::ExprCall, e: &Expr) -> bool {
        let model = self.ch.model;
        let looked_at = self.looked_at.contains(&e.range());
        if let Some(sc) = model.spark_call(e) {
            return match sc.method {
                "foreach"
                | "foreachPartition"
                | "createGlobalTempView"
                | "createOrReplaceGlobalTempView" => true,
                // `spark.sql(text)` of an unknown text, for what it does.
                "sql" => looked_at && sc.class().is_session() && model.sql_statement(c).is_none(),
                // `rdd.saveAsTextFile(p)`, `df.pandas_api().to_parquet(p)`, a connector's own
                // end of a writer (`df.write.synapsesql(t)`).
                m if m.starts_with("saveAs") => true,
                m if m.starts_with("to_") && sc.class() == Ty::PandasOnSparkFrame => true,
                _ if sc.class() == Ty::DataFrameWriter => model.ty_of(e).ty != Ty::DataFrameWriter,
                _ => {
                    // Rows nobody reads (`rows = df.collect()` between two clocks) go nowhere.
                    let unread = || {
                        (model.bindings().iter())
                            .position(|b| b.value.is_some_and(|v| v.range() == e.range()))
                            .is_some_and(|i| model.binding_uses(i as BindingId).next().is_none())
                    };
                    !looked_at
                        && model.pull_call(e).is_some()
                        && !sc.size().cheap_preview()
                        && !unread()
                }
            };
        }
        let known = (model.qualified_name(&c.func)).is_some_and(|q| {
            ["pyspark.", "delta.", "functools.", "logging."]
                .iter()
                .any(|p| q.starts_with(p))
        });
        let seen_here = match &*c.func {
            Expr::Name(n) => {
                LOOKS.contains(&n.id.as_str()) || self.seen.defs.contains_key(n.id.as_str())
            }
            Expr::Attribute(a) => {
                if a.attr.as_str() == "run"
                    && matches!(&*a.value, Expr::Attribute(on) if on.attr.as_str() == "notebook")
                {
                    return true; // `dbutils.notebook.run(..)`
                }
                KEEPS.contains(&a.attr.as_str()) || self.seen.defs.contains_key(a.attr.as_str())
            }
            _ => false,
        };
        !known
            && !seen_here
            && (c.arguments.args.iter())
                .chain(c.arguments.keywords.iter().map(|k| &k.value))
                .any(|a| self.is_frame(a))
    }

    /// Where the clock reading `e` is made: the call itself, or the statement binding the
    /// name that holds it (`(before, after)` it).
    fn clock(&self, e: &Expr) -> Option<TextRange> {
        let model = self.ch.model;
        let is_clock = |e: &Expr| {
            matches!(e, Expr::Call(c) if model.qualified_name(&c.func)
                .is_some_and(|q| CLOCKS.contains(&q.as_str())))
        };
        if is_clock(e) {
            return Some(e.range());
        }
        let Expr::Name(n) = e else { return None };
        let b = model.binding(model.single_binding(n)?);
        b.value.is_some_and(is_clock).then_some(b.stmt_range)
    }
}

impl<'b> Visitor<'b> for Reader<'_, '_, 'b> {
    fn visit_stmt(&mut self, s: &'b Stmt) {
        match s {
            Stmt::FunctionDef(f) => {
                if !f.decorator_list.is_empty() {
                    self.decorated.push(f);
                }
                // A decorator of this file may call what it is given.
                let used = self.seen.read.contains(f.name.as_str())
                    || (f.decorator_list.iter()).any(|d| {
                        matches!(&d.expression, Expr::Name(n) if self.seen.defs.contains_key(n.id.as_str()))
                    });
                self.idle += usize::from(!used);
                visitor::walk_stmt(self, s);
                self.idle -= usize::from(!used);
                return;
            }
            Stmt::Expr(x) => self.looked_at.push(x.value.range()),
            Stmt::Return(r) => {
                if let Some(v) = r.value.as_deref().filter(|v| self.is_frame(v)) {
                    if self.idle > 0 {
                        self.stores(v);
                    } else {
                        let names = NamesOf::behind(self.ch, v);
                        self.out.stored_names.push((v.start(), names));
                    }
                }
            }
            _ => {}
        }
        visitor::walk_stmt(self, s);
    }

    fn visit_expr(&mut self, e: &'b Expr) {
        match e {
            Expr::Call(c) => {
                if matches!(&*c.func, Expr::Name(n) if LOOKS.contains(&n.id.as_str())) {
                    let args = c.arguments.args.iter();
                    self.looked_at.extend(args.map(Ranged::range));
                }
                self.call(c, e);
            }
            Expr::BinOp(b) if b.op == Operator::Sub => {
                if let (Some(stop), Some(start)) = (self.clock(&b.left), self.clock(&b.right))
                    && start.end() < stop.start()
                    && self.ch.model.function_scope_at(start.start())
                        == self.ch.model.function_scope_at(stop.start())
                {
                    let region = TextRange::new(start.end(), stop.start());
                    if !self.out.timed.contains(&region) {
                        self.timings += usize::from(self.idle == 0);
                        self.out.timed.push(region);
                    }
                }
            }
            _ => {}
        }
        visitor::walk_expr(self, e);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checker::testing::with_checker;

    const HEAD: &str = "\
import time
from pyspark.sql import SparkSession
spark = SparkSession.builder.getOrCreate()
df = spark.table('t')
";

    #[test]
    fn compared_runs() {
        let noop = "df.write.format('noop').mode('overwrite').save()\n";
        let store = "df.write.saveAsTable('o')\n";
        let plan = "df.explain()\n";
        let set = |v: &str| format!("spark.conf.set('spark.sql.shuffle.partitions', '{v}')\n");
        let time = "t = time.time()\ndf.count()\nprint(time.time() - t)\n";
        let cases: &[(String, bool)] = &[
            (noop.into(), true),
            (
                format!("spark.table('z').write.saveAsTable('o')\n{noop}"),
                true,
            ),
            // A job that fills the cache of what it stores with `noop`.
            (format!("df.cache()\n{noop}{store}"), false),
            // A job that forces one frame with `noop` and stores several.
            (format!("{noop}{store}{store}"), false),
            (format!("{plan}{plan}"), true),
            (plan.into(), false),
            (format!("{plan}{plan}{store}"), false),
            (
                "spark.sql('EXPLAIN SELECT 1').show()\ndf.explain(True)\n".into(),
                true,
            ),
            // The write sits in code not seen here.
            (
                format!("from lib import save\n{plan}{plan}save(df)\n"),
                false,
            ),
            (format!("{plan}{plan}sink.put(rows=df)\n"), false),
            (format!("{plan}{plan}df.toPandas().to_csv('/o')\n"), false),
            (
                format!("{plan}{plan}rows = df.collect()\nsend(rows)\n"),
                false,
            ),
            (format!("{plan}{plan}df.foreachPartition(send)\n"), false),
            (
                format!("{plan}{plan}df.createOrReplaceGlobalTempView('v')\n"),
                false,
            ),
            (
                format!("{plan}{plan}dbutils.notebook.run('/save', 60)\n"),
                false,
            ),
            (format!("{plan}{plan}spark.sql(big)\n"), false),
            (format!("{plan}{plan}save({{'a': df}})\n"), false),
            (format!("{plan}{plan}df.rdd.map(str).saveAsTextFile('/o')\n"), false),
            (format!("{plan}{plan}df.pandas_api().to_parquet('/o')\n"), false),
            (format!("{plan}{plan}df.write.mode('append').synapsesql('a.b')\n"), false),
            (
                "from lib import save\ndef warm(d):\n    d.write.format('noop').mode('append').save()\n\
                 warm(df)\nsave(df)\n"
                    .into(),
                false,
            ),
            (format!("from lib import save\n{noop}save(df)\n"), false),
            // Looked at, or thrown away.
            (
                format!("{plan}{plan}print(df.collect())\nrows = df.collect()\n"),
                true,
            ),
            (
                format!("{plan}{plan}display(df)\ndf.limit(5).toPandas()\n"),
                true,
            ),
            (format!("{plan}{plan}model.transform(df).show()\n"), true),
            // Helpers whose callers are elsewhere.
            (
                "def f(d):\n    d.explain()\ndef g(d):\n    d.explain()\n    return d\n".into(),
                false,
            ),
            (
                "def f():\n    d = spark.table('a')\n    d.explain()\n    d.explain()\nf()\n"
                    .into(),
                true,
            ),
            // A step tuned with a setting, its plan printed, its rows stored.
            (
                format!("{}{plan}{store}{}{plan}{store}", set("8"), set("64")),
                false,
            ),
            (format!("{}{time}{}{time}", set("8"), set("64")), true),
            // A job that tunes its steps and logs how long they take.
            (
                format!("{}{time}{store}{}{time}{store}", set("8"), set("64")),
                false,
            ),
            (format!("{}{store}{}{store}", set("8"), set("64")), false),
            (format!("{}{time}{}{time}", set("8"), set("8")), false),
            (format!("{time}{time}"), false),
            (
                format!(
                    "if big:\n    {}else:\n    {}{plan}{plan}{store}",
                    set("64"),
                    set("8")
                ),
                false,
            ),
            (
                format!(
                    "spark.conf.set('spark.sql.session.timeZone', 'UTC')\n{plan}\
                     spark.conf.set('spark.sql.session.timeZone', 'CET')\n{plan}{store}"
                ),
                false,
            ),
        ];
        for (code, want) in cases {
            let src = format!("{HEAD}big = input()\n{code}");
            let got = with_checker(&src, &["CFG"], |ch| ch.experiment().compares_runs());
            assert_eq!(got, *want, "{code}");
        }
    }

    /// The call that ends at `end`.
    struct CountAt<'b> {
        end: TextSize,
        found: Option<&'b Expr>,
    }

    impl<'b> Visitor<'b> for CountAt<'b> {
        fn visit_expr(&mut self, e: &'b Expr) {
            if e.is_call_expr() && e.end() == self.end {
                self.found.get_or_insert(e);
            }
            visitor::walk_expr(self, e);
        }
    }

    #[test]
    fn only_timed() {
        let timer = "\
def timed(func):
    def run():
        start = time.time()
        func()
        print(time.time() - start)
    return run()
def logged(func):
    def run():
        func()
        print(time.time())
    return run()
";
        let cases: &[(&str, bool)] = &[
            (
                "t = time.time()\ndf.count()\nprint(time.time() - t)\n",
                true,
            ),
            (
                "t = time.perf_counter()\ndf.count()\nend = time.perf_counter()\nprint(end - t)\n",
                true,
            ),
            (
                "t = time.time()\nprint(time.time() - t)\ndf.count()\n",
                false,
            ),
            ("df.count()\n", false),
            // The time of a step that stores something: the count is extra.
            (
                "t = time.time()\ndf.write.saveAsTable('o')\ndf.count()\nprint(time.time() - t)\n",
                false,
            ),
            ("@timed\ndef x():\n    df.count()\n", true),
            ("@logged\ndef x():\n    df.count()\n", false),
            ("@timed\ndef x():\n    df.count()\n    return df\n", false),
            (
                "@timed\ndef x():\n    df.write.saveAsTable('o')\n    df.count()\n",
                false,
            ),
            // A function of this file stores something in between.
            (
                "def keep(x):\n    x.write.saveAsTable('o')\nt = time.time()\nkeep(df)\n\
                 df.count()\nprint(time.time() - t)\n",
                false,
            ),
            // The job stores the frame it counted, or one made of it; another one it may.
            (
                "a = df.dropDuplicates()\nt = time.time()\na.count()\nprint(time.time() - t)\n\
                 a.write.saveAsTable('o')\n",
                false,
            ),
            (
                "a = df.dropDuplicates()\nt = time.time()\na.count()\nprint(time.time() - t)\n\
                 b = a.limit(5)\nb.write.saveAsTable('o')\n",
                false,
            ),
            (
                "a = df.dropDuplicates()\nt = time.time()\na.count()\nprint(time.time() - t)\n\
                 spark.table('z').write.saveAsTable('o')\n",
                true,
            ),
            // The rows go on, by a way not seen here or by another name.
            (
                "from lib import save\na = df.dropDuplicates()\nt = time.time()\na.count()\n\
                 save(a)\nprint(time.time() - t)\n",
                false,
            ),
            (
                "a = df.dropDuplicates()\nt = time.time()\na.count()\nprint(time.time() - t)\n\
                 pdf = a.toPandas()\npdf.to_csv('/o')\n",
                false,
            ),
            (
                "def keep(x):\n    x.write.saveAsTable('o')\na = df.dropDuplicates()\n\
                 t = time.time()\na.count()\nprint(time.time() - t)\nkeep(a)\n",
                false,
            ),
            (
                "def load():\n    a = df.dropDuplicates()\n    t = time.time()\n    a.count()\n    \
                 print(time.time() - t)\n    return a\n",
                false,
            ),
            (
                "a = df.dropDuplicates()\nt = time.time()\na.count()\nprint(time.time() - t)\n\
                 a.createOrReplaceTempView('v')\nspark.sql('CREATE TABLE o AS SELECT * FROM v')\n",
                false,
            ),
            // Not a decorator we can read.
            (
                "from lib import clock\n@clock\ndef x():\n    df.count()\n",
                false,
            ),
        ];
        for (code, want) in cases {
            let src = format!("{HEAD}{timer}{code}");
            let at = src.rfind(".count()").unwrap() as u32;
            let got = with_checker(&src, &["ACT"], |ch| {
                let mut find = CountAt {
                    end: TextSize::new(at + 8),
                    found: None,
                };
                find.visit_body(&ch.module.body);
                ch.experiment().only_timed(ch, find.found.unwrap())
            });
            assert_eq!(got, *want, "{code}");
        }
    }
}
