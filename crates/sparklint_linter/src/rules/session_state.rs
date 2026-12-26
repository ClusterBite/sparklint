//! "Does the Spark session already run when this configuration is used?": the one
//! reading of a notebook's session starts and stops ([`SessionState`]).
//!
//! The file's [`Event`]s, in running order, are the sessions it starts
//! (`getOrCreate()`, `SparkContext(..)`), the ones it stops (`spark.stop()`), and the
//! platform globals it uses without defining them (`spark`, `sc`: the notebook was given
//! a session). The body of a `def` runs where it is called, not where it is written, so
//! its events count at its call sites. A builder or `SparkConf` write is used by the
//! next session start after it, which is where the state is read ([`SessionState::at`]):
//! `conf = SparkConf().set(..)`, `sc.stop()`, `SparkContext(conf=conf)` is a new session.
//!
//! Code that only runs when there is no session (`if spark is None:`,
//! `if "spark" not in globals():`, `except NameError:`) starts one whatever ran before.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, BoolOp, CmpOp, ExceptHandler, Expr, Stmt, UnaryOp};
use ruff_text_size::{Ranged, TextRange, TextSize};
use sparklint_semantic::values::Hops;
use sparklint_semantic::{Ty, notebook_global};

use crate::checker::Checker;

/// How deep calls of same-file functions are followed.
const CALL_DEPTH: u32 = 4;

/// What runs when a launch-time setting is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Launch {
    /// Nothing: the setting starts the first session.
    Fresh,
    /// The session was stopped, the driver JVM still runs: a new session takes the
    /// setting unless the JVM reads it when it starts ([`read_at_jvm_start`]).
    Stopped,
    /// A `SparkContext` without a session: it ignores what the context reads. Whether
    /// the first session on it takes a static `spark.sql.*` setting depends on the key
    /// and the Spark version.
    Context,
    /// A session: it ignores the setting.
    Running,
}

/// Settings read once, when the driver JVM (and `spark-submit` in it) starts. pyspark
/// keeps that JVM after `stop()`, so a second session cannot change them; everything
/// else of the launch settings is read by the new `SparkContext`.
pub(crate) fn read_at_jvm_start(key: &str) -> bool {
    const KEYS: &[&str] = &[
        "spark.driver.memory",
        "spark.driver.memoryoverhead",
        "spark.driver.memoryoverheadfactor",
        "spark.driver.extrajavaoptions",
        "spark.driver.defaultjavaoptions",
        "spark.driver.extraclasspath",
        "spark.driver.extralibrarypath",
        "spark.jars.packages",
        "spark.jars.excludes",
        "spark.jars.repositories",
        "spark.jars.ivy",
        "spark.jars.ivysettings",
    ];
    KEYS.iter().any(|k| key.eq_ignore_ascii_case(k))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum What {
    /// A session (and its context).
    Start,
    /// A `SparkContext` alone.
    StartContext,
    Stop,
    /// A platform global used without a definition: a session was there already.
    Given,
    /// A call of the same-file def whose name is at this offset.
    Call(TextSize),
}

#[derive(Debug, Clone, Copy)]
struct Event {
    at: TextSize,
    what: What,
    /// The def the event is written in (its name's offset); `None` = the module body.
    def: Option<TextSize>,
}

/// A same-file `def`.
#[derive(Debug, Clone, Copy)]
struct Def {
    name: TextSize,
    range: TextRange,
}

/// The session starts and stops of a notebook (see the module docs).
#[derive(Debug, Default)]
pub(crate) struct SessionState {
    /// In source order.
    events: Vec<Event>,
    defs: Vec<Def>,
    /// Code that runs only when there is no session.
    absent: Vec<TextRange>,
    /// The notebook runs on a platform that starts the session first.
    given: bool,
}

impl SessionState {
    pub(crate) fn read(ch: &Checker) -> SessionState {
        let mut v = Reader {
            ch,
            out: SessionState::default(),
            def: None,
            displays: Vec::new(),
            databricks_paths: false,
        };
        v.visit_body(&ch.module.body);
        let mut s = v.out;
        // `display(..)` alone is IPython's own; next to Databricks paths it is not.
        if v.databricks_paths {
            s.events.extend(v.displays);
        }
        s.given |= !ch.source.is_notebook()
            || (ch.source.is_databricks() && !ch.source.saved_by_jupyter());
        s.events.sort_by_key(|e| e.at);
        s
    }

    /// What runs when the configuration written at `at` is used.
    pub(crate) fn at(&self, ch: &Checker, at: TextSize) -> Launch {
        let def = self.def_at(at);
        // The next start in the same body uses it, directly or in a function it calls.
        let used = self
            .events
            .iter()
            .find(|e| e.def == def && e.at >= at && self.starts(e.what, 0))
            .map_or(at, |e| e.at);
        if self.only_when_absent(at, 0) {
            return Launch::Fresh;
        }
        self.before(ch, used, def, 0)
    }

    fn def_at(&self, at: TextSize) -> Option<TextSize> {
        self.defs
            .iter()
            .filter(|d| d.range.contains(at))
            .min_by_key(|d| d.range.len())
            .map(|d| d.name)
    }

    /// The event starts a session.
    fn starts(&self, what: What, depth: u32) -> bool {
        match what {
            What::Start | What::StartContext => true,
            What::Call(d) if depth < CALL_DEPTH => self
                .events
                .iter()
                .any(|e| e.def == Some(d) && self.starts(e.what, depth + 1)),
            _ => false,
        }
    }

    /// `at` runs only when there is no session: it sits in such code, or every call of
    /// its function does.
    fn only_when_absent(&self, at: TextSize, depth: u32) -> bool {
        if self.absent.iter().any(|r| r.contains(at)) {
            return true;
        }
        let Some(def) = self.def_at(at) else {
            return false;
        };
        let mut calls = self.calls_of(def).peekable();
        depth < CALL_DEPTH
            && calls.peek().is_some()
            && calls.all(|c| self.only_when_absent(c.at, depth + 1))
    }

    fn calls_of(&self, def: TextSize) -> impl Iterator<Item = &Event> {
        self.events
            .iter()
            .filter(move |e| e.what == What::Call(def))
    }

    /// The state right before offset `at` of the body `def`.
    fn before(&self, ch: &Checker, at: TextSize, def: Option<TextSize>, depth: u32) -> Launch {
        let start = match def {
            None if self.given => Launch::Running,
            None => Launch::Fresh,
            // A function starts from the state at its first call; one never called here
            // (a method, a callback) from where it is written.
            Some(d) => {
                let call = self
                    .calls_of(d)
                    .find(|c| c.def != def)
                    .filter(|_| depth < CALL_DEPTH);
                let (at, outer) = match call {
                    Some(c) => (c.at, c.def),
                    None => (d, None),
                };
                self.before(ch, at, outer, depth + 1)
            }
        };
        self.after_events(start, def, 0, &|e| {
            e.at < at && !ch.model.mutually_exclusive(e.at, at)
        })
    }

    /// The state after the events of the body `def` that `runs` keeps.
    fn after_events(
        &self,
        start: Launch,
        def: Option<TextSize>,
        depth: u32,
        runs: &dyn Fn(&Event) -> bool,
    ) -> Launch {
        let mut now = start;
        for e in self.events.iter().filter(|e| e.def == def && runs(e)) {
            now = match e.what {
                What::Start => Launch::Running,
                What::StartContext if now != Launch::Running => Launch::Context,
                What::Stop => Launch::Stopped,
                // A name left over from a stopped session is no new one.
                What::Given if now == Launch::Fresh => Launch::Running,
                What::Call(d) if depth < CALL_DEPTH => {
                    self.after_events(now, Some(d), depth + 1, &|_| true)
                }
                What::StartContext | What::Given | What::Call(_) => now,
            };
        }
        now
    }
}

struct Reader<'c, 'a> {
    ch: &'c Checker<'a>,
    out: SessionState,
    def: Option<TextSize>,
    /// Uses of the undefined `display`.
    displays: Vec<Event>,
    /// A string names a Databricks-only storage path.
    databricks_paths: bool,
}

impl Reader<'_, '_> {
    fn event(&self, at: TextSize, what: What) -> Event {
        Event {
            at,
            what,
            def: self.def,
        }
    }

    fn call(&mut self, c: &ast::ExprCall) {
        let model = self.ch.model;
        // The closing parenthesis: the arguments and the receiver ran before the call.
        let at = c.end() - TextSize::from(1);
        let what = match &*c.func {
            Expr::Attribute(a) => match a.attr.as_str() {
                "getOrCreate" => match model.qualified_name(&a.value).as_deref() {
                    Some(q) if q.ends_with(".SparkContext") => Some(What::StartContext),
                    // It only wraps a context the given function makes.
                    Some(q) if q.ends_with(".StreamingContext") => None,
                    _ => Some(What::Start),
                },
                "stop" => {
                    let t = model.ty_of(&a.value).ty;
                    (matches!(t, Ty::SparkSession | Ty::SparkContext)
                        || self.stops_through_streaming(&a.value, c))
                    .then_some(What::Stop)
                }
                _ => None,
            },
            Expr::Name(n) => model
                .single_binding(n)
                .map(|b| model.binding(b))
                .filter(|b| self.out.defs.iter().any(|d| d.name == b.range.start()))
                .map(|b| What::Call(b.range.start())),
            _ => None,
        };
        let what = what.or_else(|| {
            let q = model.qualified_name(&c.func)?;
            matches!(
                q.as_str(),
                "pyspark.SparkContext" | "pyspark.context.SparkContext"
            )
            .then_some(What::StartContext)
        });
        if let Some(w) = what {
            let e = self.event(at, w);
            self.out.events.push(e);
        }
        // `exec(open(".../pyspark/shell.py").read())`: the pyspark shell's own start.
        if matches!(&*c.func, Expr::Name(n) if matches!(n.id.as_str(), "exec" | "execfile"))
            && c.arguments.args.iter().any(names_shell)
        {
            let e = self.event(at, What::Start);
            self.out.events.push(e);
        }
    }

    /// `ssc.stop()` of a `StreamingContext` stops its SparkContext too, unless told not
    /// to (`stopSparkContext=False`).
    fn stops_through_streaming(&self, ssc: &Expr, stop: &ast::ExprCall) -> bool {
        let model = self.ch.model;
        let Expr::Call(made) = model.value_of(ssc, Hops::DEFAULT) else {
            return false;
        };
        let keep = stop
            .arguments
            .find_argument_value("stopSparkContext", 0)
            .is_some_and(|v| matches!(v, Expr::BooleanLiteral(b) if !b.value));
        !keep
            && model.qualified_name(&made.func).is_some_and(|q| {
                q.starts_with("pyspark.streaming.") && q.contains("StreamingContext")
            })
    }

    /// A test that `test` makes true (`holds`) or false only when there is no session.
    fn says_absent(&self, test: &Expr, holds: bool) -> bool {
        match test {
            Expr::UnaryOp(u) if u.op == UnaryOp::Not => match &*u.operand {
                x if holds && self.is_session(x) => true,
                x => self.says_absent(x, !holds),
            },
            Expr::BoolOp(b) if (b.op == BoolOp::And) == holds => {
                b.values.iter().any(|v| self.says_absent(v, holds))
            }
            Expr::Compare(c) => match c.as_single() {
                Some((x, op, Expr::NoneLiteral(_))) => {
                    self.is_session(x)
                        && match op {
                            CmpOp::Is | CmpOp::Eq => holds,
                            CmpOp::IsNot | CmpOp::NotEq => !holds,
                            _ => false,
                        }
                }
                // `"spark" not in globals()`
                Some((Expr::StringLiteral(s), op, Expr::Call(ns))) => {
                    let names = matches!(&*ns.func, Expr::Name(n)
                        if matches!(n.id.as_str(), "globals" | "locals" | "vars" | "dir"));
                    names
                        && notebook_global(s.value.to_str()).is_some_and(|g| g.platform_only)
                        && match op {
                            CmpOp::NotIn => holds,
                            CmpOp::In => !holds,
                            _ => false,
                        }
                }
                _ => false,
            },
            x => !holds && self.is_session(x),
        }
    }

    /// A session or context, or the call / attribute that gives the active one.
    fn is_session(&self, e: &Expr) -> bool {
        let active = |name: &str| name.to_ascii_lowercase().contains("active");
        matches!(
            self.ch.model.ty_of(e).ty,
            Ty::SparkSession | Ty::SparkContext
        ) || match e {
            Expr::Attribute(a) => active(a.attr.as_str()),
            Expr::Call(c) => {
                matches!(&*c.func, Expr::Attribute(a) if active(a.attr.as_str()))
            }
            _ => false,
        }
    }

    fn absent_if(&mut self, says: bool, body: &[Stmt]) {
        if says && let (Some(a), Some(b)) = (body.first(), body.last()) {
            self.out.absent.push(TextRange::new(a.start(), b.end()));
        }
    }

    /// `except NameError:` around a use of the session: there is none.
    fn absent_handlers(&mut self, t: &ast::StmtTry) {
        for h in &t.handlers {
            let ExceptHandler::ExceptHandler(h) = h;
            let name_error = |e: &Expr| matches!(e, Expr::Name(n) if n.id.as_str() == "NameError");
            let catches = match h.type_.as_deref() {
                Some(Expr::Tuple(t)) => t.elts.iter().any(name_error),
                Some(e) => name_error(e),
                None => false,
            };
            self.absent_if(catches, &h.body);
        }
    }
}

/// A string in `e` names pyspark's shell start-up file.
fn names_shell(e: &Expr) -> bool {
    struct Shell(bool);
    impl<'b> Visitor<'b> for Shell {
        fn visit_expr(&mut self, e: &'b Expr) {
            self.0 |= matches!(e, Expr::StringLiteral(s)
                if s.value.to_str().ends_with("pyspark/shell.py"));
            visitor::walk_expr(self, e);
        }
    }
    let mut v = Shell(false);
    v.visit_expr(e);
    v.0
}

/// Storage paths that only exist on Databricks compute.
fn is_databricks_path(s: &str) -> bool {
    const PREFIXES: &[&str] = &["dbfs:/", "/dbfs/", "/Volumes/", "/Workspace/"];
    let s = s.trim_start();
    PREFIXES.iter().any(|p| s.starts_with(p))
}

impl<'b> Visitor<'b> for Reader<'_, '_> {
    fn visit_body(&mut self, body: &'b [Stmt]) {
        for (i, s) in body.iter().enumerate() {
            self.visit_stmt(s);
            // `if spark is not None: return spark`: the rest runs without a session.
            if let Stmt::If(x) = s
                && x.elif_else_clauses.is_empty()
                && matches!(
                    x.body.last(),
                    Some(Stmt::Return(_) | Stmt::Raise(_) | Stmt::Continue(_) | Stmt::Break(_))
                )
            {
                let says = self.says_absent(&x.test, false);
                self.absent_if(says, &body[i + 1..]);
            }
        }
    }

    fn visit_stmt(&mut self, s: &'b Stmt) {
        match s {
            Stmt::FunctionDef(f) => {
                let outer = self.def;
                self.out.defs.push(Def {
                    name: f.name.range.start(),
                    range: f.range,
                });
                for d in &f.decorator_list {
                    self.visit_expr(&d.expression);
                }
                self.def = Some(f.name.range.start());
                self.visit_body(&f.body);
                self.def = outer;
                return;
            }
            Stmt::If(x) => {
                let says = self.says_absent(&x.test, true);
                self.absent_if(says, &x.body);
                if let [c] = &x.elif_else_clauses[..]
                    && c.test.is_none()
                {
                    let says = self.says_absent(&x.test, false);
                    self.absent_if(says, &c.body);
                }
            }
            Stmt::Try(t) => self.absent_handlers(t),
            _ => {}
        }
        visitor::walk_stmt(self, s);
    }

    fn visit_expr(&mut self, e: &'b Expr) {
        match e {
            // A load of a name no binding reaches (assignment targets have no use site).
            Expr::Name(n)
                if self
                    .ch
                    .model
                    .use_site(n)
                    .is_some_and(|u| u.reaching.is_empty()) =>
            {
                match notebook_global(n.id.as_str()) {
                    // Only Databricks defines these two.
                    Some(g) if matches!(g.name, "dbutils" | "displayHTML") => {
                        self.out.given = true;
                    }
                    Some(g) => {
                        let ev = self.event(n.start(), What::Given);
                        if g.platform_only {
                            self.out.events.push(ev);
                        } else {
                            self.displays.push(ev);
                        }
                    }
                    None => {}
                }
            }
            Expr::StringLiteral(s) if is_databricks_path(s.value.to_str()) => {
                self.databricks_paths = true;
            }
            Expr::Call(c) => self.call(c),
            _ => {}
        }
        visitor::walk_expr(self, e);
    }
}
