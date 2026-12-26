//! DataFrame def-use flow shared by PRF006 (recomputed lineage), PRF008 (cache reuse
//! through derived frames), PRF009 (cache never unpersisted), PRF022 (`SELECT *`
//! flowing into a sink) and PRF027 (does a row cap reach a sort?).
//!
//! During the walk, every load of a tracked DataFrame binding is classified by
//! climbing the expression chain it heads (`df.filter(..).write.save(p)`) into a
//! [`Sink`]: an action, a derived DataFrame binding, a cache, an unpersist, an escape
//! (returned / stored / passed to an unknown function) or nothing interesting. Each
//! record carries the use's branch path and a loop weight so rules can count
//! "actions on one execution path", and how a row cap reaches the frame there
//! ([`RowCap`]).

use ruff_python_ast::{self as ast, CmpOp, Expr, ExprContext, Stmt};
use ruff_text_size::{Ranged, TextRange};
use rustc_hash::{FxHashMap, FxHashSet};
use sparklint_semantic::call_run::{Recv, RunKind, run_of, run_of_ty};
use sparklint_semantic::transform;
use sparklint_semantic::{BindingId, BindingKind, BranchStep, Ty};

use super::exec_context::Run;
use super::truth_use::TruthUse;
use crate::checker::{Checker, Node};

/// What happens to a DataFrame value at one use site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sink {
    /// A Spark action / write ends the chain.
    Action {
        kind: RunKind,
        method: String,
        /// The chain passed through a projection/aggregation first (`select`, `agg`, …).
        projected: bool,
        /// The action reads only a few rows: running it again is cheap (a row
        /// bound such as `limit(n)`, `LIMIT n` SQL or an aggregate-only query,
        /// driver-built data, catalog metadata) or the pull bounds itself (`take` /
        /// `head` / `tail` / `first`).
        few_rows: bool,
        /// The chain was cached (`.cache()`/`.persist()`/a checkpoint) before any
        /// projection, so the cache holds every column (`df.cache().count()`).
        wide_cache: bool,
    },
    /// The chain result is assigned to another DataFrame binding.
    Derived {
        binding: BindingId,
        /// The chain passed through a projection/aggregation on the way
        /// (`y = x.select("a").filter(..)`): the binding no longer holds every column.
        projected: bool,
    },
    /// The chain passes through `.cache()`/`.persist()`/`.checkpoint()`.
    Cache {
        derived: Option<BindingId>,
        /// Cached before any projection: the cache holds every column.
        wide: bool,
    },
    /// `x.unpersist()`.
    Unpersist,
    /// Registered as a temp view (`createOrReplaceTempView`, ..): SQL text reads it.
    View,
    /// Returned, yielded, stored on an object/container or passed to an unknown call.
    Escape,
    Other,
}

/// Does a use hand every column of the frame on?
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EveryColumn {
    /// A sink reads every column: a write / driver pull that neither projected nor
    /// reads only a few rows, or a cache reached before any projection.
    Read,
    /// The frame flows unprojected into this derived binding: its uses decide.
    Via(BindingId),
    /// Projected first, bounded, or no column-reading sink.
    No,
}

impl Sink {
    /// The one answer to "does every column reach a write, a driver pull or a cache?"
    /// for this use.
    pub fn every_column(&self) -> EveryColumn {
        match self {
            Sink::Action {
                kind: RunKind::Write | RunKind::DriverPull,
                projected: false,
                few_rows: false,
                ..
            }
            | Sink::Action {
                wide_cache: true, ..
            }
            | Sink::Cache { wide: true, .. } => EveryColumn::Read,
            Sink::Derived {
                binding,
                projected: false,
            } => EveryColumn::Via(*binding),
            _ => EveryColumn::No,
        }
    }
}

/// How a row cap (`limit(n)`, `show()`, `first()` / `head(n)` / `take(n)`) reaches a
/// frame at one use. A sort a cap reaches is planned as a top-K
/// (`TakeOrderedAndProject`: n rows kept per task, no range sort).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowCap {
    /// A cap, with nothing but projections and filters before it
    /// ([`transform::passes_cap`]). `tail(n)` is no cap.
    Capped,
    /// The frame flows uncapped into this binding: its uses decide. `capped`: a cap
    /// reaches it here as well (`(s := df.sort(..)).limit(3)`).
    Via { binding: BindingId, capped: bool },
    /// Nothing there makes the rows: a look at the schema, or a `count()` right on the
    /// frame (Spark drops a sort under a count).
    NotRun,
    /// Every row is made, or where the frame goes is not known. A frame side of a join
    /// or union ends here: the cap on the result does not reach it.
    Full,
}

/// Where the chain headed by one expression goes.
#[derive(Debug, Clone)]
pub struct Chain {
    pub sink: Sink,
    /// Where the chain ends (the action call for an action).
    pub end: TextRange,
    pub cap: RowCap,
}

#[derive(Debug, Clone)]
pub struct UseRecord {
    pub range: TextRange,
    /// Where the chain from this use ends (the action call for an action): two
    /// uses in one chain (`df.union(df).count()`) share it.
    pub end: TextRange,
    pub sink: Sink,
    /// How a row cap reaches the frame here.
    pub cap: RowCap,
    /// A `count()` with nothing on the way there that needs a column
    /// ([`sparklint_semantic::SemanticModel::count_skips_columns`]).
    pub bare_count: bool,
    pub path: Vec<BranchStep>,
    /// 2 when the use repeats relative to the binding (a loop not containing it).
    pub repeat: bool,
    /// The use is in another function/lambda than the binding.
    pub other_scope: bool,
    /// How the use site runs (an `assert` message / `raise` / `pytest.raises` body
    /// never completes on the passing path; see [`Run::completes`]).
    pub run: Run,
}

impl UseRecord {
    /// Does this use hand every column on? See [`Sink::every_column`].
    pub fn every_column(&self) -> EveryColumn {
        self.sink.every_column()
    }
}

#[derive(Debug, Default)]
pub struct FlowState {
    pub tracked: FxHashSet<BindingId>,
    pub uses: FxHashMap<BindingId, Vec<UseRecord>>,
}

pub fn init(ch: &mut Checker) {
    let model = ch.model;
    for (i, b) in model.bindings().iter().enumerate() {
        if !matches!(
            b.kind,
            BindingKind::Assign
                | BindingKind::AnnAssign
                | BindingKind::Walrus
                | BindingKind::CacheMarker
        ) {
            continue;
        }
        if b.ty.is_dataframe() {
            ch.state.flow.tracked.insert(i as BindingId);
        }
    }
}

/// Classify the current `Name` load (the node on top of the parent stack).
pub fn on_name(ch: &mut Checker, n: &ast::ExprName) {
    if n.ctx != ExprContext::Load {
        return;
    }
    let reaching: Vec<BindingId> = ch
        .model
        .reaching(n)
        .iter()
        .copied()
        .filter(|b| ch.state.flow.tracked.contains(b))
        .collect();
    if reaching.is_empty() {
        return;
    }
    // A bare `df.cache()` statement re-binds `df` through a CacheMarker: the
    // receiver use itself is the cache sink of the earlier binding.
    let Chain { sink, end, cap } = classify(ch, n.range);
    let bare_count = matches!(&sink, Sink::Action { method, .. } if method == "count")
        && bare_count(ch, n.range);
    let path = ch.model.branch_path(n.range.start());
    let run = ch.run_at(n.range);
    for b in reaching {
        let binding = ch.model.binding(b);
        let start = binding.stmt_range.start();
        let repeat = ch.model.runs_since(n.range.start(), start).repeats();
        let other_scope =
            ch.model.function_scope_at(n.range.start()) != ch.model.function_scope_at(start);
        ch.state.flow.uses.entry(b).or_default().push(UseRecord {
            range: n.range,
            end,
            sink: sink.clone(),
            cap,
            bare_count,
            path: path.clone(),
            repeat,
            other_scope,
            run,
        });
    }
}

/// Every step from the frame at `start` (the current node) up to the `count()` that ends its
/// chain leaves the count without a column to read.
fn bare_count(ch: &Checker, start: TextRange) -> bool {
    let mut cur = start;
    for i in 0.. {
        let Some(Node::Expr(e)) = ch.ancestor(i) else {
            return false;
        };
        match e {
            Expr::Attribute(a) if a.value.range() == cur => {}
            Expr::Call(c) if c.func.range() == cur => {
                let method = c.func.as_attribute_expr().map(|a| a.attr.as_str());
                if method == Some("count") {
                    return true;
                }
                if !ch.model.count_skips_columns(e) {
                    return false;
                }
            }
            _ => return false,
        }
        cur = e.range();
    }
    false
}

/// Classify the chain headed by the node currently being visited.
pub fn classify_current(ch: &Checker) -> Option<Chain> {
    ch.parents().last().map(|n| classify(ch, n.range()))
}

/// Climb the chain headed by the current node (at `start`) and classify where it goes.
fn classify(ch: &Checker, start: TextRange) -> Chain {
    let mut cap = None;
    let (sink, end) = climb(ch, start, 0, &mut cap);
    Chain {
        sink,
        end,
        cap: cap.unwrap_or(RowCap::Full),
    }
}

/// What the method call `e` = `<chain>.<m>(..)` (`c` its call node) says about a row cap
/// on the frame the chain heads; `None`: a cap further on still reaches it. `first`: the
/// call is the first step of the chain.
fn cap_step(ch: &Checker, m: &str, c: &ast::ExprCall, e: &Expr, first: bool) -> Option<RowCap> {
    let limits = transform::frame_row(m).is_some_and(|r| r.rows == transform::Rows::Limit);
    if limits || run_of_ty(Ty::DataFrame, m).is_some_and(|r| r.probe || r.kind == RunKind::Display)
    {
        Some(RowCap::Capped)
    } else if first && (m == "count" || transform::frame_use(m).metadata_only()) {
        Some(RowCap::NotRun)
    } else if transform::passes_cap(ch.model, m, c, e) {
        None
    } else {
        Some(RowCap::Full)
    }
}

/// How a row cap reaches a frame a walrus binds (`e` = `(s := <chain>)`, the `i`-th
/// ancestor): the name's uses decide, unless the value of the walrus itself is used too
/// (`(s := df.sort(..)).write`, `t = (s := ..)`).
fn walrus_cap(ch: &Checker, e: &Expr, target: &Expr, i: usize) -> RowCap {
    let Some(binding) = target_binding(ch, target) else {
        return RowCap::Full;
    };
    let only_tested = match ch.ancestor(i + 1) {
        Some(Node::Stmt(Stmt::Expr(_))) => true,
        // `(s := ..) is not None`
        Some(Node::Expr(Expr::Compare(c))) => {
            c.ops.iter().all(|o| matches!(o, CmpOp::Is | CmpOp::IsNot))
        }
        _ => ch.truth_use(e) == Some(TruthUse::Test { named: false }),
    };
    if only_tested {
        return RowCap::Via {
            binding,
            capped: false,
        };
    }
    let mut value = None;
    climb(ch, e.range(), i + 1, &mut value);
    match value {
        Some(RowCap::Capped) => RowCap::Via {
            binding,
            capped: true,
        },
        Some(RowCap::NotRun) => RowCap::Via {
            binding,
            capped: false,
        },
        _ => RowCap::Full,
    }
}

/// The climb behind [`classify`], from the `i`-th ancestor on: the sink and where the
/// chain ends. `cap` is set by the first step that settles it, and stays `None` when none
/// did.
fn climb(
    ch: &Checker,
    start: TextRange,
    mut i: usize,
    cap: &mut Option<RowCap>,
) -> (Sink, TextRange) {
    let mut cur = start;
    let mut cached = false;
    let mut wide_cache = false;
    let mut projected = false;
    loop {
        let Some(anc) = ch.ancestor(i) else {
            return (Sink::Other, cur);
        };
        match anc {
            Node::Expr(Expr::Attribute(a)) if a.value.range() == cur => {
                let called = matches!(ch.ancestor(i + 1),
                    Some(Node::Expr(Expr::Call(c))) if c.func.range() == a.range);
                if !called {
                    cap.get_or_insert(if transform::frame_use(&a.attr).metadata_only() {
                        RowCap::NotRun
                    } else {
                        RowCap::Full
                    });
                }
                cur = a.range;
                i += 1;
            }
            Node::Expr(e @ Expr::Call(c)) if c.func.range() == cur => {
                if let Expr::Attribute(a) = &*c.func {
                    let m = a.attr.as_str();
                    if cap.is_none() {
                        *cap = cap_step(ch, m, c, e, a.value.range() == start);
                    }
                    let rt = ch.model.ty_of(&a.value);
                    let row = transform::row(rt.ty, m);
                    if row.is_some_and(|r| r.prunes_columns()) {
                        projected = true;
                    }
                    match row {
                        Some(r) if r.effect == Some(transform::Effect::Unpersist) => {
                            return (Sink::Unpersist, c.range());
                        }
                        Some(r) if r.effect == Some(transform::Effect::View) => {
                            return (Sink::View, c.range());
                        }
                        // Any cache site, checkpoints included.
                        _ if ch.model.cache_site(e).is_some() => {
                            cached = true;
                            wide_cache |= !projected;
                        }
                        _ => {
                            if let Some(run) = run_of_ty(rt.ty, m) {
                                let sink = Sink::Action {
                                    kind: run.kind,
                                    method: m.to_string(),
                                    projected,
                                    few_rows: rt.size().cheap_action() || run.self_bounded,
                                    wide_cache,
                                };
                                return (sink, c.range());
                            }
                        }
                    }
                }
                cur = c.range();
                i += 1;
            }
            Node::Expr(e @ Expr::Call(c)) if c.arguments.range.contains_range(cur) => {
                cap.get_or_insert(RowCap::Full);
                // A syntax-only wrapper (`F.broadcast(df)`) hands the same frame on, and
                // a frame side of a combining DataFrame step (`a.join(df, ..)`,
                // `a.join(other=df)`) keeps the flow going.
                if ch.model.frame_wrapper(e).is_some_and(|f| f.range() == cur)
                    || ch
                        .model
                        .combine_sides(e)
                        .is_some_and(|s| s.call.is_dataframe() && s.side_at(cur).is_some())
                {
                    cur = c.range();
                    i += 1;
                    continue;
                }
                // A function call_run reads as a display (`display(df)`).
                if ch
                    .model
                    .qualified_name(&c.func)
                    .and_then(|q| run_of(Recv::Function, &q))
                    .is_some_and(|r| r.kind == RunKind::Display)
                {
                    let sink = Sink::Action {
                        kind: RunKind::Display,
                        method: "display".into(),
                        projected,
                        few_rows: false,
                        wide_cache,
                    };
                    return (sink, c.range());
                }
                if is_known_pure_call(ch, c) {
                    return (Sink::Other, cur);
                }
                return (Sink::Escape, cur);
            }
            Node::Expr(e @ Expr::Named(nm)) if nm.value.range() == cur => {
                if cap.is_none() {
                    *cap = Some(walrus_cap(ch, e, &nm.target, i));
                }
                let b = target_binding(ch, &nm.target);
                return (wrap(cached, wide_cache, projected, b), cur);
            }
            Node::Expr(
                Expr::List(_) | Expr::Tuple(_) | Expr::Set(_) | Expr::Dict(_) | Expr::Starred(_),
            ) => return (Sink::Escape, cur),
            Node::Expr(Expr::Yield(_) | Expr::YieldFrom(_) | Expr::Lambda(_)) => {
                return (Sink::Escape, cur);
            }
            Node::Expr(Expr::If(x)) if x.test.range() != cur => {
                // `a if c else b`: the value flows on.
                cur = x.range;
                i += 1;
            }
            Node::Stmt(Stmt::Return(_)) => return (Sink::Escape, cur),
            Node::Stmt(Stmt::Assign(a)) if a.value.range() == cur => {
                if let [t] = a.targets.as_slice() {
                    if let Expr::Name(_) = t {
                        let b = target_binding(ch, t);
                        cap.get_or_insert(bound_cap(b));
                        return (wrap(cached, wide_cache, projected, b), cur);
                    }
                    return (Sink::Escape, cur); // self.x = df, d[k] = df, a, b = ...
                }
                return (Sink::Escape, cur);
            }
            Node::Stmt(Stmt::AnnAssign(a))
                if a.value.as_ref().is_some_and(|v| v.range() == cur) =>
            {
                if let Expr::Name(_) = &*a.target {
                    let b = target_binding(ch, &a.target);
                    cap.get_or_insert(bound_cap(b));
                    return (wrap(cached, wide_cache, projected, b), cur);
                }
                return (Sink::Escape, cur);
            }
            Node::Stmt(Stmt::Expr(_)) if cached => {
                let sink = Sink::Cache {
                    derived: None,
                    wide: wide_cache,
                };
                return (sink, cur);
            }
            _ => {
                let sink = if cached {
                    Sink::Cache {
                        derived: None,
                        wide: wide_cache,
                    }
                } else {
                    Sink::Other
                };
                return (sink, cur);
            }
        }
    }
}

/// The cap of a frame assigned to `b`.
fn bound_cap(b: Option<BindingId>) -> RowCap {
    b.map_or(RowCap::Full, |binding| RowCap::Via {
        binding,
        capped: false,
    })
}

fn wrap(cached: bool, wide: bool, projected: bool, b: Option<BindingId>) -> Sink {
    match (cached, b) {
        (true, d) => Sink::Cache { derived: d, wide },
        (false, Some(binding)) => Sink::Derived { binding, projected },
        (false, None) => Sink::Other,
    }
}

fn target_binding(ch: &Checker, t: &Expr) -> Option<BindingId> {
    let Expr::Name(n) = t else { return None };
    ch.model.binding_at(n.range)
}

/// Calls that only inspect a DataFrame (no escape, no action).
fn is_known_pure_call(ch: &Checker, c: &ast::ExprCall) -> bool {
    if let Some(q) = ch.model.qualified_name(&c.func) {
        if matches!(
            q.as_str(),
            "builtins.isinstance"
                | "builtins.type"
                | "builtins.id"
                | "builtins.repr"
                | "builtins.str"
                | "builtins.print"
                | "builtins.hasattr"
                | "builtins.getattr"
        ) || q.starts_with("logging.")
        {
            return true;
        }
        // Other Spark functions only read the frame (`F.broadcast` hands it on:
        // `classify` steps through it first).
        if q.starts_with("pyspark.sql.functions.") {
            return true;
        }
    }
    if let Expr::Attribute(a) = &*c.func {
        let rt = ch.model.ty_of(&a.value);
        if rt.ty == Ty::Logger {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::{EveryColumn, RowCap, Sink};
    use crate::checker::testing::with_walked_checker;
    use sparklint_semantic::call_run::RunKind;

    const PRELUDE: &str = "from pyspark.sql import SparkSession\nspark = SparkSession.builder.getOrCreate()\nx = spark.table('t')\n";

    /// The sink of each use of `x` in `body`, in source order, as text.
    fn sinks(body: &str) -> Vec<String> {
        let src = format!("{PRELUDE}{body}");
        with_walked_checker(&src, &["PRF006"], |ch| {
            let model = ch.model;
            let mut uses: Vec<_> = ch
                .state
                .flow
                .uses
                .iter()
                .filter(|(b, _)| model.binding(**b).name == "x")
                .flat_map(|(_, us)| us.iter())
                .collect();
            uses.sort_by_key(|u| u.range.start());
            uses.iter()
                .map(|u| match &u.sink {
                    Sink::Action {
                        kind,
                        method,
                        projected,
                        few_rows,
                        wide_cache,
                    } => {
                        let k = match kind {
                            RunKind::Write => "write",
                            RunKind::Display => "display",
                            RunKind::DriverPull => "collect",
                            _ => "job",
                        };
                        format!(
                            "{k}:{method}{}{}{}",
                            if *projected { "+proj" } else { "" },
                            if *few_rows { "+rows" } else { "" },
                            if *wide_cache { "+cache" } else { "" }
                        )
                    }
                    Sink::Derived { binding, projected } => format!(
                        "derived:{}{}",
                        model.binding(*binding).name,
                        if *projected { "+proj" } else { "" }
                    ),
                    Sink::Cache { derived, wide } => format!(
                        "cache:{}{}",
                        derived.map_or("-".into(), |d| model.binding(d).name.clone()),
                        if *wide { "" } else { "+proj" }
                    ),
                    Sink::Unpersist => "unpersist".into(),
                    Sink::View => "view".into(),
                    Sink::Escape => "escape".into(),
                    Sink::Other => "other".into(),
                })
                .collect()
        })
    }

    /// The every-column answer of each use of `x` in `body`, in source order.
    fn every_columns(body: &str) -> Vec<String> {
        let src = format!("{PRELUDE}{body}");
        with_walked_checker(&src, &["PRF022"], |ch| {
            let model = ch.model;
            let mut uses: Vec<_> = ch
                .state
                .flow
                .uses
                .iter()
                .filter(|(b, _)| model.binding(**b).name == "x")
                .flat_map(|(_, us)| us.iter())
                .collect();
            uses.sort_by_key(|u| u.range.start());
            uses.iter()
                .map(|u| match u.every_column() {
                    EveryColumn::Read => "read".to_string(),
                    EveryColumn::Via(d) => format!("via:{}", model.binding(d).name),
                    EveryColumn::No => "no".to_string(),
                })
                .collect()
        })
    }

    #[test]
    fn every_column_table() {
        let cases: &[(&str, &[&str])] = &[
            ("x.write.parquet('p')\n", &["read"]),
            ("x.filter('a > 1').collect()\n", &["read"]),
            ("x.select('a').write.parquet('p')\n", &["no"]),
            ("x.limit(5).collect()\nx.take(5)\n", &["no", "no"]),
            ("x.count()\nx.show()\n", &["no", "no"]),
            ("x.cache()\n", &["read"]),
            ("y = x.cache()\n", &["read"]),
            ("x.cache().count()\n", &["read"]),
            ("x.select('a').cache().write.parquet('p')\n", &["no"]),
            ("y = x.filter('a > 1')\n", &["via:y"]),
            ("y = x.select('a').filter('a > 1')\n", &["no"]),
            ("y = x.filter('a > 1').select('a')\n", &["no"]),
            ("y = x.groupBy('a').count()\n", &["no"]),
            ("y = spark.table('u').join(x, 'k')\n", &["via:y"]),
            ("y = spark.table('u').join(x, 'k').select('a')\n", &["no"]),
            ("y = x.select('a').cache()\n", &["no"]),
            ("x.createOrReplaceTempView('v')\nhelper(x)\n", &["no", "no"]),
        ];
        for (body, want) in cases {
            assert_eq!(every_columns(body), *want, "{body}");
        }
    }

    /// How a row cap reaches `x` at each use in `body`, in source order. Only PRF027 is
    /// on: it switches the flow on by itself.
    fn row_caps(body: &str) -> Vec<String> {
        let src = format!("{PRELUDE}{body}");
        with_walked_checker(&src, &["PRF027"], |ch| {
            let model = ch.model;
            let mut uses: Vec<_> = ch
                .state
                .flow
                .uses
                .iter()
                .filter(|(b, _)| model.binding(**b).name == "x")
                .flat_map(|(_, us)| us.iter())
                .collect();
            uses.sort_by_key(|u| u.range.start());
            uses.iter()
                .map(|u| match u.cap {
                    RowCap::Capped => "capped".to_string(),
                    RowCap::Via { binding, capped } => format!(
                        "via:{}{}",
                        model.binding(binding).name,
                        if capped { "+capped" } else { "" }
                    ),
                    RowCap::NotRun => "not run".to_string(),
                    RowCap::Full => "full".to_string(),
                })
                .collect()
        })
    }

    #[test]
    fn row_cap_table() {
        let f = "from pyspark.sql import DataFrame, functions as F, Window\n";
        let cases: &[(&str, &[&str])] = &[
            // Caps, behind projections and filters only.
            ("x.limit(5).write.parquet('p')\n", &["capped"]),
            (
                "x.show()\nx.first()\nx.head(2)\nx.take(2)\nx.isEmpty()\n",
                &["capped"; 5],
            ),
            (
                "x.select('a').filter('a > 1').drop('b').limit(5)\n",
                &["capped"],
            ),
            ("(x if c else None).limit(5)\n", &["capped"]),
            // No cap, or a step the cap does not pass.
            (
                "x.tail(3)\nx.collect()\nx.write.parquet('p')\n",
                &["full"; 3],
            ),
            (
                "x.cache().limit(5)\nx.repartition(2).limit(5)\n",
                &["full"; 2],
            ),
            ("x.select(F.explode('a')).limit(5)\n", &["full"]),
            (
                "x.withColumn('n', F.rank().over(Window.orderBy('a'))).limit(5)\n",
                &["full"],
            ),
            (
                "x.withColumn('n', F.udf(lambda v: v)('a')).limit(5)\n",
                &["full"],
            ),
            // The sink follows a combine step or a wrapper, the cap does not.
            ("x.join(y, 'k').limit(5)\n", &["full"]),
            ("spark.table('u').join(x, 'k').limit(5)\n", &["full"]),
            ("y = spark.table('u').union(x)\n", &["full"]),
            ("F.broadcast(x).limit(5)\n", &["full"]),
            // Not run: only right on the frame.
            (
                "x.count()\nx.printSchema()\nx.columns\nx.select('a').columns\n",
                &["not run"; 4],
            ),
            (
                "x.select('a').count()\nx.select('a').printSchema()\n",
                &["full"; 2],
            ),
            // Held in a name.
            ("y = x\ny = x.filter('a > 1')\n", &["via:y"; 2]),
            ("y: DataFrame = x.select('a')\n", &["via:y"]),
            (
                "y = x if c else None\ny = None if c else x\n",
                &["via:y"; 2],
            ),
            ("y = z if x else None\n", &["full"]),
            (
                "y = z = x\ny, z = x, 1\no.y = x\no.y: DataFrame = x\n",
                &["full"; 4],
            ),
            ("y = x.cache()\n", &["full"]),
            // A walrus: the name's uses, and what happens to the value itself.
            ("(y := x)\n", &["via:y"]),
            ("if (y := x) is not None:\n    pass\n", &["via:y"]),
            ("if (y := x):\n    pass\n", &["via:y"]),
            (
                "while not (y := x.filter('a > 1')):\n    pass\n",
                &["via:y"],
            ),
            ("(y := x).limit(5)\n", &["via:y+capped"]),
            ("(y := x).count()\n", &["via:y"]),
            (
                "(y := x).write.parquet('p')\nhelper(y := x)\n",
                &["full"; 2],
            ),
            ("z = (y := x)\nz = (y := x) or None\n", &["full"; 2]),
            ("if (z := (y := x)):\n    pass\n", &["full"]),
            // Handed on: not known.
            ("helper(x)\ndisplay(x)\nframes = [x]\n", &["full"; 3]),
            ("x.createOrReplaceTempView('v')\nx is None\n", &["full"; 2]),
            ("def g():\n    return x\n", &["full"]),
        ];
        for (body, want) in cases {
            assert_eq!(row_caps(&format!("{f}{body}")), *want, "{body}");
        }
    }

    #[test]
    fn sink_table() {
        let cases: &[(&str, &[&str])] = &[
            ("x.count()\n", &["job:count"]),
            (
                "x.filter('a').write.saveAsTable('o')\n",
                &["write:saveAsTable"],
            ),
            ("x.select('a').collect()\n", &["collect:collect+proj"]),
            ("x.rollup('a').sum().collect()\n", &["collect:collect+proj"]),
            (
                "x.groupBy('a').count().collect()\n",
                &["collect:collect+proj"],
            ),
            ("x.filter('a > 1').collect()\n", &["collect:collect"]),
            (
                "x.take(5)\nx.limit(5).collect()\n",
                &["collect:take+rows", "collect:collect+rows"],
            ),
            ("x.show()\n", &["display:show"]),
            ("display(x)\n", &["display:display"]),
            ("y = x.filter('a')\n", &["derived:y"]),
            ("y = x.select('a').filter('a > 1')\n", &["derived:y+proj"]),
            ("y = x.filter('a > 1').select('a')\n", &["derived:y+proj"]),
            ("y = x if c else None\n", &["derived:y"]),
            ("y = spark.table('u').join(x, 'k')\n", &["derived:y"]),
            (
                "y = spark.table('u').join(other=x, on='k')\n",
                &["derived:y"],
            ),
            (
                "from pyspark.sql import functions as F\ny = spark.table('u').join(F.broadcast(x), 'k')\n",
                &["derived:y"],
            ),
            (
                "spark.table('u').join(x.alias('r').hint('broadcast'), 'k').count()\n",
                &["job:count"],
            ),
            (
                "from pyspark.sql.functions import broadcast\ny = broadcast(x)\n",
                &["derived:y"],
            ),
            ("y = spark.table('u').join('k', x)\n", &["escape"]),
            ("y = x.cache()\n", &["cache:y"]),
            ("x.cache()\n", &["cache:-"]),
            ("x.cache().count()\n", &["job:count+cache"]),
            ("x.select('a').cache().count()\n", &["job:count+proj"]),
            ("x.select('a').cache()\n", &["cache:-+proj"]),
            ("x.unpersist()\n", &["unpersist"]),
            ("x.createOrReplaceTempView('v')\n", &["view"]),
            ("x.filter('a').registerTempTable('v')\n", &["view"]),
            ("def f():\n    return x\n", &["escape"]),
            ("frames = [x]\n", &["escape"]),
            ("helper(x)\n", &["escape"]),
            ("print(x)\nisinstance(x, object)\n", &["other", "other"]),
            ("x.columns\n", &["other"]),
        ];
        for (body, want) in cases {
            assert_eq!(sinks(body), *want, "{body}");
        }
    }
}
