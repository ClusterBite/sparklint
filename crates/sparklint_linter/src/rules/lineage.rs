//! Lineage counting: how often a DataFrame's plan is computed, and what happens to
//! its caches. PRF006 recomputed-lineage, PRF008 cache-single-use, PRF009
//! cache-never-unpersisted (the flow-based rules; see [`super::flow`]).
//!
//! - [`CountPolicy`]: the one answer to "does this consumer compute the frame's plan
//!   again?" — asked by the per-file [`Counter`] (PRF006, PRF008's read count).
//! - [`Counter`]: binding → the use sites ending its chains, through every derived
//!   frame, deduplicated by site, and the most of them on one execution path.
//! - [`cache_fate`]: whether a cache is unpersisted / escapes (PRF008, PRF009).
//!
//! PRF008 and PRF009 go on in the functions of this file a cached frame is handed to
//! ([`UseRecord::given`]); PRF006 does not.

use ruff_python_ast::Expr;
use ruff_text_size::{Ranged, TextRange, TextSize};
use rustc_hash::FxHashSet;
use sparklint_semantic::call_run::RunKind;
use sparklint_semantic::reader::read_again;
use sparklint_semantic::transform::{Rerun, steps_shown};
use sparklint_semantic::{BindingId, BindingKind, BranchInfo, MODULE_SCOPE, Through, Ways};

use super::Rule;
use super::exec_context::Run;
use super::flow::{RowCap, Sink, UseRecord};
use super::helpers::*;
use super::msg::Msg;
use crate::checker::Checker;
use crate::diagnostic::{Edit, Fix, Severity};
use crate::msg;

/// PRF006/008/009 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[
    Rule::new("PRF006")
        .finish(finish_recomputed_lineage)
        .msgs(&[PRF006, PRF006_READ]),
    Rule::new("PRF008")
        .finish(finish_cache)
        .msgs(&[PRF008_ONCE, PRF008_NEVER]),
    Rule::new("PRF009")
        .finish(finish_cache_never_unpersisted)
        .msgs(&[PRF009]),
];

const PRF006: Msg = Msg::new(
    "PRF006",
    "recomputed",
    "`{name}` is computed {n} times without cache — its full lineage ({steps}) is recomputed each time.",
)
.help("Persist it once (`x = x.persist()` … `x.unpersist()`), or restructure so one job produces all outputs.");
const PRF006_READ: Msg = Msg::new(
    "PRF006",
    "read-again",
    "`{name}` is computed {n} times without cache — {read} each time.",
)
.help("Persist it once (`x = x.persist()` … `x.unpersist()`), or load the source into a Delta table once and read that.");
const PRF008_ONCE: Msg = Msg::new(
    "PRF008",
    "consumed-once",
    "`{name}` is cached but consumed only once — .{method}() costs a materialisation and memory with no reuse.",
);
const PRF008_NEVER: Msg = Msg::new(
    "PRF008",
    "never-consumed",
    "`{name}` is cached but never consumed — the .{method}() is never used (nothing reads it, so it never materialises).",
);
const PRF009: Msg = Msg::new(
    "PRF009",
    "never-unpersisted",
    "`{name}` is .{method}()-ed but never unpersisted in this scope — the blocks hold executor memory until the session ends.",
)
.help("Call .unpersist() when done (try/finally), or let the job end release it.");

// ------------------------------------------------------------------ counting policy

/// What ends a chain over a frame, as far as counting recomputation cares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Consumer {
    /// A Spark job over the plan: a job action (`count`), a driver collect, a batch
    /// write.
    Job,
    /// `show()` / `display()`: a job too, but usually debugging.
    Display,
    /// `cache()` / `persist()` / `checkpoint()`: computes the plan once; consumers of
    /// the cached frame read the cache, so the walk ends here.
    Cache,
    /// A reader that runs any number of times: a streaming query (each micro-batch)
    /// or a temp view (SQL text reads it, out of sight).
    Rereads,
    /// Anything else (a metadata action, a SQL command, ...).
    Other,
}

impl Consumer {
    pub(crate) fn of_action(kind: RunKind) -> Self {
        match kind {
            RunKind::Job | RunKind::DriverPull | RunKind::Write | RunKind::DeltaOp => Consumer::Job,
            RunKind::Display => Consumer::Display,
            RunKind::StreamStart => Consumer::Rereads,
            _ => Consumer::Other,
        }
    }
}

/// The one counting policy for "this consumer computes the frame's plan again".
///
/// - Counted consumers: jobs and caches; `show()` / `display()` only with
///   [`Self::displays`]; streaming queries and temp views only with
///   [`Self::rereads`], as two (they read the frame any number of times).
/// - A site that never completes on the passing path ([`Run::completes`]: an
///   `assert` message, a `raise`, a `pytest.raises` body) contributes nothing, not
///   even the frames derived there.
/// - A cache ends the walk: what reads the cached frame does not recompute the
///   lineage above it.
/// - How many: the most counted consumers on one execution path (exclusive
///   `if`/`else` arms once each). The per-file [`Counter`] also weights a use in a
///   loop that does not contain the frame's binding as 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CountPolicy {
    /// `show()` / `display()` count as a consumer.
    pub displays: bool,
    /// A streaming query / temp view counts as a consumer that reads repeatedly.
    pub rereads: bool,
    /// A function of this file the frame is handed to counts as what it does with it.
    pub helpers: bool,
}

impl CountPolicy {
    /// PRF006: is the lineage recomputed? (display calls are debugging)
    pub(crate) const RECOMPUTE: Self = Self {
        displays: false,
        rereads: false,
        helpers: false,
    };
    /// PRF008: is the cache read again? (a `show()` of a derived frame reads it too)
    pub(crate) const CACHE_REUSE: Self = Self {
        displays: true,
        rereads: true,
        helpers: true,
    };

    /// Whether a use at a site that runs like `run` takes part at all.
    pub(crate) fn site_counts(self, run: Run) -> bool {
        run.completes()
    }

    /// Whether a consumer ending a chain counts as one computation of the plan.
    pub(crate) fn consumer_counts(self, c: Consumer) -> bool {
        match c {
            Consumer::Job | Consumer::Cache => true,
            Consumer::Display => self.displays,
            Consumer::Rereads => self.rereads,
            Consumer::Other => false,
        }
    }
}

// ------------------------------------------------------------------ PRF006

/// One action/write/cache reached from a binding: the use site that ends the
/// chain, the ways on which it computes the binding and its loop weight.
#[derive(Debug, Clone)]
pub(crate) struct Reached {
    pub at: TextRange,
    pub ways: Ways,
    pub w: u32,
    /// A row cap (`limit(n)`, `first()`, `take(n)`) reaches the frame there with only
    /// projections and filters before it: a read stops after a few rows.
    pub capped: bool,
    /// A bare `count()` that parses no row of the read
    /// ([`SemanticModel::counted_unparsed`]).
    pub unparsed: bool,
}

/// Counts the consumers reached from a binding under a [`CountPolicy`].
pub(crate) struct Counter<'c, 'a> {
    ch: &'c Checker<'a>,
    policy: CountPolicy,
    memo: rustc_hash::FxHashMap<BindingId, std::rc::Rc<Vec<Reached>>>,
    visiting: FxHashSet<BindingId>,
}

impl<'c, 'a> Counter<'c, 'a> {
    pub(crate) fn new(ch: &'c Checker<'a>, policy: CountPolicy) -> Self {
        Self {
            ch,
            policy,
            memo: Default::default(),
            visiting: Default::default(),
        }
    }

    /// Consumers reachable on one execution path from binding `b` (derived
    /// DataFrames included: their actions recompute `b` too).
    pub(crate) fn count(&mut self, b: BindingId) -> u32 {
        self.count_where(b, |_| true)
    }

    /// The same, without the consumers that read only a few rows.
    fn count_full_reads(&mut self, b: BindingId) -> u32 {
        self.count_where(b, |r| !r.capped)
    }

    /// The same, only the consumers that have every row read and parsed.
    fn count_parses(&mut self, b: BindingId) -> u32 {
        self.count_where(b, |r| !r.capped && !r.unparsed)
    }

    fn count_where(&mut self, b: BindingId, counts: impl Fn(&Reached) -> bool) -> u32 {
        let reached = self.reached(b);
        let counted = reached.iter().filter(|r| counts(r));
        Ways::heaviest(counted.map(|r| (&r.ways, r.w)))
    }

    /// The use sites ending `b`'s chains, each counted once: a name rebound on
    /// one branch (`if c: df = df.join(x)`) makes a later `df.count()` reach
    /// both bindings, but it runs once, through whichever binding was live.
    pub(crate) fn reached(&mut self, b: BindingId) -> std::rc::Rc<Vec<Reached>> {
        if let Some(r) = self.memo.get(&b) {
            return r.clone();
        }
        if !self.visiting.insert(b) {
            return Default::default();
        }
        let policy = self.policy;
        let uses = self.ch.state.flow.uses.get(&b).cloned().unwrap_or_default();
        let mut out: Vec<Reached> = Vec::new();
        let mut push = |r: Reached| match out.iter_mut().find(|o| o.at == r.at) {
            Some(o) => {
                let mut r = r;
                r.ways.or(&o.ways);
                if r.w > o.w {
                    *o = r;
                } else {
                    o.ways = r.ways;
                }
            }
            None => out.push(r),
        };
        for u in &uses {
            if !policy.site_counts(u.run) {
                continue;
            }
            let f = if u.repeat { 2 } else { 1 };
            let own = Reached {
                at: u.end,
                ways: u.reads.ways.clone(),
                w: if u.reads.first_turn { 1 } else { f },
                capped: u.cap == RowCap::Capped,
                unparsed: u.bare_count && self.counted_unparsed(b),
            };
            match &u.sink {
                Sink::Action { kind, .. } if policy.consumer_counts(Consumer::of_action(*kind)) => {
                    if Consumer::of_action(*kind) == Consumer::Rereads {
                        push(Reached {
                            w: 2 * own.w,
                            ..own
                        })
                    } else {
                        push(own)
                    }
                }
                Sink::View if policy.consumer_counts(Consumer::Rereads) => push(Reached {
                    w: 2 * own.w,
                    ..own
                }),
                Sink::Derived { binding: d, .. } if *d != b => {
                    // A derived frame that is cached itself ends the walk (a plain
                    // copy of a cached frame, `y = cached`, is the same cache).
                    let model = self.ch.model;
                    if model.binding(*d).ty.facts.cached && !model.binding(b).ty.facts.cached {
                        if policy.consumer_counts(Consumer::Cache) {
                            push(own);
                        }
                    } else {
                        let few = model.binding(*d).ty.size().reads_few_rows();
                        // `for c in cols: df = df.withColumn(..)`: only the first turn
                        // reads `b`, so an action after the loop computes it once.
                        // Not for PRF008: joins in the loop may read a cache several times,
                        // nor for a step that reads the frame twice
                        // (`df = df.join(df.groupBy(c).agg(..), c)`): it doubles every turn.
                        let carried = policy == CountPolicy::RECOMPUTE
                            && u.repeat
                            && (self.ch.state.flow.uses.get(d))
                                .is_some_and(|of_d| of_d.iter().any(|x| x.range == u.range))
                            && !uses.iter().any(|x| {
                                x.range != u.range
                                    && matches!(&x.sink, Sink::Derived { binding, .. } if binding == d)
                            });
                        let (made, step) = (model.binding(b).stmt_range.start(), u.range.start());
                        let once = |at: TextSize| {
                            carried
                                && model.function_scope_at(at) == model.function_scope_at(step)
                                && !model.runs_since(at, made).repeats()
                        };
                        // Only the first turn reads `b`, and nothing made of it there
                        // comes back to a later one.
                        let f = if u.reads.first_turn && !self.comes_round(*d, u.range) {
                            1
                        } else {
                            f
                        };
                        for r in self.reached(*d).iter() {
                            push(Reached {
                                w: r.w.saturating_mul(if once(r.at.start()) { 1 } else { f }),
                                capped: r.capped || few,
                                unparsed: r.unparsed && self.counted_unparsed(*d),
                                ways: u.reads.onward.then(&r.ways),
                                at: r.at,
                            });
                        }
                    }
                }
                Sink::Cache { .. } if policy.consumer_counts(Consumer::Cache) => push(own),
                // Each call reads it as often as the busiest way through the function; one
                // that calls itself, any number of times.
                Sink::Escape if policy.helpers => {
                    let reads = u.given.iter().map(|p| match self.visiting.contains(p) {
                        true => 2,
                        false => self.count(*p),
                    });
                    let reads = reads.max().unwrap_or(0);
                    if reads > 0 {
                        push(Reached {
                            w: own.w.saturating_mul(reads),
                            ..own
                        });
                    }
                }
                _ => {}
            }
        }
        self.visiting.remove(&b);
        let out = std::rc::Rc::new(out);
        self.memo.insert(b, out.clone());
        out
    }
}

impl Counter<'_, '_> {
    /// The frame `d` holds, or one made of it, is read at `at` (on a later turn of a loop).
    fn comes_round(&self, d: BindingId, at: TextRange) -> bool {
        let cached = |b: BindingId| self.ch.model.binding(b).ty.facts.cached;
        let (mut todo, mut seen) = (vec![d], FxHashSet::default());
        while let Some(b) = todo.pop() {
            if !seen.insert(b) {
                continue;
            }
            for u in self.ch.state.flow.uses.get(&b).into_iter().flatten() {
                if u.range == at {
                    return true;
                }
                if let Sink::Derived { binding, .. } = &u.sink
                    && (cached(b) || !cached(*binding))
                {
                    todo.push(*binding);
                }
            }
        }
        false
    }

    fn counted_unparsed(&self, b: BindingId) -> bool {
        let model = self.ch.model;
        (model.binding(b).value).is_some_and(|v| model.counted_unparsed(v))
    }
}

pub fn finish_recomputed_lineage(ch: &mut Checker) {
    let mut counter = Counter::new(ch, CountPolicy::RECOMPUTE);
    let mut cands: Vec<BindingId> = counter.ch.state.flow.tracked.iter().copied().collect();
    cands.sort_unstable();
    let mut out: Vec<crate::Diagnostic> = Vec::new();
    for b in cands {
        let binding = counter.ch.model.binding(b);
        if !matches!(
            binding.kind,
            BindingKind::Assign | BindingKind::AnnAssign | BindingKind::Walrus
        ) {
            continue;
        }
        let t = binding.ty;
        if t.facts.cached || t.facts.streaming || t.size().cheap_rerun() {
            continue;
        }
        let Some(value) = binding.value else { continue };
        let n = counter.count(b);
        if n < 2 {
            continue;
        }
        // If one derived DataFrame carries all the recomputation, report that one.
        let uses = counter
            .ch
            .state
            .flow
            .uses
            .get(&b)
            .cloned()
            .unwrap_or_default();
        let child_carries = uses.iter().any(|u| match &u.sink {
            Sink::Derived { binding: d, .. }
                if *d != b && !counter.ch.model.binding(*d).ty.facts.cached =>
            {
                counter.count(*d) >= n
            }
            _ => false,
        });
        if child_carries {
            continue;
        }
        let name = binding.name.clone();
        match counter.ch.model.rerun(value) {
            Some(Rerun::Work(steps)) => {
                let steps = steps_shown(&steps);
                out.push(msg!(PRF006, binding.range, name, n, steps));
            }
            Some(Rerun::Read(format)) => {
                let n = counter.count_full_reads(b);
                if n >= 2 {
                    let read = read_again(&format);
                    // Parsing the files (or running the database query) again is the
                    // work, unless it is one document that fits in memory.
                    let severity = if counter.count_parses(b) < 2 || t.size().document() {
                        Severity::Info
                    } else {
                        Severity::Warning
                    };
                    out.push(
                        msg!(PRF006_READ, binding.range, name, n, read).with_severity(severity),
                    );
                }
            }
            None => {}
        }
    }
    for d in out {
        ch.report(d);
    }
}

// ------------------------------------------------------------------ PRF009

pub fn finish_cache_never_unpersisted(ch: &mut Checker) {
    let model = ch.model;
    let mut out: Vec<(TextRange, String, String)> = Vec::new();
    for cb in model.cache_bindings() {
        let (id, b) = (cb.id, model.binding(cb.id));
        if !cb.site.frame_memory() {
            continue;
        }
        let Some(v) = b.value else { continue };
        let (recv, m) = (cb.site.receiver(), cb.site.call.method);
        if model.function_scope_at(b.stmt_range.start()) == MODULE_SCOPE && !ch.is_notebook() {
            continue; // a job's session ends with the job
        }
        let (unpersisted, escapes) = cache_fate(ch, id, recv, b.stmt_range.start());
        if unpersisted || escapes || model.cleared_after(cb.site.call.call.range()) {
            continue;
        }
        out.push((method_range(v), b.name.clone(), m.to_string()));
    }
    out.sort_by_key(|(r, _, _)| r.start());
    out.dedup_by_key(|(r, _, _)| *r);
    for (range, name, m) in out {
        ch.report(msg!(PRF009, range, name, method = m));
    }
}

/// Follows a cached binding `id` (`x = recv.cache()` or a bare `recv.cache()` marker),
/// its aliases and every DataFrame derived from it, after `after`. Returns
/// `(unpersisted, escapes)`: an alias is `.unpersist()`-ed / the cache or a derived
/// frame is returned, yielded, stored or passed to an unknown call (its consumers
/// are out of sight). A function of this file it is handed to is read the same way, and
/// more strictly: any doubt about what happens there is an escape. Shared by PRF008 and
/// PRF009.
pub(crate) fn cache_fate(
    ch: &Checker,
    id: BindingId,
    recv: &Expr,
    after: ruff_text_size::TextSize,
) -> (bool, bool) {
    let model = ch.model;
    // Aliases: the binding itself, the receiver of `x = df.cache()` (same
    // Dataset object), and plain-name copies.
    let mut aliases: Vec<BindingId> = vec![id];
    if let Expr::Name(rn) = recv {
        let reaching = model.reaching(rn);
        // A bare `df.persist()` statement on a parameter caches the caller's
        // DataFrame object for the caller: its uses are out of sight.
        if model.binding(id).kind == BindingKind::CacheMarker
            && reaching
                .iter()
                .any(|b| model.binding(*b).kind == BindingKind::Param)
        {
            return (false, true);
        }
        aliases.extend(reaching.iter().copied());
    }
    // Walk aliases (unpersist counts) and every DataFrame derived from them
    // (a derived frame that is returned or stored keeps needing the cache), each with
    // whether it is a name inside a function the cache is handed to.
    let mut seen: Vec<(BindingId, bool, bool)> =
        aliases.iter().map(|a| (*a, true, false)).collect();
    let mut k = 0;
    let mut unpersisted = false;
    let mut escapes = false;
    let (mut handed, mut followed) = (false, true);
    while k < seen.len() {
        let (a, is_alias, inside) = seen[k];
        k += 1;
        let uses = ch.state.flow.uses.get(&a).map(Vec::as_slice).unwrap_or(&[]);
        // A parameter nothing reads: a stub, or a hook another file fills in.
        escapes |= inside && uses.is_empty() && model.binding(a).kind == BindingKind::Param;
        for u in uses {
            if !inside && u.range.start() < after && !u.repeat {
                continue; // before the cache
            }
            followed &= u.followed;
            escapes |= inside && !ends_in_sight(u);
            if u.other_scope && !matches!(u.sink, Sink::Unpersist) {
                // Captured by a lambda / nested def: the closure may outlive this
                // scope and run any number of times.
                escapes = true;
                continue;
            }
            match &u.sink {
                Sink::Unpersist if is_alias => unpersisted = true,
                Sink::Escape if u.given.is_empty() => escapes = true,
                Sink::Escape => {
                    handed = true;
                    // `release(x.filter(..))` releases another frame.
                    let alias = is_alias && u.end == u.range;
                    for p in &u.given {
                        if !(seen.iter()).any(|(x, known, _)| x == p && (*known || !alias)) {
                            seen.push((*p, alias, true));
                        }
                    }
                }
                Sink::Derived { binding: d, .. }
                | Sink::Cache {
                    derived: Some(d), ..
                } if !seen.iter().any(|(x, ..)| x == d) => {
                    let plain = matches!(model.binding(*d).value, Some(Expr::Name(_)));
                    seen.push((*d, is_alias && plain, inside));
                }
                _ => {}
            }
        }
    }
    let doubt = || !followed || importable(ch, after);
    (unpersisted, escapes || (handed && doubt()))
}

/// The name made at `at` is one of the module's, which another file may import with the
/// functions beside it: not in a notebook, nor under `if __name__ == "__main__":`.
fn importable(ch: &Checker, at: TextSize) -> bool {
    let guarded = |b: &BranchInfo| b.through == Through::Only(0) && b.range.contains(at);
    ch.model.function_scope_at(at) == MODULE_SCOPE
        && !ch.is_notebook()
        && !ch.model.branches().iter().any(guarded)
}

/// Inside a function a cached frame is handed to: the use is over when the function is, and
/// [`Counter`] counts it. Not a stream or a temp view, which go on reading, nor another
/// cache, whose readers are not counted.
fn ends_in_sight(u: &UseRecord) -> bool {
    match &u.sink {
        Sink::View | Sink::Cache { .. } => false,
        Sink::Action {
            kind, wide_cache, ..
        } => {
            !wide_cache
                && matches!(
                    Consumer::of_action(*kind),
                    Consumer::Job | Consumer::Display
                )
        }
        _ => true,
    }
}

// ------------------------------------------------------------------ PRF008

/// A cached DataFrame binding (PRF008).
#[derive(Debug, Clone)]
struct CacheCandidate {
    report_range: TextRange,
    name: String,
    method: String,
    /// Reads of the cache on the busiest execution path.
    reads: u32,
    /// Range to delete to drop the `.cache()` suffix (unsafe fix).
    delete_range: Option<TextRange>,
}

/// PRF008: a cached binding's reads are the chains its uses end in ([`Counter`]
/// under [`CountPolicy::CACHE_REUSE`]: one read per chain end, through derived
/// frames, on one execution path), so a frame read as a join/union side or by
/// `display(df)` is read once, by the action ending that chain.
pub fn finish_cache(ch: &mut Checker) {
    let model = ch.model;
    let mut counter = Counter::new(ch, CountPolicy::CACHE_REUSE);
    let mut cands: Vec<CacheCandidate> = Vec::new();
    let caches = model.cache_bindings();
    for cb in &caches {
        let (id, b) = (cb.id, model.binding(cb.id));
        if !cb.site.frame_memory() || !ch.state.flow.tracked.contains(&id) {
            continue;
        }
        let Some(v) = b.value else { continue };
        let (recv, m) = (cb.site.receiver(), cb.site.call.method);
        let delete_range = match b.kind {
            BindingKind::CacheMarker => None,
            _ => Some(TextRange::new(recv.range().end(), v.range().end())),
        };
        let mut reached = counter.reached(id).to_vec();
        // `kept = df.cache()` caches `df` too: what reads that name later, before a
        // release, reads the cache.
        if let Expr::Name(n) = recv
            && n.id.as_str() != b.name
        {
            // `df.cache()` once more reads nothing.
            let again = |at: TextRange| {
                caches.iter().any(|o| {
                    matches!(o.site.receiver(), Expr::Name(x) if x.id == n.id)
                        && model.binding(o.id).stmt_range.contains_range(at)
                })
            };
            let made = b.stmt_range.end();
            let released = (model.reaching(n).iter().chain([&id]))
                .filter_map(|x| counter.ch.state.flow.uses.get(x))
                .flatten()
                .filter(|u| matches!(u.sink, Sink::Unpersist) && u.range.start() >= made)
                .map(|u| u.range.start())
                .min();
            for &d in model.reaching(n) {
                for r in counter.reached(d).iter() {
                    let at = r.at.start();
                    let later = at >= made && released.is_none_or(|x| at < x) && !again(r.at);
                    if later && !reached.iter().any(|o| o.at == r.at) {
                        reached.push(r.clone());
                    }
                }
            }
        }
        // `(c := df.cache()).count()`: the walrus expression itself is a read.
        let walrus = (b.kind == BindingKind::Walrus).then(|| model.ways_to(b.range.start()));
        let reads = (reached.iter().map(|r| (&r.ways, r.w))).chain(walrus.iter().map(|w| (w, 1)));
        let reads = Ways::heaviest(reads);
        if reads > 1 {
            continue;
        }
        // A cache whose frame (or a frame derived from it) is returned, yielded,
        // stored or passed to an unknown call is consumed by code we cannot see:
        // no single-use claim.
        if cache_fate(ch, id, recv, b.stmt_range.start()).1 {
            continue;
        }
        cands.push(CacheCandidate {
            report_range: method_range(v),
            name: b.name.clone(),
            method: m.to_string(),
            reads,
            delete_range,
        });
    }
    cands.sort_by_key(|c| c.report_range.start());
    for c in cands {
        let v = if c.reads == 0 {
            &PRF008_NEVER
        } else {
            &PRF008_ONCE
        };
        let mut d = msg!(v, c.report_range, name = c.name, method = c.method);
        if let Some(r) = c.delete_range {
            d = d.with_fix(Fix::unsafe_(
                format!("Remove .{}()", c.method),
                vec![Edit::delete(r)],
            ));
        }
        ch.report(d);
    }
}

#[cfg(test)]
mod tests {
    use super::{CountPolicy, Counter};
    use crate::checker::testing::with_walked_checker;
    use sparklint_semantic::BindingKind;

    const PRELUDE: &str = "import pytest\nfrom pyspark.sql import SparkSession\nspark = SparkSession.builder.getOrCreate()\n";

    /// (PRF006 recompute count, PRF008 cache-reuse count) of the first assignment
    /// of `x` in `body`.
    fn counts(body: &str) -> (u32, u32) {
        let src = format!("{PRELUDE}{body}");
        with_walked_checker(&src, &["PRF006", "PRF008"], |ch| {
            let (b, _) = ch
                .model
                .bindings()
                .iter()
                .enumerate()
                .find(|(_, b)| b.name == "x" && b.kind == BindingKind::Assign)
                .unwrap_or_else(|| panic!("no `x = ..` in {body}"));
            let b = b as u32;
            (
                Counter::new(ch, CountPolicy::RECOMPUTE).count(b),
                Counter::new(ch, CountPolicy::CACHE_REUSE).count(b),
            )
        })
    }

    /// Filling the cache of `y` computes `x`, and so does the join: one write, two runs.
    #[test]
    fn the_message_counts_runs_not_writes() {
        let src = format!(
            "{PRELUDE}x = spark.table('t').distinct()\ny = x.select('d').cache()\nx.join(y, 'd').write.save('/o')\n"
        );
        let found = crate::lint_source(
            &sparklint_source::SourceFile::from_text(std::path::Path::new("x.py"), src),
            &crate::config::LinterSettings::for_selectors(&["PRF006"]).unwrap(),
            &sparklint_semantic::NoSummaries,
            None,
        );
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            found[0].message.starts_with("`x` is computed 2 times"),
            "{found:?}"
        );
    }

    #[test]
    fn counter_table() {
        let cases: &[(&str, (u32, u32))] = &[
            ("x = spark.table('t')\nx.count()\nx.collect()\n", (2, 2)),
            ("x = spark.table('t')\nx.write.saveAsTable('o')\n", (1, 1)),
            // show()/display() count for cache reuse only
            ("x = spark.table('t')\nx.show()\nx.count()\n", (1, 2)),
            ("x = spark.table('t')\ndisplay(x)\nx.count()\n", (1, 2)),
            // metadata is not a consumer
            (
                "x = spark.table('t')\nx.printSchema()\nx.columns\nx.count()\n",
                (1, 1),
            ),
            // exclusive branches: one path
            (
                "x = spark.table('t')\nif c:\n    x.count()\nelse:\n    x.collect()\n",
                (1, 1),
            ),
            // derived frames carry their actions back
            (
                "x = spark.table('t')\ny = x.filter('a')\ny.count()\ny.collect()\n",
                (2, 2),
            ),
            ("x = spark.table('t')\ny = x.union(x)\ny.count()\n", (1, 1)),
            // rebound on one branch: the later action runs once
            (
                "x = spark.table('t')\nif c:\n    x = x.filter('a')\nx.count()\n",
                (1, 1),
            ),
            // a loop not containing the binding repeats the action
            (
                "x = spark.table('t')\nfor t in ts:\n    x.count()\n",
                (2, 2),
            ),
            // a cache ends the walk and counts once
            (
                "x = spark.table('t')\ny = x.cache()\ny.count()\ny.collect()\n",
                (1, 1),
            ),
            (
                "x = spark.table('t')\ny = x.filter('a').cache()\ny.count()\nx.count()\n",
                (2, 2),
            ),
            // sites that never complete on the passing path
            (
                "x = spark.table('t')\nx.count()\nassert ok, x.collect()\n",
                (1, 1),
            ),
            (
                "x = spark.table('t')\nx.count()\nif bad:\n    raise ValueError(x.count())\n",
                (1, 1),
            ),
            (
                "x = spark.table('t')\nx.count()\nwith pytest.raises(ValueError):\n    x.collect()\n",
                (1, 1),
            ),
            // ... but a try probe and a warns block run to the end
            (
                "x = spark.table('t')\ntry:\n    x.count()\nexcept Exception:\n    pass\nx.collect()\n",
                (2, 2),
            ),
            (
                "x = spark.table('t')\nx.count()\nwith pytest.warns(UserWarning):\n    x.collect()\n",
                (2, 2),
            ),
            // the assert condition itself runs
            (
                "x = spark.table('t')\nassert x.count() == x.distinct().count()\n",
                (2, 2),
            ),
            // a join side is read by the action ending the chain
            (
                "x = spark.table('t')\nspark.table('u').join(x, 'k').count()\n",
                (1, 1),
            ),
            // functions of the file count for cache reuse only: per call, on the busiest way
            (
                "def g(d):\n    d.count()\nx = spark.table('t')\ng(x)\ng(x)\n",
                (0, 2),
            ),
            (
                "def g(d):\n    if c:\n        d.count()\n    else:\n        d.show()\nx = spark.table('t')\ng(x)\n",
                (0, 1),
            ),
            (
                "def g(d):\n    d.count()\nx = spark.table('t')\nif c:\n    g(x)\nelse:\n    x.count()\n",
                (1, 1),
            ),
            (
                "def g(d):\n    d.count()\nx = spark.table('t')\nfor i in ts:\n    g(x)\n",
                (0, 2),
            ),
            (
                "def g(d):\n    d.count()\n    g(d.limit(1))\nx = spark.table('t')\ng(x)\n",
                (0, 3),
            ),
            (
                "def g(d):\n    d.printSchema()\nx = spark.table('t')\ng(x)\nx.count()\n",
                (1, 1),
            ),
            // a streaming query / temp view reads the frame any number of times
            (
                "x = spark.table('t')\nspark.readStream.table('e').join(x, 'k').writeStream.toTable('o')\n",
                (0, 2),
            ),
            (
                "x = spark.table('t')\nx.filter('a').createOrReplaceTempView('v')\n",
                (0, 2),
            ),
        ];
        for (body, want) in cases {
            assert_eq!(counts(body), *want, "{body}");
        }
    }
}
