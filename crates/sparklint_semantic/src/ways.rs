//! The ways through a function: which code runs together in one pass, and how much of
//! it at most. ONLY this module knows how an `if`, a `match`, an if-expression or an
//! early exit splits a function into ways.
//!
//! - [`SemanticModel::ways_to`]: the ways that run the code at one place, as [`Ways`].
//! - [`Ways::heaviest`]: the largest total weight of sites that all run on one way.
//! - [`Ways::excludes`] / [`Ways::whenever`]: do two places never, or always, share a way.
//! - [`SemanticModel::reads`]: the ways on which a use reads one of the bindings that reach
//!   it: not those on which the name was given another value before.
//! - [`SemanticModel::mutually_exclusive`] / [`SemanticModel::on_every_way`]: the same
//!   questions asked of offsets.
//!
//! A branch that need not take an arm (an `if` without an `else`) has one more way, which
//! takes none. For [`SemanticModel::reads`] a loop is such a branch too (its body may never
//! run), and so are the handlers of a `try` and each assignment in its body (it may fail
//! first).

use std::cmp::Reverse;
use std::collections::BTreeSet;

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{Expr, ExprName};
use ruff_text_size::{Ranged, TextRange, TextSize};

use crate::model::{BindingId, BindingKind, BranchInfo, SemanticModel, Through};
use crate::types::Ty;

/// One arm of one branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Arm {
    branch: u32,
    arm: u32,
    /// How many ways the branch can go, the one that takes no arm included.
    of: u32,
}

impl Arm {
    /// The other arm of the same branch: never both.
    fn against(&self, other: &Arm) -> bool {
        self.branch == other.branch && self.arm != other.arm
    }
}

/// The ways that take every one of `arms`, and of each set in `not` leave at least one
/// arm out.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct Way {
    /// Sorted.
    arms: Vec<Arm>,
    /// Each sorted, none empty, and none with an arm that `arms` settles.
    not: Vec<Vec<Arm>>,
}

/// Some of the ways through a function: those that run the code at one place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ways {
    /// The arms around the place, outermost first: every one of the ways takes them.
    site: Vec<Arm>,
    /// The ways, as alternatives (none: no way).
    any: Vec<Way>,
}

/// How a use reads a binding ([`SemanticModel::reads`]).
#[derive(Debug, Clone)]
pub struct Reads {
    /// The ways that run the use while the name still holds the binding.
    pub ways: Ways,
    /// The ways on which what is made of the value there can be met later: `ways`, but a
    /// choice made anew on each turn of a loop does not bind the code after it.
    pub onward: Ways,
    /// The use sits in a loop the binding is outside of, and only its first turn reads
    /// it: every turn ends with another value in the name.
    pub first_turn: bool,
}

/// What [`Arm::branch`] counts from, for a choice that is no [`BranchInfo`]: whether the
/// body of a loop runs, which handler of a `try` does, whether an assignment in the body
/// of a `try` was reached.
const LOOPS: u32 = 1 << 28;
const HANDLERS: u32 = 2 << 28;
const REACHED: u32 = 3 << 28;

/// A name more bindings reach than this is read on all ways to the use.
const MAX_REACHING: usize = 16;

/// More alternatives than this are not told apart: all ways to the place then.
const MAX_ALTERNATIVES: usize = 8;

/// How many sites [`Ways::heaviest`] may weigh, over all the choices it tries, before it
/// falls back to the arms around each site.
const MAX_WEIGHED: usize = 5_000;

impl Way {
    /// `None`: no way does that.
    fn new(mut arms: Vec<Arm>, not: impl IntoIterator<Item = Vec<Arm>>) -> Option<Way> {
        arms.sort_unstable();
        arms.dedup();
        if arms.windows(2).any(|w| w[0].against(&w[1])) {
            return None;
        }
        let mut kept: Vec<Vec<Arm>> = Vec::new();
        for mut q in not {
            if q.iter().any(|x| goes_against(&arms, x)) {
                continue; // left out already
            }
            q.retain(|x| arms.binary_search(x).is_err());
            q.sort_unstable();
            q.dedup();
            if q.is_empty() {
                return None;
            }
            if kept.iter().any(|k| subset(k, &q)) {
                continue;
            }
            kept.retain(|k| !subset(&q, k));
            kept.push(q);
        }
        kept.sort();
        Some(Way { arms, not: kept })
    }

    fn every(&self) -> bool {
        self.arms.is_empty() && self.not.is_empty()
    }

    fn and(&self, other: &Way) -> Option<Way> {
        Way::new(
            self.arms.iter().chain(&other.arms).copied().collect(),
            self.not.iter().chain(&other.not).cloned(),
        )
    }

    /// Every one of these ways is one of `other`'s.
    fn within(&self, other: &Way) -> bool {
        subset(&other.arms, &self.arms)
            && other.not.iter().all(|q| {
                self.not.iter().any(|p| subset(p, q))
                    || q.iter().any(|x| goes_against(&self.arms, x))
            })
    }

    /// Both together, when that is one set again: `X and p` or `X and not p` is `X`.
    fn joined(&self, other: &Way) -> Option<Way> {
        if self.within(other) {
            return Some(other.clone());
        }
        if other.not.is_empty() || !subset(&other.arms, &self.arms) {
            return None;
        }
        let more: Vec<Arm> = (self.arms.iter())
            .filter(|a| !other.arms.contains(a))
            .copied()
            .collect();
        let at = other.not.iter().position(|q| subset(&more, q))?;
        let mut rest = other.not.clone();
        rest.remove(at);
        // What `self` leaves out besides has to be left out by `other` too, and back.
        let same = self.not.iter().all(|q| rest.contains(q))
            && (rest.iter()).all(|q| {
                self.not.contains(q) || q.iter().any(|x| more.iter().any(|a| a.against(x)))
            });
        (same && self.not.len() == rest.len()).then(|| Way {
            arms: other.arms.clone(),
            not: rest,
        })
    }

    /// The ways left once `branch` goes `arm` (`None`: takes none).
    fn given(&self, branch: u32, arm: Option<u32>) -> Option<Way> {
        let taken = |x: &Arm| Some(x.arm) == arm;
        let mut way = self.clone();
        if way.arms.iter().any(|x| x.branch == branch && !taken(x)) {
            return None;
        }
        way.arms.retain(|x| x.branch != branch);
        way.not
            .retain(|q| !q.iter().any(|x| x.branch == branch && !taken(x)));
        for q in &mut way.not {
            q.retain(|x| x.branch != branch);
            if q.is_empty() {
                return None;
            }
        }
        Some(way)
    }

    fn mentioned(&self) -> impl Iterator<Item = &Arm> {
        self.arms.iter().chain(self.not.iter().flatten())
    }
}

/// Every item of `a` is in `b`; both sorted, without repeats.
fn subset(a: &[Arm], b: &[Arm]) -> bool {
    let mut b = b.iter();
    a.len() <= b.len() && a.iter().all(|x| b.find(|y| *y >= x) == Some(x))
}

/// `arms`, sorted and one for each branch, go another way than `x`.
fn goes_against(arms: &[Arm], x: &Arm) -> bool {
    arms.binary_search_by_key(&x.branch, |a| a.branch)
        .is_ok_and(|i| arms[i].against(x))
}

/// A site being weighed: what is left of its ways, and its weight.
type Weighed = (Vec<Way>, u32);

/// Every way: no branch around the place.
impl Default for Ways {
    fn default() -> Self {
        Ways::at(Vec::new())
    }
}

impl Ways {
    fn at(site: Vec<Arm>) -> Ways {
        let any = Way::new(site.clone(), []).into_iter().collect();
        Ways { site, any }
    }

    /// The code never runs in one pass with the code of `other`: they sit in different
    /// arms of one branch.
    pub fn excludes(&self, other: &Ways) -> bool {
        (self.site.iter()).any(|a| other.site.iter().any(|b| a.against(b)))
    }

    /// This code runs whenever the code of `other` does: no arm around it that is not
    /// around the other too.
    pub fn whenever(&self, other: &Ways) -> bool {
        self.site.iter().all(|a| other.site.contains(a))
    }

    /// The same ways inside a function called on the ways of `call`.
    pub fn called_on(&self, call: &Ways) -> Ways {
        let site = call.site.iter().chain(&self.site).copied().collect();
        let mut out = Ways {
            site,
            any: Vec::new(),
        };
        for a in &call.any {
            for b in &self.any {
                out.add(a.and(b));
            }
        }
        out
    }

    /// The same ways with every branch under another number (one function, called at two
    /// places, has the branches of two).
    pub fn renumbered(mut self, mut number: impl FnMut(u32) -> u32) -> Ways {
        let mut change = |arms: &mut Vec<Arm>| {
            for a in arms.iter_mut() {
                a.branch = number(a.branch);
            }
        };
        change(&mut self.site);
        for way in &mut self.any {
            change(&mut way.arms);
            way.arms.sort_unstable();
            for q in &mut way.not {
                change(q);
                q.sort_unstable();
            }
            way.not.sort();
        }
        self
    }

    /// These ways or those of `other`, another way to the same place.
    pub fn or(&mut self, other: &Ways) {
        for way in &other.any {
            if !self.any.iter().any(|w| way.within(w)) {
                self.add(Some(way.clone()));
            }
        }
    }

    /// The ways of `later` that come through these: `later` is where the value read on
    /// these ways ends up. All of `later` when there are none (it is met on another turn
    /// of a loop).
    pub fn then(&self, later: &Ways) -> Ways {
        let mut out = Ways {
            site: later.site.clone(),
            any: Vec::new(),
        };
        for a in &self.any {
            for b in &later.any {
                out.add(a.and(b));
            }
        }
        if out.any.is_empty() {
            return later.clone();
        }
        out
    }

    fn add(&mut self, way: Option<Way>) {
        let Some(mut way) = way else { return };
        // Until nothing joins any more: what joins may join again.
        loop {
            if self.any.iter().any(|w| way.within(w)) {
                return;
            }
            let joined = (self.any.iter().enumerate())
                .find_map(|(i, w)| Some((i, way.joined(w).or_else(|| w.joined(&way))?)));
            if let Some((i, j)) = joined {
                self.any.remove(i);
                way = j;
                continue;
            }
            match self.over_all_arms(&way) {
                Some(w) => way = w,
                None => break,
            }
        }
        self.any.push(way);
        if self.any.len() > MAX_ALTERNATIVES {
            self.any = Ways::at(self.site.clone()).any;
        }
    }

    /// `way` without an arm, when the alternatives hold it in every other arm of that
    /// branch.
    fn over_all_arms(&self, way: &Way) -> Option<Way> {
        let alike: Vec<&Way> = (self.any.iter())
            .filter(|w| w.arms.len() == way.arms.len() && w.not == way.not)
            .collect();
        let at = way.arms.iter().position(|a| {
            let in_arm = |arm: u32| {
                arm == a.arm
                    || alike.iter().any(|w| {
                        let has = |x: &Arm| w.arms.binary_search(x).is_ok();
                        has(&Arm { arm, ..*a }) && way.arms.iter().all(|x| x == a || has(x))
                    })
            };
            // One alternative for each other arm, at least.
            a.of as usize <= alike.len() + 1 && (0..a.of).all(in_arm)
        })?;
        let mut over = way.clone();
        over.arms.remove(at);
        Some(over)
    }

    /// The largest total weight of `sites` that all run on one way. Sites in different
    /// arms of a branch are alternatives; everything else adds up.
    pub fn heaviest<'w>(sites: impl IntoIterator<Item = (&'w Ways, u32)>) -> u32 {
        let sites: Vec<(&Ways, u32)> = sites.into_iter().collect();
        let mut left = MAX_WEIGHED;
        let exact = sites.iter().map(|(s, w)| (s.any.clone(), *w)).collect();
        weigh(exact, &mut left).unwrap_or_else(|| {
            let around = (sites.iter())
                .map(|(s, w)| (Ways::at(s.site.clone()).any, *w))
                .collect();
            weigh(around, &mut usize::MAX.clone()).unwrap_or(u32::MAX)
        })
    }
}

/// See [`Ways::heaviest`]; `None`: more than `left` sites to weigh.
fn weigh(items: Vec<Weighed>, left: &mut usize) -> Option<u32> {
    *left = left.checked_sub(items.len())?;
    let mut total = 0u32;
    // Sites that share a branch, directly or through others, are weighed together; what
    // shares none adds up.
    let mut groups: Vec<(BTreeSet<u32>, Vec<Weighed>)> = Vec::new();
    for (ways, w) in items {
        if ways.is_empty() {
            continue;
        }
        if ways.iter().any(Way::every) {
            total = total.saturating_add(w);
            continue;
        }
        let mut branches: BTreeSet<u32> = (ways.iter())
            .flat_map(|w| w.mentioned().map(|a| a.branch))
            .collect();
        let mut members = Vec::new();
        for i in (0..groups.len()).rev() {
            if !groups[i].0.is_disjoint(&branches) {
                let (b, m) = groups.remove(i);
                branches.extend(b);
                members.splice(0..0, m);
            }
        }
        members.push((ways, w));
        groups.push((branches, members));
    }
    for (branches, members) in groups {
        // The branch most sites bear on: the outermost, where they only sit in arms.
        let bearing = |b: u32| {
            let on = |ways: &[Way]| ways.iter().flat_map(Way::mentioned).any(|a| a.branch == b);
            members.iter().filter(|(ways, _)| on(ways)).count()
        };
        let Some(branch) = (branches.into_iter()).max_by_key(|b| (bearing(*b), Reverse(*b))) else {
            continue;
        };
        let mut arms: BTreeSet<u32> = BTreeSet::new();
        let mut of = 0;
        for a in (members.iter()).flat_map(|(ways, _)| ways.iter().flat_map(Way::mentioned)) {
            if a.branch == branch {
                arms.insert(a.arm);
                of = a.of;
            }
        }
        let none = ((arms.len() as u32) < of).then_some(None);
        let mut best = 0;
        for arm in arms.iter().map(|a| Some(*a)).chain(none) {
            let rest = (members.iter())
                .map(|(ways, w)| {
                    let ways = ways.iter().filter_map(|x| x.given(branch, arm));
                    (ways.collect::<Vec<_>>(), *w)
                })
                .filter(|(ways, _)| !ways.is_empty())
                .collect();
            best = best.max(weigh(rest, left)?);
        }
        total = total.saturating_add(best);
    }
    Some(total)
}

/// The binding holds the value of an expression from here on.
fn assigns(kind: BindingKind) -> bool {
    matches!(
        kind,
        BindingKind::Assign
            | BindingKind::AnnAssign
            | BindingKind::AugAssign
            | BindingKind::Walrus
            | BindingKind::CacheMarker
    )
}

/// The assignment of `b`, in the body of a `try`, was reached.
fn reached(b: BindingId) -> Arm {
    Arm {
        branch: REACHED + b,
        arm: 0,
        of: 2,
    }
}

/// What this gives a frame from is stored somewhere: a session, a reader.
fn reads_stored(t: Ty) -> bool {
    t.is_session() || matches!(t, Ty::SparkContext | Ty::DataFrameReader)
}

impl BranchInfo {
    /// How many ways the branch can go.
    fn ways(&self) -> u32 {
        let arms = self.arms.len() as u32;
        match self.through {
            // `Only(1)`: an early exit. Its arm runs, or the rest of the block does.
            Through::One | Through::Only(1) => arms,
            Through::OneOrNone | Through::Only(_) => arms + 1,
        }
    }
}

impl SemanticModel<'_> {
    /// The ways through its function that run the code at `offset`: the `if` / `match`
    /// arms, if-expression arms and early exits around it (see [`BranchInfo`]).
    pub fn ways_to(&self, offset: TextSize) -> Ways {
        let fs = self.function_scope_at(offset);
        Ways::at(self.arms_around(offset, |b| self.function_scope_at(b.range.start()) == fs))
    }

    /// The arms around `offset` of the branches `of` asks for, outermost first.
    fn arms_around(&self, offset: TextSize, of: impl Fn(&BranchInfo) -> bool) -> Vec<Arm> {
        let mut v: Vec<(TextRange, Arm)> = (self.branches.iter().enumerate())
            .filter_map(|(i, b)| {
                let arm = Arm {
                    branch: i as u32,
                    arm: b.arm_at(offset)? as u32,
                    of: b.ways(),
                };
                of(b).then_some((b.range, arm))
            })
            .collect();
        v.sort_by_key(|(r, _)| (r.start(), Reverse(r.end())));
        v.into_iter().map(|(_, a)| a).collect()
    }

    /// On which ways the use `name` reads `b`, one of the bindings that reach it. A
    /// binding of the same name made in between, in an arm the use is not in, ends `b` on
    /// the ways through that arm. Where it is not plain that it does, `b` counts as read.
    pub fn reads(&self, name: &ExprName, b: BindingId) -> Reads {
        let at = name.range.start();
        let fs = self.function_scope_at(at);
        let binding = self.binding(b);
        let made = binding.stmt_range;
        let mut around = self.choices_around(at, fs);
        around.extend(self.reached_at(at));
        let site: Vec<Arm> = around.iter().map(|(_, a)| *a).collect();
        // Each turn of these takes its arms anew, with the same value in the name.
        let turning: Vec<TextRange> = (self.loops_at(at).iter())
            .filter(|l| !l.range.contains(made.start()))
            .map(|l| l.body)
            .collect();
        let anew = |r: &TextRange| turning.iter().any(|body| body.contains_range(*r));
        let here = self.function_scope_of(binding.scope) == fs;
        let reaching = self.reaching(name);
        let (mut not, mut first_turn) = (Vec::new(), false);
        if here && reaching.len() <= MAX_REACHING {
            for &r in reaching.iter().filter(|r| **r != b) {
                let other = self.binding(r);
                if other.stmt_range.end() > at {
                    first_turn =
                        first_turn || (self.ends_each_turn(r, &turning) && self.replaces(r, b));
                    continue;
                }
                if other.stmt_range.start() < made.end() {
                    continue; // made before, or on an earlier turn
                }
                let mut arms = self.choices_around(other.range.start(), fs);
                if arms.iter().any(|(range, _)| anew(range)) {
                    continue;
                }
                let failed =
                    |body: &TextRange| body.contains(other.range.start()) && !body.contains(at);
                if self.tries.iter().any(|t| failed(&t.body)) {
                    arms.push((other.stmt_range, reached(r)));
                }
                arms.retain(|(_, a)| !site.contains(a));
                // None left: it runs before every use there, and how `b` still gets
                // there is out of sight.
                if !arms.is_empty() && self.replaces(r, b) {
                    not.push(arms.into_iter().map(|(_, a)| a).collect::<Vec<Arm>>());
                }
            }
        }
        // What is made there: also behind the arms `b` was made in.
        let mut onward: Vec<Arm> = (around.iter())
            .filter(|(range, _)| !anew(range))
            .map(|(_, a)| *a)
            .collect();
        if here && made.start() < at {
            let turns: Vec<TextRange> = (self.loops_at(made.start()).iter())
                .filter(|l| !l.range.contains(at))
                .map(|l| l.body)
                .collect();
            let before = self.choices_around(binding.range.start(), fs);
            onward.extend(
                (before.iter())
                    .filter(|(range, _)| !turns.iter().any(|body| body.contains_range(*range)))
                    .map(|(_, a)| *a),
            );
        }
        let ways = |arms: Vec<Arm>| {
            let mut out = Ways::at(site.clone());
            if let Some(way) = Way::new(arms, not.iter().cloned()) {
                out.any = vec![way];
            }
            out
        };
        Reads {
            onward: ways(onward),
            ways: ways(site.clone()),
            first_turn,
        }
    }

    /// The choices that lead to `offset` in its function `fs`, with where each lies: the
    /// arms of branches, the loops whose body it is in, the handler.
    fn choices_around(&self, offset: TextSize, fs: u32) -> Vec<(TextRange, Arm)> {
        let mut out: Vec<(TextRange, Arm)> = (self.branches.iter().enumerate())
            .filter_map(|(i, b)| {
                let arm = Arm {
                    branch: i as u32,
                    arm: b.arm_at(offset)? as u32,
                    of: b.ways(),
                };
                (self.function_scope_at(b.range.start()) == fs).then_some((b.range, arm))
            })
            .collect();
        for (i, l) in self.loops.iter().enumerate() {
            // The test of a `while` runs without the body.
            let test = self.loop_nodes.get(&l.range).and_then(|n| n.test);
            if l.func_scope == fs
                && l.contains_in_body(offset)
                && !test.is_some_and(|t| t.range().contains_inclusive(offset))
            {
                let branch = LOOPS + i as u32;
                out.push((
                    l.range,
                    Arm {
                        branch,
                        arm: 0,
                        of: 2,
                    },
                ));
            }
        }
        for (i, t) in self.tries.iter().enumerate() {
            let Some(arm) = t.handlers.iter().position(|h| h.contains_inclusive(offset)) else {
                continue;
            };
            if self.function_scope_at(t.body.start()) == fs {
                let arm = Arm {
                    branch: HANDLERS + i as u32,
                    arm: arm as u32,
                    of: t.handlers.len() as u32 + 1,
                };
                out.push((t.handlers[arm.arm as usize], arm));
            }
        }
        out
    }

    /// The assignments in the body of a `try` whose statement holds `offset`: what runs
    /// there is done when they are.
    fn reached_at(&self, offset: TextSize) -> Vec<(TextRange, Arm)> {
        if !self.tries.iter().any(|t| t.body.contains(offset)) {
            return Vec::new();
        }
        (self.bindings.iter().enumerate())
            .filter(|(_, b)| b.stmt_range.contains(offset) && assigns(b.kind))
            .map(|(i, b)| (b.stmt_range, reached(i as BindingId)))
            .collect()
    }

    /// Every turn of one of the loops with a body in `turning` makes `r`.
    fn ends_each_turn(&self, r: BindingId, turning: &[TextRange]) -> bool {
        let at = self.binding(r).range.start();
        turning.iter().any(|body| {
            let inside = |range: TextRange| body.contains_range(range) && range != *body;
            body.contains(at)
                && !(self.choices_around(at, self.function_scope_at(at)).iter())
                    .any(|(range, _)| inside(*range))
                && !(self.tries.iter()).any(|t| t.body.contains(at) && inside(t.body))
        })
    }

    /// Where `r` is made the name no longer holds `b`, and whatever of `b` is in the new
    /// value got there by steps a reader of the uses of `b` sees too. Not for
    /// `df = clean(df)` or a query of a view made of it: work on the new value may well be
    /// work on `b`. `df.unpersist()` leaves the frame what it was.
    fn replaces(&self, r: BindingId, b: BindingId) -> bool {
        if let Some(known) = self.replaced.borrow().get(&(b, r)) {
            return *known;
        }
        let other = self.binding(r);
        let answer = other.kind != BindingKind::AugAssign
            && assigns(other.kind)
            && other.value.is_some_and(|v| {
                let release = matches!(v, Expr::Call(c) if matches!(&*c.func,
                    Expr::Attribute(a) if crate::transform::releases_cache(&a.attr)));
                !release && self.in_sight(v, b, other.stmt_range.end(), &mut vec![r])
            });
        self.replaced.borrow_mut().insert((b, r), answer);
        answer
    }

    /// `e` holds nothing of `b`, or only by steps on frames: a chain of methods, a side of
    /// a join or union, a name for either. `end`: where the value is taken.
    fn in_sight(&self, e: &Expr, b: BindingId, end: TextSize, seen: &mut Vec<BindingId>) -> bool {
        let from = self.binding(b).stmt_range.start();
        match e {
            Expr::Name(n) if matches!(n.id.as_str(), "self" | "cls") => false,
            Expr::Name(n) => self.reaching(n).iter().all(|&c| {
                let binding = self.binding(c);
                if c == b || seen.contains(&c) {
                    return true;
                }
                if binding.stmt_range.start() < from {
                    return !self.mutated(c);
                }
                seen.push(c);
                match binding.kind {
                    BindingKind::Import => true,
                    k if assigns(k) && k != BindingKind::AugAssign => {
                        (binding.value).is_some_and(|v| self.in_sight(v, b, end, seen))
                    }
                    _ => false,
                }
            }),
            Expr::Named(n) => self.in_sight(&n.value, b, end, seen),
            Expr::If(x) => {
                self.in_sight(&x.body, b, end, seen) && self.in_sight(&x.orelse, b, end, seen)
            }
            Expr::Attribute(a) => {
                reads_stored(self.ty_of(e).ty) || self.in_sight(&a.value, b, end, seen)
            }
            Expr::Subscript(s) if self.is_dataframe(&s.value) => {
                self.in_sight(&s.value, b, end, seen)
            }
            Expr::Call(c) => {
                if let Some(frame) = self.frame_wrapper(e) {
                    return self.in_sight(frame, b, end, seen);
                }
                let Expr::Attribute(a) = &*c.func else {
                    return !self.may_hold(e, b, true, &[]);
                };
                let known = self.spark_call(e).is_some();
                let sides: Vec<&Expr> = (self.combine_sides(e))
                    .map(|s| s.others.iter().map(|o| o.frame).collect())
                    .unwrap_or_default();
                let args = c.arguments.args.iter();
                let mut args = args.chain(c.arguments.keywords.iter().map(|k| &k.value));
                if args.any(|x| self.may_hold(x, b, !known, &sides)) {
                    return false;
                }
                if reads_stored(self.ty_of(&a.value).ty) {
                    // A view may be made of `b`.
                    let made = |r: &TextRange| r.start() >= from && r.start() < end;
                    return !self.views.values().flatten().any(|(r, _)| made(r));
                }
                self.in_sight(&a.value, b, end, seen)
                    && sides.iter().all(|s| self.in_sight(s, b, end, seen))
            }
            _ => !self.may_hold(e, b, true, &[]),
        }
    }

    /// Some name in `e` may hold `b` or what was made of it, outside the frames `sides`.
    /// `any_value`: not only a frame may (code out of sight takes a list of frames too).
    fn may_hold(&self, e: &Expr, b: BindingId, any_value: bool, sides: &[&Expr]) -> bool {
        struct Names<'m, 'a, 's> {
            model: &'m SemanticModel<'a>,
            b: BindingId,
            any_value: bool,
            sides: &'s [&'s Expr],
            found: bool,
        }
        impl<'e> Visitor<'e> for Names<'_, '_, '_> {
            fn visit_expr(&mut self, e: &'e Expr) {
                if self.found || self.sides.iter().any(|s| s.range() == e.range()) {
                    return;
                }
                let plain = |t: Ty| {
                    matches!(
                        t,
                        Ty::Column
                            | Ty::WindowSpec
                            | Ty::DataType
                            | Ty::Int
                            | Ty::Float
                            | Ty::Str
                            | Ty::Bool
                            | Ty::NoneTy
                    )
                };
                let frame = |t: Ty| {
                    matches!(
                        t,
                        Ty::DataFrame
                            | Ty::GroupedData
                            | Ty::Rdd
                            | Ty::PandasOnSparkFrame
                            | Ty::PandasFrame
                    )
                };
                match e {
                    Expr::Name(n) => {
                        let m = self.model;
                        let from = m.binding(self.b).stmt_range.start();
                        self.found |= matches!(n.id.as_str(), "self" | "cls") && self.any_value;
                        self.found |= m.reaching(n).iter().any(|c| {
                            let c = (*c, m.binding(*c));
                            let ty = c.1.ty.ty;
                            if c.1.stmt_range.start() < from {
                                self.any_value && m.mutated(c.0)
                            } else {
                                frame(ty)
                                    || (self.any_value
                                        && !plain(ty)
                                        && c.1.kind != BindingKind::Import)
                            }
                        });
                    }
                    Expr::Attribute(_) | Expr::Call(_) if plain(self.model.ty_of(e).ty) => {}
                    _ => visitor::walk_expr(self, e),
                }
            }
        }
        // A function may read the name itself.
        let fs = self.function_scope_of(self.binding(b).scope);
        if any_value
            && (self.binding_uses(b)).any(|u| self.function_scope_at(u.range.start()) != fs)
        {
            return true;
        }
        let mut names = Names {
            model: self,
            b,
            any_value,
            sides,
            found: false,
        };
        names.visit_expr(e);
        names.found
    }

    /// Whether code at `a` and at `b` can never both run in one pass through their
    /// function (they sit in different arms of the same branch).
    pub fn mutually_exclusive(&self, a: TextSize, b: TextSize) -> bool {
        self.ways_to(a).excludes(&self.ways_to(b))
    }

    /// Whether every way through the file runs the code at one of `sites`: not when only
    /// one side of an `if` has one, or only an `except` handler. A function counts as run
    /// where it is defined, a loop body as run, a `__name__` guard as true. A way that
    /// leaves early (`return`, `raise`, ..) is not a way through ([`Through::Only`]); who
    /// needs to know what it did on its way asks [`Self::mutually_exclusive`].
    ///
    /// Give the END of a call: its start is that of the whole chain, which can lie in an
    /// arm the call itself is not in (`(a if t else b).f()`).
    pub fn on_every_way(&self, sites: &[TextSize]) -> bool {
        let paths: Vec<Vec<Arm>> = sites
            .iter()
            .filter(|s| {
                let mut handlers = self.tries.iter().flat_map(|t| &t.handlers);
                !handlers.any(|h| h.contains_inclusive(**s))
            })
            // The arms around the function it is in count too.
            .map(|s| self.arms_around(*s, |_| true))
            .collect();
        let paths: Vec<&[Arm]> = paths.iter().map(Vec::as_slice).collect();
        self.covered(&paths)
    }

    /// Whether one of `paths` is always taken: one without a branch, or some branch has
    /// one in every arm a way through can take.
    fn covered(&self, paths: &[&[Arm]]) -> bool {
        if paths.iter().any(|p| p.is_empty()) {
            return true;
        }
        let mut firsts: Vec<u32> = paths.iter().map(|p| p[0].branch).collect();
        firsts.sort_unstable();
        firsts.dedup();
        firsts.into_iter().any(|b| {
            let arm = |i: u32| {
                let below: Vec<&[Arm]> = (paths.iter())
                    .filter(|p| (p[0].branch, p[0].arm) == (b, i))
                    .map(|p| &p[1..])
                    .collect();
                self.covered(&below)
            };
            let info = &self.branches[b as usize];
            match info.through {
                Through::One => (0..info.arms.len() as u32).all(arm),
                Through::OneOrNone => false,
                Through::Only(i) => arm(i),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};

    fn with_model(src: &str, check: impl Fn(&SemanticModel)) {
        let m = ruff_python_parser::parse_module(src)
            .expect("valid test source")
            .into_syntax();
        check(&build_model(
            &m,
            TextSize::of(src),
            SemanticOptions::default(),
            &NoSummaries,
        ));
    }

    fn off(src: &str, s: &str) -> TextSize {
        TextSize::try_from(src.find(s).expect("in the source")).expect("small")
    }

    /// The heaviest way over `(text, weight)` sites of `src`.
    fn heaviest(src: &str, sites: &[(&str, u32)]) -> u32 {
        let got = std::cell::Cell::new(0);
        with_model(src, |model| {
            let ways: Vec<(Ways, u32)> = (sites.iter())
                .map(|(s, w)| (model.ways_to(off(src, s)), *w))
                .collect();
            got.set(Ways::heaviest(ways.iter().map(|(s, w)| (s, *w))));
        });
        got.get()
    }

    /// `(source, does every way through run one of the `hit()` calls?)`.
    const WAYS: &[(&str, bool)] = &[
        ("hit()\n", true),
        ("pass\n", false),
        ("if t:\n    hit()\n", false),
        ("if t:\n    hit()\nelse:\n    pass\n", false),
        ("if t:\n    hit()\nelse:\n    hit()\n", true),
        ("if t:\n    hit()\nelif u:\n    hit()\n", false),
        (
            "if t:\n    hit()\nelif u:\n    pass\nelse:\n    hit()\n",
            false,
        ),
        // nested
        (
            "if t:\n    if u:\n        hit()\n    else:\n        hit()\nelse:\n    hit()\n",
            true,
        ),
        ("if t:\n    if u:\n        hit()\nelse:\n    hit()\n", false),
        // two half-covered branches do not make one
        (
            "if t:\n    hit()\nif u:\n    pass\nelse:\n    hit()\n",
            false,
        ),
        ("if hit():\n    pass\n", true),
        // functions, classes, loops, `with`
        ("def f():\n    hit()\n", true),
        ("def f():\n    if t:\n        hit()\n", false),
        ("if t:\n    def f():\n        hit()\n", false),
        ("class A:\n    def f(self):\n        hit()\n", true),
        ("for x in xs:\n    hit()\n", true),
        ("while t:\n    hit()\n", true),
        ("with a:\n    hit()\n", true),
        // the guard
        ("if __name__ == '__main__':\n    hit()\n", true),
        (
            "if __name__ == '__main__':\n    pass\nelse:\n    hit()\n",
            false,
        ),
        // match
        (
            "match t:\n    case 1:\n        hit()\n    case _:\n        hit()\n",
            true,
        ),
        (
            "match t:\n    case 1:\n        hit()\n    case 2:\n        hit()\n",
            false,
        ),
        (
            "match t:\n    case 1:\n        hit()\n    case _ if u:\n        hit()\n",
            false,
        ),
        (
            "match t:\n    case 1:\n        pass\n    case _:\n        hit()\n",
            false,
        ),
        // early exits: the way that leaves is no way through
        ("def f():\n    if t:\n        return\n    hit()\n", true),
        (
            "def f():\n    if t:\n        hit()\n        return\n    pass\n",
            false,
        ),
        (
            "def f():\n    if t:\n        hit()\n        return\n    hit()\n",
            true,
        ),
        (
            "def f():\n    if t:\n        return\n    if u:\n        hit()\n",
            false,
        ),
        // try
        ("try:\n    hit()\nexcept E:\n    pass\n", true),
        ("try:\n    pass\nexcept E:\n    hit()\n", false),
        ("try:\n    pass\nfinally:\n    hit()\n", true),
        // if-expressions: the call in an arm, on the chosen value, in its argument
        ("x = a.hit() if t else a\n", false),
        ("x = a.hit() if t else b.hit()\n", true),
        ("x = (a if t else b).hit()\n", true),
        ("x = a.hit(1 if t else 2)\n", true),
    ];

    #[test]
    fn on_every_way() {
        for (src, want) in WAYS {
            let sites: Vec<TextSize> = src
                .match_indices("hit(")
                .map(|(i, _)| i + src[i..].find(')').expect("closed") + 1)
                .map(|i| TextSize::try_from(i).expect("small"))
                .collect();
            with_model(src, |model| {
                assert_eq!(model.on_every_way(&sites), *want, "{src}");
            });
        }
    }

    #[test]
    fn heaviest_way() {
        let src = "if a:\n    x = 1\n    if b:\n        y = 2\n    else:\n        z = 3\nelse:\n    w = 4\nv = 5\n";
        let all = ["x = 1", "y = 2", "z = 3", "w = 4", "v = 5"].map(|s| (s, 1));
        // x, y (or z) and v beat w and v
        assert_eq!(heaviest(src, &all), 3);
        assert_eq!(
            heaviest(src, &[("w = 4", 5), ("x = 1", 1), ("v = 5", 1)]),
            6
        );
        // the arm that leaves, against the other arm and the rest
        let src = "def f(t):\n    if t:\n        a = 1\n        return\n    else:\n        c = 3\n    b = 2\n";
        for (leaves, want) in [(1, 2), (5, 5)] {
            let sites = [("a = 1", leaves), ("c = 3", 1), ("b = 2", 1)];
            assert_eq!(heaviest(src, &sites), want);
        }
    }

    /// `(source, site a, site b, never in one pass?)`.
    const EXCLUSIVE: &[(&str, &str, &str, bool)] = &[
        // an exiting arm against the rest of its block
        (
            "def f(t):\n    if t:\n        a = 1\n        return\n    b = 2\n",
            "a = 1",
            "b = 2",
            true,
        ),
        (
            "def f(t):\n    if t:\n        a = 1\n        raise E\n    b = 2\n",
            "a = 1",
            "b = 2",
            true,
        ),
        // a non-exiting arm runs before the rest
        (
            "def f(t):\n    if t:\n        a = 1\n        return\n    else:\n        c = 3\n    b = 2\n",
            "c = 3",
            "b = 2",
            false,
        ),
        (
            "def f(t):\n    if t:\n        a = 1\n        return\n    else:\n        c = 3\n    b = 2\n",
            "a = 1",
            "c = 3",
            true,
        ),
        (
            "def f(t):\n    if t:\n        c = 3\n    elif u:\n        a = 1\n        return\n    b = 2\n",
            "a = 1",
            "b = 2",
            true,
        ),
        // code before the exiting statement runs on both paths
        (
            "def f(t):\n    p = 0\n    if t:\n        a = 1\n        return\n    b = 2\n",
            "p = 0",
            "a = 1",
            false,
        ),
        // continue / break: the rest of the loop body
        (
            "for i in x:\n    if i:\n        a = 1\n        continue\n    b = 2\nq = 9\n",
            "a = 1",
            "b = 2",
            true,
        ),
        (
            "for i in x:\n    if i:\n        a = 1\n        break\n    b = 2\nq = 9\n",
            "a = 1",
            "q = 9",
            false,
        ),
        // only the enclosing block
        (
            "def f(t):\n    if u:\n        if t:\n            a = 1\n            return\n        b = 2\n    q = 9\n",
            "a = 1",
            "q = 9",
            false,
        ),
        // match case that returns
        (
            "def f(t):\n    match t:\n        case 1:\n            a = 1\n            return\n    b = 2\n",
            "a = 1",
            "b = 2",
            true,
        ),
        // if-expression arms
        ("n = a1() if t else b2()\n", "a1()", "b2()", true),
        ("n = a1() if t else b2()\n", "t else", "a1()", false),
        // an arm that does not exit
        (
            "def f(t):\n    if t:\n        a = 1\n    b = 2\n",
            "a = 1",
            "b = 2",
            false,
        ),
    ];

    #[test]
    fn exclusive_sites() {
        for (src, a, b, never) in EXCLUSIVE {
            with_model(src, |model| {
                let (at, bt) = (off(src, a), off(src, b));
                let got = model.mutually_exclusive(at, bt);
                assert_eq!(got, *never, "{src:?}: {a} / {b}");
            });
            let w = heaviest(src, &[(a, 1), (b, 1)]);
            assert_eq!(w, if *never { 1 } else { 2 }, "{src:?}: {a} / {b}");
        }
    }

    /// `(body, the most reads of the first `x` on one way)`: every `x.count()` or
    /// `x.write..` there, not what is made of `x`.
    const READS: &[(&str, u32)] = &[
        ("x.count()\nx.count()\n", 2),
        // replaced in an arm
        ("if t:\n    x = x.cache()\nx.count()\nx.count()\n", 2),
        (
            "if t:\n    x.count()\n    x = spark.table('o')\nx.count()\n",
            1,
        ),
        ("if t:\n    x.count()\n    x.cache()\nx.count()\n", 1),
        (
            "if t:\n    x.count()\nelse:\n    x = x.persist()\nx.count()\n",
            2,
        ),
        (
            "if t:\n    x.count()\nelif u:\n    x = x.limit(3)\nx.count()\n",
            2,
        ),
        (
            "if t:\n    x.count()\n    if u:\n        x = x.limit(3)\nx.count()\n",
            2,
        ),
        (
            "if t:\n    x.count()\n    if u:\n        x = x.limit(3)\n    else:\n        x = x.limit(4)\nx.count()\n",
            1,
        ),
        // two flags
        (
            "if t:\n    x.count()\nif u:\n    x = x.cache()\nx.count()\n",
            2,
        ),
        (
            "if t:\n    x.count()\n    x = x.cache()\nif u:\n    x = x.cache()\nx.count()\n",
            1,
        ),
        // every case of the `match` replaces it
        (
            "match t:\n    case 1:\n        x.count()\n        x = x.limit(3)\n    case _:\n        x = x.limit(4)\nx.count()\n",
            1,
        ),
        // the same frame still
        ("if t:\n    x.count()\n    x.unpersist()\nx.count()\n", 2),
        (
            "if t:\n    x.count()\n    x = x.unpersist()\nx.count()\n",
            2,
        ),
        // made of `x` out of sight
        ("if t:\n    x.count()\n    x = clean(x)\nx.count()\n", 2),
        ("if t:\n    x.count()\n    x = clean([x])\nx.count()\n", 2),
        (
            "if t:\n    x.count()\n    y = clean(x)\n    x = y.limit(3)\nx.count()\n",
            2,
        ),
        (
            "if t:\n    x.count()\n    x = spark.createDataFrame(x.rdd)\nx.count()\n",
            2,
        ),
        (
            "if t:\n    x.count()\n    x.createOrReplaceTempView('v')\n    x = spark.sql('select 1 from v')\nx.count()\n",
            2,
        ),
        // a function that is not given it
        ("if t:\n    x.count()\n    x = load('p')\nx.count()\n", 1),
        (
            "if t:\n    x.count()\n    x = x.filter(x.k > 1).join(spark.table('o'), 'k')\nx.count()\n",
            1,
        ),
        // a `try`: it may fail before the name is given the new value, or not
        (
            "try:\n    x.count()\n    x = x.cache()\nexcept E:\n    pass\nx.count()\n",
            2,
        ),
        (
            "try:\n    x = x.cache()\nexcept E:\n    x.count()\nx.count()\n",
            2,
        ),
        (
            "try:\n    y = 1\nexcept E:\n    x.count()\n    x = spark.table('o')\nx.count()\n",
            1,
        ),
        // a loop: its body may never run
        ("for i in t:\n    x = x.limit(i)\nx.count()\nx.count()\n", 2),
        (
            "for i in t:\n    x.count()\n    x = spark.table(i)\nx.count()\n",
            1,
        ),
        (
            "for i in t:\n    x.count()\n    if i:\n        x = spark.table(i)\nx.count()\n",
            2,
        ),
        ("while x.count():\n    x = x.limit(3)\nx.count()\n", 2),
        // another function sees any of them
        (
            "if t:\n    x = x.limit(3)\ndef g():\n    x.count()\n    x.count()\n",
            2,
        ),
    ];

    #[test]
    fn reads() {
        for (body, want) in READS {
            let src = format!(
                "from pyspark.sql import SparkSession\nspark = SparkSession.builder.getOrCreate()\nx = spark.table('t')\n{body}"
            );
            with_model(&src, |model| {
                let b = (model.bindings().iter())
                    .position(|b| b.name == "x")
                    .expect("x is bound") as BindingId;
                let name = |u: &crate::UseSite| ExprName {
                    range: u.range,
                    id: "x".into(),
                    ctx: ruff_python_ast::ExprContext::Load,
                    node_index: Default::default(),
                };
                let ways: Vec<Ways> = (model.binding_uses(b))
                    .filter(|u| u.attr.as_deref() == Some("count"))
                    .map(|u| model.reads(&name(u), b).ways)
                    .collect();
                let got = Ways::heaviest(ways.iter().map(|w| (w, 1)));
                assert_eq!(got, *want, "{body}");
            });
        }
    }

    /// `(body, is the first use of `x` one of the first turn only?)`.
    const FIRST_TURN: &[(&str, bool)] = &[
        ("for i in t:\n    x = x.join(spark.table(i))\n", true),
        ("for i in t:\n    x.count()\n", false),
        ("for i in t:\n    x.count()\n    x = spark.table(i)\n", true),
        (
            "for i in t:\n    x.count()\n    if i:\n        x = spark.table(i)\n",
            false,
        ),
        (
            "for i in t:\n    x.count()\n    if i:\n        continue\n    x = spark.table(i)\n",
            false,
        ),
        (
            "for i in t:\n    x.count()\n    try:\n        x = spark.table(i)\n    except E:\n        pass\n",
            false,
        ),
        (
            "for i in t:\n    x.count()\n    for j in i:\n        x = spark.table(j)\n",
            false,
        ),
        (
            "for i in t:\n    for j in i:\n        x.count()\n        x = spark.table(j)\n",
            true,
        ),
        ("for i in t:\n    x.count()\n    x = clean(x)\n", false),
    ];

    #[test]
    fn first_turn() {
        for (body, want) in FIRST_TURN {
            let src = format!(
                "from pyspark.sql import SparkSession\nspark = SparkSession.builder.getOrCreate()\nx = spark.table('t')\n{body}"
            );
            with_model(&src, |model| {
                let b = (model.bindings().iter())
                    .position(|b| b.name == "x")
                    .expect("x is bound") as BindingId;
                let u = model.binding_uses(b).next().expect("used");
                let name = ExprName {
                    range: u.range,
                    id: "x".into(),
                    ctx: ruff_python_ast::ExprContext::Load,
                    node_index: Default::default(),
                };
                assert_eq!(model.reads(&name, b).first_turn, *want, "{body}");
            });
        }
    }

    fn arm(branch: u32, arm: u32, of: u32) -> Arm {
        Arm { branch, arm, of }
    }

    fn ways(any: &[(&[Arm], &[&[Arm]])]) -> Ways {
        let mut out = Ways {
            site: Vec::new(),
            any: Vec::new(),
        };
        for (arms, not) in any {
            out.add(Way::new(arms.to_vec(), not.iter().map(|q| q.to_vec())));
        }
        out
    }

    /// Alternatives that together leave nothing out are one again.
    #[test]
    fn alternatives_join() {
        let (f, g, h) = (arm(0, 0, 2), arm(1, 0, 2), arm(2, 0, 3));
        let every = ways(&[(&[], &[])]);
        // (alternatives, the same ways)
        let cases: &[(Ways, Ways)] = &[
            (ways(&[(&[f], &[]), (&[], &[&[f]])]), every.clone()),
            (ways(&[(&[], &[&[f]]), (&[f], &[])]), every.clone()),
            (
                ways(&[(&[f, g], &[]), (&[g], &[&[f]])]),
                ways(&[(&[g], &[])]),
            ),
            // a weaker condition than the one left out
            (ways(&[(&[f], &[]), (&[], &[&[f, g]])]), every.clone()),
            // both arms of an `if` with an `else`; two of three ways are not all
            (ways(&[(&[f], &[]), (&[arm(0, 1, 2)], &[])]), every.clone()),
            (
                ways(&[(&[h], &[]), (&[arm(2, 1, 3)], &[])]),
                Ways {
                    site: Vec::new(),
                    any: vec![
                        Way::new(vec![h], []).unwrap(),
                        Way::new(vec![arm(2, 1, 3)], []).unwrap(),
                    ],
                },
            ),
            (ways(&[(&[f], &[]), (&[f, g], &[])]), ways(&[(&[f], &[])])),
            // not alike in the rest: two alternatives stay
            (
                ways(&[(&[f], &[&[g]]), (&[], &[&[f], &[h]])]),
                Ways {
                    site: Vec::new(),
                    any: vec![
                        Way::new(vec![f], [vec![g]]).unwrap(),
                        Way::new(vec![], [vec![f], vec![h]]).unwrap(),
                    ],
                },
            ),
        ];
        for (i, (got, want)) in cases.iter().enumerate() {
            assert_eq!(got, want, "case {i}");
        }
        assert_eq!(Way::new(vec![f, arm(0, 1, 2)], []), None);
        assert_eq!(Way::new(vec![f, g], [vec![f]]), None);
    }

    #[test]
    fn heaviest_with_ways_left_out() {
        let (f, g) = (arm(0, 0, 2), arm(1, 0, 2));
        let on = |arms: &[Arm]| ways(&[(arms, &[])]);
        let not = |q: &[&[Arm]]| ways(&[(&[], q)]);
        // (sites, the most on one way)
        let cases: &[(&[Ways], u32)] = &[
            (&[on(&[f]), not(&[&[f]])], 1),
            (&[on(&[f]), not(&[&[f]]), not(&[&[f]])], 2),
            (&[on(&[f]), on(&[g]), not(&[&[g]])], 2),
            (&[on(&[f]), on(&[g]), not(&[&[f], &[g]])], 2),
            // an `if` with an `else`: no way leaves both arms out
            (&[not(&[&[f], &[arm(0, 1, 2)]]), on(&[f])], 1),
            (&[not(&[&[arm(2, 0, 3)], &[arm(2, 1, 3)]])], 1),
            (&[], 0),
        ];
        for (sites, want) in cases {
            let got = Ways::heaviest(sites.iter().map(|s| (s, 1)));
            assert_eq!(got, *want, "{sites:?}");
        }
    }

    /// Many branches that all bear on each other: the arms around the sites answer.
    #[test]
    fn heaviest_stays_cheap() {
        let sites: Vec<Ways> = (0..40u32)
            .flat_map(|i| (0..40u32).map(move |j| (i, j)))
            .filter(|(i, j)| i != j)
            .map(|(i, j)| {
                let (a, b) = (arm(i, 0, 2), arm(j, i % 2, 2));
                ways(&[(&[a], &[&[b]])])
            })
            .collect();
        let start = std::time::Instant::now();
        let got = Ways::heaviest(sites.iter().map(|s| (s, 1)));
        assert_eq!(got, sites.len() as u32, "no arm around any of them");
        assert!(start.elapsed().as_secs() < 5, "{:?}", start.elapsed());
    }

    /// Which number a branch has does not matter: not for what joins, nor for the heaviest.
    #[test]
    fn numbers_do_not_matter() {
        let mut seed = 7u32;
        let mut pick = |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 16) % n
        };
        for case in 0..3_000 {
            let mut some = |n: u32| -> Vec<Arm> {
                (0..pick(n + 1))
                    .map(|_| {
                        let b = pick(5);
                        arm(b, pick(2), 2 + b % 2)
                    })
                    .collect()
            };
            let mut sites: Vec<Ways> = Vec::new();
            let mut turned: Vec<Ways> = Vec::new();
            for _ in 0..4 {
                let (a, b) = (some(3), some(2));
                let not: Vec<Vec<Arm>> = (!b.is_empty()).then_some(b).into_iter().collect();
                let mut one = Ways::at(Vec::new());
                one.any = Way::new(a, not).into_iter().collect();
                turned.push(one.clone().renumbered(|b| 9 - b));
                sites.push(one);
            }
            for v in [&mut sites, &mut turned] {
                let (first, second) = (v[0].clone(), v[1].clone());
                v[2].or(&first);
                v[3] = second.then(&v[3]);
            }
            let most = |v: &[Ways]| Ways::heaviest(v.iter().map(|w| (w, 1)));
            assert_eq!(most(&sites), most(&turned), "case {case}: {sites:?}");
        }
    }
}
