//! "What does this name / iterable hold?": the one place that follows a name back to
//! the value(s) it was bound to.
//!
//! A lookup is driven by ONE policy, [`Hops`]: every binding that reaches a name counts
//! (an if/else-bound name holds two values), a binding holds its value only when the name
//! really has it ([`SemanticModel::held_value`]: assignments, annotated assignments,
//! walrus, literal unpacking, cache markers), and at most [`NAME_HOPS`] names are
//! followed in a row. Every lookup has the same cycle guard: a binding whose value is the
//! use itself (`x = x` in a loop) holds no known value; longer cycles (`x = x + 1`,
//! `a = b; b = a`) end on the hop budget.
//!
//! ```text
//! model.hop(e, h)        // one name hop: the value of every reaching binding (Reached)
//! model.hop_one(e, h)    // exactly one reaching binding with a held value
//! model.value_of(e, h)   // follow names bound once while possible; where it stopped
//! model.values_of(e, h)  // every path's final value (None: some path holds unknown)
//! model.known_values(e, h) / dicts_of(e, h)  // the paths that hold a value + complete
//! model.items_of(e, h)   // literal list/tuple/set items (spreads followed), dict keys,
//!                        // `.items()` pairs, `.keys()` / `.values()`
//! model.for_items(b, h)  // the loop target + constant items a for-loop binding takes
//! model.item_count(e, h)  // how many items a container holds: exact / at most /
//!                        // unknown, later stores and removals counted (Count)
//! model.iterable_of(b)   // the iterable a loop / comprehension variable walks
//! model.stores(b)        // what was put into the container `b` holds, later
//!                        // (`b.append(v)`, `b[k] = v`, `b += v`)
//! ```
//!
//! Callers that walk method chains between names (`w = df.write; w.mode(..)`) keep
//! their walk and spend the same budget through [`SemanticModel::hop_one`]; a later
//! question ("does this depend on the loop variable / a parameter?") reuses a [`Hops`]
//! the same way.

use ruff_python_ast::{self as ast, Expr};
use ruff_text_size::{Ranged, TextRange, TextSize};

use crate::model::{BindingId, BindingKind, SemanticModel};
use crate::returns::{self, Items as BuiltinItems};

/// How many names a lookup follows in a row (`a = b; b = c; c = [..]`).
pub const NAME_HOPS: u32 = 4;

/// Container methods that take values out of the receiver in place
/// (`rows.pop()`): what the container holds afterwards is at most its items.
pub const CONTAINER_REMOVERS: &[&str] = &["pop", "remove", "clear", "discard", "popitem"];

/// Container methods that put a value into the receiver in place (`rows.append(x)`).
pub const CONTAINER_MUTATORS: &[&str] = &[
    "append",
    "extend",
    "add",
    "update",
    "insert",
    "appendleft",
    "setdefault",
];

/// How a store puts a value into a container in place.
#[derive(Debug, Clone, Copy)]
pub enum Put<'a> {
    /// `x[key] = value` (a direct assignment target).
    Item { key: &'a Expr, value: &'a Expr },
    /// `x[key] += value`.
    ItemAug { key: &'a Expr, value: &'a Expr },
    /// `x += value`.
    Aug { value: &'a Expr },
    /// `x.method(..)` with a [`CONTAINER_MUTATORS`] method.
    Call {
        method: &'static str,
        call: &'a ast::ExprCall,
    },
}

/// One in-place store into the container a name holds (`rows.append(r)`,
/// `d[k] = v`, `acc += part`), recorded by the model builder.
#[derive(Debug, Clone, Copy)]
pub struct Store<'a> {
    /// The container name as written (an `Expr::Name`: a use of the binding stored
    /// into).
    pub container: &'a Expr,
    pub put: Put<'a>,
}

impl<'a> Store<'a> {
    /// Every expression the store puts in: the assigned / added value, or each
    /// argument (positional and keyword) of the mutator call.
    pub fn values(&self) -> Vec<&'a Expr> {
        match self.put {
            Put::Item { value, .. } | Put::ItemAug { value, .. } | Put::Aug { value } => {
                vec![value]
            }
            Put::Call { call, .. } => call
                .arguments
                .args
                .iter()
                .chain(call.arguments.keywords.iter().map(|k| &k.value))
                .collect(),
        }
    }
}

/// The hop policy: every binding that reaches a name counts (an if/else-bound name
/// holds two values), a binding holds its value only when the name really has it
/// (`x = v`, `x: T = v`, `(x := v)`, `a, b = 1, 2` → `b` holds `2`, a cache marker;
/// not `with v as x`), and at most [`NAME_HOPS`] names are followed in a row. The
/// value is a budget cursor: walkers that follow names between other steps (method
/// chains, nested conditions) carry it along and spend it through
/// [`SemanticModel::hop`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hops {
    left: u32,
}

impl Hops {
    /// A fresh budget.
    pub const DEFAULT: Hops = Hops { left: NAME_HOPS };

    /// The budget for following collected driver data (rows pulled by `collect()` /
    /// `toPandas()`) back to its pull: such data is typically reshaped through a few
    /// more local names (rows -> ids -> id list) than a frame or a setting, so six names
    /// in a row are followed instead of four. Same hop policy, larger budget.
    pub const DRIVER_DATA: Hops = Hops { left: 6 };

    /// No names at all: a walk on this budget stops at the first name (syntax only).
    pub const NONE: Hops = Hops { left: 0 };

    /// One name: a walk on this budget crosses the first name it meets and stops at
    /// the next (a temp name in a loop body, [`crate::fold`]).
    pub const ONE: Hops = Hops { left: 1 };

    /// Names that may still be followed.
    pub const fn left(&self) -> u32 {
        self.left
    }

    /// One less (none left stays none).
    pub(crate) fn spent(self) -> Self {
        Hops {
            left: self.left.saturating_sub(1),
        }
    }
}

impl Default for Hops {
    fn default() -> Self {
        Hops::DEFAULT
    }
}

/// One binding reached by a name hop and the value it holds (`None`: a parameter, a
/// loop target, an import, a cycle, a binding the guard refuses).
#[derive(Debug, Clone, Copy)]
pub struct Reached<'a> {
    pub binding: BindingId,
    pub value: Option<&'a Expr>,
}

/// One item an iterable yields.
#[derive(Debug, Clone, Copy)]
pub enum Item<'e> {
    /// A list / tuple / set element, a dict key or value.
    Value(&'e Expr),
    /// A `(key, value)` pair of `d.items()`.
    Pair(&'e Expr, &'e Expr),
}

impl<'e> Item<'e> {
    /// The item as a `(k, v)` pair: a `.items()` pair or a 2-tuple literal.
    pub fn pair(&self) -> Option<(&'e Expr, &'e Expr)> {
        match *self {
            Item::Pair(k, v) => Some((k, v)),
            Item::Value(Expr::Tuple(t)) if t.elts.len() == 2 => Some((&t.elts[0], &t.elts[1])),
            Item::Value(_) => None,
        }
    }
}

/// The items of a constant iterable.
#[derive(Debug, Clone, Default)]
pub struct Items<'e> {
    pub items: Vec<Item<'e>>,
    /// Every item is known (no spread or path that could not be followed).
    pub complete: bool,
}

/// How many items a container holds ([`SemanticModel::item_count`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Count {
    /// Exactly this many, on every path.
    Exact(u64),
    /// At most this many (paths that differ, a set that may merge equal items).
    AtMost(u64),
    /// Not known: some path holds something else, an unknown spread, or a store
    /// that is not written out or may run more than once (in a loop or function the
    /// container was not bound in).
    Unknown,
}

impl Count {
    /// The upper bound, when there is one.
    pub fn at_most(self) -> Option<u64> {
        match self {
            Count::Exact(n) | Count::AtMost(n) => Some(n),
            Count::Unknown => None,
        }
    }

    /// The count, when it is exact.
    pub fn exact(self) -> Option<u64> {
        match self {
            Count::Exact(n) => Some(n),
            _ => None,
        }
    }

    /// The count of a value reached on one of several paths: the largest bound,
    /// exact only when every path agrees.
    fn or(self, other: Count) -> Count {
        match (self, other) {
            (Count::Exact(a), Count::Exact(b)) if a == b => Count::Exact(a),
            (a, b) => match (a.at_most(), b.at_most()) {
                (Some(a), Some(b)) => Count::AtMost(a.max(b)),
                _ => Count::Unknown,
            },
        }
    }

    /// The items of `self` followed by those of `other`.
    fn plus(self, other: Count) -> Count {
        match (self, other) {
            (Count::Exact(a), Count::Exact(b)) => Count::Exact(a.saturating_add(b)),
            (a, b) => match (a.at_most(), b.at_most()) {
                (Some(a), Some(b)) => Count::AtMost(a.saturating_add(b)),
                _ => Count::Unknown,
            },
        }
    }

    /// The shorter of two iterables walked together (`zip`).
    fn shortest(self, other: Count) -> Count {
        match (self, other) {
            (Count::Exact(a), Count::Exact(b)) => Count::Exact(a.min(b)),
            (a, b) => match (a.at_most(), b.at_most()) {
                (Some(a), Some(b)) => Count::AtMost(a.min(b)),
                _ => Count::Unknown,
            },
        }
    }

    /// At most as many (a set or `set(..)` may merge equal items).
    fn loose(self) -> Count {
        match self {
            Count::Exact(n) => Count::AtMost(n),
            c => c,
        }
    }
}

/// How an iteration sees a container's entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum View {
    /// Iterating the container itself (elements, dict keys).
    Iter,
    /// `d.items()`.
    Items,
    /// `d.keys()`.
    Keys,
    /// `d.values()`.
    Values,
}

impl View {
    /// Push the item a dict entry `k: v` gives under this view.
    fn push<'e>(self, k: &'e Expr, v: &'e Expr, out: &mut Items<'e>) {
        out.items.push(match self {
            View::Items => Item::Pair(k, v),
            View::Iter | View::Keys => Item::Value(k),
            View::Values => Item::Value(v),
        });
    }
}

impl<'a> SemanticModel<'a> {
    /// The value binding `b` holds: what an assignment, annotated assignment, walrus,
    /// unpacking of a literal (`a, b = 1, 2`) or cache marker gave the name. `None` for
    /// parameters, loop / with / except targets, imports, definitions and unpacking
    /// of anything but a literal of the same length.
    pub fn held_value(&self, b: BindingId) -> Option<&'a Expr> {
        let binding = self.binding(b);
        match binding.kind {
            BindingKind::Assign
            | BindingKind::AnnAssign
            | BindingKind::Walrus
            | BindingKind::CacheMarker => binding.value,
            _ => None,
        }
    }

    /// Whether the container binding `b` holds is filled in place later: a
    /// [`CONTAINER_MUTATORS`] call on the name (`rows.append(x)`) or an item
    /// assignment (`d[k] = v`, `d[k] += v`). Its literal value is then only the
    /// start (`rows = []`), not what the name holds.
    pub fn mutated(&self, b: BindingId) -> bool {
        self.binding_uses(b).any(|u| {
            (u.called
                && u.attr
                    .as_deref()
                    .is_some_and(|a| CONTAINER_MUTATORS.contains(&a)))
                || self.item_stores.contains(&u.range.start())
        })
    }

    /// The in-place stores into the container binding `b` holds, in source order:
    /// those made through a use `b` reaches (`rows = []` then `rows.append(r)`; an
    /// append before the binding, or to another binding of the name, does not count).
    pub fn stores(&self, b: BindingId) -> impl Iterator<Item = &Store<'a>> {
        self.binding_uses(b)
            .filter_map(|u| self.stores.get(&u.range.start()))
    }

    /// The stores into the container binding `b` holds that are written before `at`, in
    /// source order, and whether they are everything that was done to it: no removal, no
    /// store that is not recorded, none further down that runs before `at` all the same (in
    /// a loop around both, in another function). Stores in a branch that excludes `at` are
    /// left out. While the model is being built the uses after the current statement are
    /// not known: the stores walked so far are given, and a container that is touched at
    /// all is never complete.
    pub(crate) fn stores_before(&self, b: BindingId, at: TextSize) -> (Vec<&Store<'a>>, bool) {
        let start = |s: &Store| s.container.range().start();
        let reached =
            |s: &&Store| matches!(s.container, Expr::Name(n) if self.reaching(n).contains(&b));
        let mut found: Vec<&Store<'a>> = if self.uses_final {
            self.stores(b).collect()
        } else {
            self.stores.values().filter(reached).collect()
        };
        if found.is_empty() && self.uses_final && !self.touched(b) {
            return (found, true);
        }
        found.retain(|s| !self.mutually_exclusive(start(s), at));
        found.sort_by_key(|s| start(s));
        let runs_first = |s: &Store| {
            self.function_scope_at(start(s)) != self.function_scope_at(at)
                || (self.loops_at(start(s)).iter()).any(|l| l.contains_in_body(at))
        };
        let later = found.iter().any(|s| start(s) >= at && runs_first(s));
        found.retain(|s| start(s) < at);
        (found, !later && !self.touched(b))
    }

    /// Something other than a recorded store changes the container binding `b` holds (a
    /// removal, `d[k] += v` on a slice). Any store at all while the model is being built.
    fn touched(&self, b: BindingId) -> bool {
        if !self.uses_final {
            let binding = self.binding(b);
            let key = (binding.range, binding.kind);
            let counts = self.prior.stored_counts.as_ref();
            return counts.is_none_or(|m| m.contains_key(&key));
        }
        self.binding_uses(b).any(|u| {
            let at = u.range.start();
            !self.stores.contains_key(&at)
                && (self.item_stores.contains(&at)
                    || (u.called
                        && u.attr.as_deref().is_some_and(|a| {
                            CONTAINER_MUTATORS.contains(&a) || CONTAINER_REMOVERS.contains(&a)
                        })))
        })
    }

    /// The code at `a` ran whenever the code at `b`, further down, does: the same function,
    /// no branch and no loop around `a` that is not around `b` too.
    pub(crate) fn runs_with(&self, a: TextSize, b: TextSize) -> bool {
        self.function_scope_at(a) == self.function_scope_at(b)
            && self.ways_to(a).whenever(&self.ways_to(b))
            && self.loops_at(a).iter().all(|l| l.contains_in_body(b))
    }

    /// For an augmented assignment binding (`acc += part`): the target as read (a
    /// name reaching its earlier value) and the value added.
    pub fn augmented(&self, b: BindingId) -> Option<(&'a Expr, &'a Expr)> {
        let binding = self.binding(b);
        if binding.kind != BindingKind::AugAssign {
            return None;
        }
        match self.stores.get(&binding.range.start())? {
            Store {
                container,
                put: Put::Aug { value },
            } => Some((container, value)),
            _ => None,
        }
    }

    /// The iterable a loop or comprehension variable binding walks: the `for`
    /// loop's iterable, or the iterable of the comprehension generator whose target
    /// binds it (`y` of `[.. for x in xs for y in x]` walks `x`). `None` for any other
    /// binding.
    pub fn iterable_of(&self, b: BindingId) -> Option<&'a Expr> {
        let binding = self.binding(b);
        if !matches!(
            binding.kind,
            BindingKind::LoopVar | BindingKind::ComprehensionVar
        ) {
            return None;
        }
        let node = self.loop_nodes.get(&binding.stmt_range)?;
        node.targets
            .iter()
            .zip(&node.iters)
            .find(|(t, _)| t.range().contains_range(binding.range))
            .map(|(_, it)| *it)
    }

    /// One name hop: every binding that reaches `e` (a name) with the value it holds.
    /// `None` when `e` is no name, the budget is spent or no binding reaches it.
    pub fn hop(&self, e: &Expr, h: Hops) -> Option<(Vec<Reached<'a>>, Hops)> {
        let Expr::Name(n) = e else { return None };
        if h.left == 0 {
            return None;
        }
        let reaching = self.reaching(n);
        if reaching.is_empty() {
            return None;
        }
        let out = reaching
            .iter()
            .map(|&b| Reached {
                binding: b,
                value: self.held_value(b).filter(|v| v.range() != n.range),
            })
            .collect();
        Some((out, h.spent()))
    }

    /// One name hop to the value of the only binding reaching `e`.
    pub fn hop_one(&self, e: &Expr, h: Hops) -> Option<(&'a Expr, Hops)> {
        match self.hop(e, h)? {
            (r, h) if r.len() == 1 => Some((r[0].value?, h)),
            _ => None,
        }
    }

    /// `e` followed through names while exactly one binding with a held value reaches
    /// them: the expression where it stopped (a name when it could not go on).
    pub fn value_of<'e>(&self, e: &'e Expr, h: Hops) -> &'e Expr
    where
        'a: 'e,
    {
        self.value_hops(e, h).0
    }

    /// [`Self::value_of`] plus the budget left there.
    pub fn value_hops<'e>(&self, mut e: &'e Expr, mut h: Hops) -> (&'e Expr, Hops)
    where
        'a: 'e,
    {
        while let Some((v, h2)) = self.hop_one(e, h) {
            e = v;
            h = h2;
        }
        (e, h)
    }

    /// The final value on every path through names (`e` itself when it is no name);
    /// `None` when some path ends in a name that holds no known value.
    pub fn values_of<'e>(&self, e: &'e Expr, h: Hops) -> Option<Vec<&'e Expr>>
    where
        'a: 'e,
    {
        let (values, complete) = self.known_values(e, h);
        complete.then(|| values.into_iter().map(|(v, _)| v).collect())
    }

    /// The final values of the paths through names that end in a held value, with
    /// the budget left there, and whether every path did.
    pub fn known_values<'e>(&self, e: &'e Expr, h: Hops) -> (Vec<(&'e Expr, Hops)>, bool)
    where
        'a: 'e,
    {
        let mut out = Vec::new();
        let complete = self.values_into(e, h, &mut out);
        (out, complete)
    }

    fn values_into<'e>(&self, e: &'e Expr, h: Hops, out: &mut Vec<(&'e Expr, Hops)>) -> bool
    where
        'a: 'e,
    {
        if !matches!(e, Expr::Name(_)) {
            out.push((e, h));
            return true;
        }
        let Some((reached, h)) = self.hop(e, h) else {
            return false;
        };
        let mut complete = true;
        for r in reached {
            complete &= r.value.is_some_and(|v| self.values_into(v, h, out));
        }
        complete
    }

    /// The dict literals `e` holds on the paths that hold one, and whether every path
    /// did (`config(map=SETTINGS)` with `SETTINGS` bound in an if/else: both dicts).
    pub fn dicts_of<'e>(&self, e: &'e Expr, h: Hops) -> (Vec<&'e ast::ExprDict>, bool)
    where
        'a: 'e,
    {
        let (values, mut complete) = self.known_values(e, h);
        let mut out = Vec::new();
        for (v, _) in values {
            match v {
                Expr::Dict(d) => out.push(d),
                _ => complete = false,
            }
        }
        (out, complete)
    }

    /// The items iterating `e` yields, when they are written out: list / tuple / set
    /// literals (`*spread` items followed), dict literals (keys), `d.items()` (pairs),
    /// `d.keys()`, `d.values()`, through names under `h`, on every path that holds
    /// one, plus what later stores put into a named container ([`Self::stores`]:
    /// `append` / `add` / `insert` / `setdefault` items, `extend` / `update`
    /// iterables, `d[k] = v` on a dict literal). `None` when no path does;
    /// `complete` is false when some path does not or an item is not written out
    /// (an unknown `*spread`, a `**` entry, a store of unknown items).
    pub fn items_of<'e>(&self, e: &'e Expr, h: Hops) -> Option<Items<'e>>
    where
        'a: 'e,
    {
        let mut items = Items {
            items: Vec::new(),
            complete: true,
        };
        self.items_into(e, h, &mut items).then_some(items)
    }

    fn items_into<'e>(&self, e: &'e Expr, h: Hops, out: &mut Items<'e>) -> bool
    where
        'a: 'e,
    {
        let (values, complete) = self.known_values(e, h);
        out.complete &= complete;
        let mut any = false;
        // Spreads and `.items()` receivers get the budget left on their path.
        for (v, inner) in values {
            let ok = self.iterable_into(v, inner, out);
            out.complete &= ok;
            any |= ok;
        }
        if any {
            // `rows = [a]` then `rows.append(b)`: the literal is only the start.
            self.stored_into(e, h, View::Iter, out);
        }
        any
    }

    /// The items stores add to the containers `e`'s paths hold (see
    /// [`Self::stores`]), as `view` sees them; a store whose items are not written
    /// out (or a mutation not recorded as a store) makes `out` incomplete.
    fn stored_into<'e>(&self, e: &'e Expr, h: Hops, view: View, out: &mut Items<'e>)
    where
        'a: 'e,
    {
        let Some((reached, h)) = self.hop(e, h) else {
            return;
        };
        for r in reached {
            let Some(v) = r.value else { continue };
            self.binding_stored_into(r.binding, v, h, view, out);
            if matches!(v, Expr::Name(_)) {
                self.stored_into(v, h, view, out);
            }
        }
    }

    fn binding_stored_into<'e>(
        &self,
        b: BindingId,
        held: &'e Expr,
        h: Hops,
        view: View,
        out: &mut Items<'e>,
    ) where
        'a: 'e,
    {
        for u in self.binding_uses(b) {
            let at = u.range.start();
            let Some(s) = self.stores.get(&at) else {
                // An unrecorded store, or a removal (`rows.pop()`): the written-out
                // items are no longer exactly what the container holds.
                if self.item_stores.contains(&at)
                    || (u.called
                        && u.attr.as_deref().is_some_and(|a| {
                            CONTAINER_MUTATORS.contains(&a) || CONTAINER_REMOVERS.contains(&a)
                        }))
                {
                    out.complete = false;
                }
                continue;
            };
            let known = match (s.put, view) {
                (Put::Call { method, call }, _) if call.arguments.keywords.is_empty() => {
                    let args = &call.arguments.args[..];
                    let pos = |i: usize| args.get(i).filter(|a| !a.is_starred_expr());
                    match (view, method, args.len()) {
                        (View::Iter, "append" | "appendleft" | "add", 1) => {
                            pos(0).map(|v| out.items.push(Item::Value(v))).is_some()
                        }
                        (View::Iter, "insert", 2) => {
                            pos(1).map(|v| out.items.push(Item::Value(v))).is_some()
                        }
                        (View::Iter, "setdefault", 1 | 2) => {
                            pos(0).map(|k| out.items.push(Item::Value(k))).is_some()
                        }
                        (View::Iter, "extend" | "update", 1) => {
                            pos(0).is_some_and(|x| self.items_into(x, h, out))
                        }
                        (_, "setdefault", 2) => match (pos(0), pos(1)) {
                            (Some(k), Some(v)) => {
                                view.push(k, v, out);
                                true
                            }
                            _ => false,
                        },
                        (_, "update", 1) => {
                            let (dicts, complete) = match pos(0) {
                                Some(x) => self.dicts_of(x, h),
                                None => (Vec::new(), false),
                            };
                            for d in &dicts {
                                for it in &d.items {
                                    match &it.key {
                                        Some(k) => view.push(k, &it.value, out),
                                        None => out.complete = false,
                                    }
                                }
                            }
                            complete && !dicts.is_empty()
                        }
                        _ => false,
                    }
                }
                // `d[k] = v` adds a key to a dict literal (on a list it replaces an
                // element: unknown).
                (Put::Item { key, value }, _) if matches!(held, Expr::Dict(_)) => {
                    match view {
                        View::Iter => out.items.push(Item::Value(key)),
                        _ => view.push(key, value, out),
                    }
                    true
                }
                _ => false,
            };
            out.complete &= known;
        }
    }

    /// The items of one value (no name): false when it is no written-out iterable.
    fn iterable_into<'e>(&self, v: &'e Expr, inner: Hops, out: &mut Items<'e>) -> bool
    where
        'a: 'e,
    {
        match v {
            Expr::List(ast::ExprList { elts, .. })
            | Expr::Tuple(ast::ExprTuple { elts, .. })
            | Expr::Set(ast::ExprSet { elts, .. }) => {
                for x in elts {
                    match x {
                        Expr::Starred(st) => {
                            if !self.items_into(&st.value, inner, out) {
                                out.complete = false;
                            }
                        }
                        x => out.items.push(Item::Value(x)),
                    }
                }
            }
            Expr::Dict(d) => {
                for it in &d.items {
                    match &it.key {
                        Some(k) => out.items.push(Item::Value(k)),
                        None => out.complete = false,
                    }
                }
            }
            Expr::Call(c) if c.arguments.is_empty() => {
                let Expr::Attribute(a) = &*c.func else {
                    return false;
                };
                let method = a.attr.as_str();
                if !matches!(method, "items" | "keys" | "values") {
                    return false;
                }
                let (dicts, complete) = self.dicts_of(&a.value, inner);
                if dicts.is_empty() {
                    return false;
                }
                out.complete &= complete;
                let view = match method {
                    "items" => View::Items,
                    "keys" => View::Keys,
                    _ => View::Values,
                };
                for d in dicts {
                    for it in &d.items {
                        let Some(k) = &it.key else {
                            out.complete = false;
                            continue;
                        };
                        view.push(k, &it.value, out);
                    }
                }
                // `d[k] = v` / `d.update({..})` after the literal.
                self.stored_into(&a.value, inner, view, out);
            }
            _ => return false,
        }
        true
    }

    /// How many items the container `e` holds: list / tuple / set / dict literals
    /// (`*spread` / `**spread` parts followed), `d.items()` / `.keys()` /
    /// `.values()`, `enumerate` / `sorted` / `reversed` / `list` / `tuple` / `set` /
    /// `iter` / `zip` (the shortest) and comprehensions without `if` (their first
    /// iterable), through names on every reaching binding: the largest, exact only
    /// when every path agrees. What later stores put into a named container counts
    /// too ([`Self::stores`]: `rows = []` then `rows.append(r)` holds at most one
    /// row); a store not written out, or one that may run more than once (inside a
    /// loop or a function the container was not bound in), makes it unknown, a
    /// removal (`rows.pop()`) makes it "at most". [`Count::Unknown`] for anything
    /// else (`range(n)`, call results, parameters).
    pub fn item_count(&self, e: &Expr, h: Hops) -> Count {
        let elts = |elts: &[Expr]| -> Count {
            let mut n = Count::Exact(0);
            for x in elts {
                n = n.plus(match x {
                    Expr::Starred(st) => self.item_count(&st.value, h),
                    _ => Count::Exact(1),
                });
            }
            n
        };
        match e {
            Expr::List(l) => elts(&l.elts),
            Expr::Tuple(t) => elts(&t.elts),
            Expr::Set(st) => elts(&st.elts).loose(),
            Expr::Dict(d) => {
                let mut n = Count::Exact(0);
                for it in &d.items {
                    n = n.plus(match &it.key {
                        Some(_) => Count::Exact(1),
                        // Keys of a `**spread` may repeat the dict's own.
                        None => self.item_count(&it.value, h).loose(),
                    });
                }
                n
            }
            Expr::Name(_) => {
                let Some((reached, h)) = self.hop(e, h) else {
                    return Count::Unknown;
                };
                let mut acc: Option<Count> = None;
                for r in reached {
                    let c = match r.value {
                        Some(v) => self
                            .item_count(v, h)
                            .plus(self.stored_count(r.binding, v, h)),
                        None => Count::Unknown,
                    };
                    acc = Some(acc.map_or(c, |a| a.or(c)));
                }
                acc.unwrap_or(Count::Unknown)
            }
            Expr::Call(c) => self.call_count(c, h),
            Expr::ListComp(ast::ExprListComp { generators, .. })
            | Expr::SetComp(ast::ExprSetComp { generators, .. })
            | Expr::Generator(ast::ExprGenerator { generators, .. }) => match generators.first() {
                Some(g) if g.ifs.is_empty() => {
                    let n = self.item_count(&g.iter, h);
                    if matches!(e, Expr::SetComp(_)) {
                        n.loose()
                    } else {
                        n
                    }
                }
                _ => Count::Unknown,
            },
            _ => Count::Unknown,
        }
    }

    /// [`Self::item_count`] of a call: builtin wrappers keep their argument's items
    /// (`zip` the shortest), `x.items()` / `.keys()` / `.values()` those of `x`.
    fn call_count(&self, c: &ast::ExprCall, h: Hops) -> Count {
        // The builtin table's items column.
        let items = self
            .qualified_name(&c.func)
            .map_or(BuiltinItems::No, |q| returns::items_of(&q));
        let first = || {
            c.arguments
                .args
                .first()
                .map_or(Count::Unknown, |a| self.item_count(a, h))
        };
        match items {
            BuiltinItems::Keep | BuiltinItems::KeepIter | BuiltinItems::Pairs => return first(),
            BuiltinItems::Loose => return first().loose(),
            BuiltinItems::Shortest => {
                return c
                    .arguments
                    .args
                    .iter()
                    .map(|a| self.item_count(a, h))
                    .reduce(Count::shortest)
                    .unwrap_or(Count::Unknown);
            }
            BuiltinItems::No | BuiltinItems::Reduce => {}
        }
        match &*c.func {
            Expr::Attribute(a) if matches!(a.attr.as_str(), "items" | "keys" | "values") => {
                self.item_count(&a.value, h)
            }
            _ => Count::Unknown,
        }
    }

    /// How many items the stores after binding `b` (holding `held`) add
    /// ([`Self::item_count`]): "at most" once there is any store or removal, since
    /// it may sit in a branch.
    fn stored_count(&self, b: BindingId, held: &Expr, h: Hops) -> Count {
        let binding = self.binding(b);
        if !self.uses_final {
            // Mid-walk (a binding's type is inferred when it is bound): the uses
            // after this statement are not known yet, so ask pass 1's finished model.
            return match &self.prior.stored_counts {
                Some(counts) => counts
                    .get(&(binding.range, binding.kind))
                    .copied()
                    .unwrap_or(Count::Exact(0)),
                None => Count::Unknown,
            };
        }
        let bound = binding.range.start();
        let mut n = Count::Exact(0);
        let mut any = false;
        for u in self.binding_uses(b) {
            let at = u.range.start();
            let method = u.attr.as_deref().filter(|_| u.called);
            let Some(s) = self.stores.get(&at) else {
                if self.item_stores.contains(&at)
                    || method.is_some_and(|m| CONTAINER_MUTATORS.contains(&m))
                {
                    return Count::Unknown;
                }
                any |= method.is_some_and(|m| CONTAINER_REMOVERS.contains(&m));
                continue;
            };
            // `for r in data: rows.append(r)`: as many as the loop runs.
            if self.runs_since(at, bound).repeats()
                || self.function_scope_at(at) != self.function_scope_at(bound)
            {
                return Count::Unknown;
            }
            any = true;
            n = n.plus(match s.put {
                Put::Call { method, call } if call.arguments.keywords.is_empty() => {
                    let args = &call.arguments.args[..];
                    if args.iter().any(Expr::is_starred_expr) {
                        return Count::Unknown;
                    }
                    match (method, args.len()) {
                        ("append" | "appendleft", 1) | ("insert", 2) => Count::Exact(1),
                        ("add", 1) | ("setdefault", 1 | 2) => Count::AtMost(1),
                        ("extend", 1) => self.item_count(&args[0], h),
                        ("update", 1) => self.item_count(&args[0], h).loose(),
                        _ => Count::Unknown,
                    }
                }
                // `d[k] = v` adds a key to a dict (or replaces one); on a list it
                // replaces an element (a slice store may resize it).
                Put::Item { key, .. } | Put::ItemAug { key, .. } => match (held, key) {
                    (_, Expr::Slice(_)) => Count::Unknown,
                    (Expr::Dict(_), _) if matches!(s.put, Put::Item { .. }) => Count::AtMost(1),
                    _ => Count::Exact(0),
                },
                _ => Count::Unknown,
            });
        }
        if any { n.loose() } else { n }
    }

    /// [`Self::stored_count`] of every binding holding a value that some store or
    /// removal touches, by target range and kind (carried into pass 2, see
    /// [`crate::model::Prior`]).
    pub(crate) fn stored_counts(&self) -> rustc_hash::FxHashMap<(TextRange, BindingKind), Count> {
        let mut out = rustc_hash::FxHashMap::default();
        for (i, binding) in self.bindings.iter().enumerate() {
            let b = i as BindingId;
            let Some(held) = self.held_value(b) else {
                continue;
            };
            let touched = self.binding_uses(b).any(|u| {
                self.stores.contains_key(&u.range.start())
                    || self.item_stores.contains(&u.range.start())
                    || (u.called
                        && u.attr.as_deref().is_some_and(|a| {
                            CONTAINER_MUTATORS.contains(&a) || CONTAINER_REMOVERS.contains(&a)
                        }))
            });
            if touched {
                out.insert(
                    (binding.range, binding.kind),
                    self.stored_count(b, held, Hops::DEFAULT),
                );
            }
        }
        out
    }

    /// For a `for` loop variable binding: the loop's whole target and the items its
    /// iterable yields (see [`Self::items_of`]).
    pub fn for_items(&self, b: BindingId, h: Hops) -> Option<(&'a Expr, Items<'a>)> {
        let (target, iter) = self.for_loop_of(b)?;
        Some((target, self.items_of(iter, h)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions};
    use ruff_python_ast::visitor::{self, Visitor};

    struct LastName<'a> {
        name: &'a str,
        found: Option<&'a Expr>,
    }
    impl<'a> Visitor<'a> for LastName<'a> {
        fn visit_expr(&mut self, e: &'a Expr) {
            if let Expr::Name(n) = e
                && n.id.as_str() == self.name
                && n.ctx.is_load()
            {
                self.found = Some(e);
            }
            visitor::walk_expr(self, e);
        }
    }

    /// Builds the model of `src` and calls `f` with the last load of `name`.
    fn at<R>(src: &str, name: &str, f: impl FnOnce(&SemanticModel, &Expr) -> R) -> R {
        let module = ruff_python_parser::parse_module(src)
            .expect("valid source")
            .into_syntax();
        let model = crate::build_model(
            &module,
            TextSize::of(src),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let mut v = LastName { name, found: None };
        v.visit_body(&module.body);
        f(&model, v.found.expect("name used"))
    }

    fn text(src: &str, e: &Expr) -> String {
        src[usize::from(e.start())..usize::from(e.end())].to_string()
    }

    /// (source, name, value_of, values_of, items_of texts)
    type Case = (&'static str, &'static str, &'static str, Texts, Texts);
    type Texts = Option<&'static [&'static str]>;

    /// Binding shapes → what `value_of` / `values_of` / `items_of` answer.
    #[test]
    fn binding_shapes() {
        let h = Hops::DEFAULT;
        let cases: &[Case] = &[
            (
                "x = [1, 2]\nx",
                "x",
                "[1, 2]",
                Some(&["[1, 2]"]),
                Some(&["1", "2"]),
            ),
            (
                "a = b = (1,)\na",
                "a",
                "(1,)",
                Some(&["(1,)"]),
                Some(&["1"]),
            ),
            ("a, b = 1, 2\nb", "b", "2", Some(&["2"]), None),
            ("a, b = f()\nb", "b", "b", None, None),
            ("y = 3\nx = y\nx", "x", "3", Some(&["3"]), None),
            (
                "if c:\n    d = {'a': 1}\nelse:\n    d = {'b': 2}\nd",
                "d",
                "d",
                Some(&["{'a': 1}", "{'b': 2}"]),
                Some(&["'a'", "'b'"]),
            ),
            ("def f(p):\n    p", "p", "p", None, None),
            ("for i in [1, 2]:\n    i", "i", "i", None, None),
            (
                "x = 0\nwhile c:\n    x = x + 1\nx",
                "x",
                "x",
                Some(&["0", "x + 1"]),
                None,
            ),
            (
                "while c:\n    x = x + 1",
                "x",
                "x + 1",
                Some(&["x + 1"]),
                None,
            ),
            ("while c:\n    x = x", "x", "x", None, None),
            ("with open(p) as fh:\n    fh", "fh", "fh", None, None),
            (
                "a, b = [1], [2]\nb",
                "b",
                "[2]",
                Some(&["[2]"]),
                Some(&["2"]),
            ),
            (
                "if c:\n    L = [1]\nelse:\n    L = f()\nL",
                "L",
                "L",
                Some(&["[1]", "f()"]),
                Some(&["1"]),
            ),
            (
                "A = [1]\nB = [*A, 2]\nB",
                "B",
                "[*A, 2]",
                Some(&["[*A, 2]"]),
                Some(&["1", "2"]),
            ),
            (
                "D = {'k': 'v'}\nP = D.items()\nP",
                "P",
                "D.items()",
                Some(&["D.items()"]),
                Some(&["'k':'v'"]),
            ),
            (
                "a = 1\nb = a\nc = b\nd = c\ne = d\nf = e\nf",
                "f",
                "b",
                None,
                None,
            ),
        ];
        for (src, name, value, values, items) in cases {
            at(src, name, |m, e| {
                assert_eq!(text(src, m.value_of(e, h)), *value, "value_of {src:?}");
                let vs = m
                    .values_of(e, h)
                    .map(|v| v.iter().map(|x| text(src, x)).collect::<Vec<_>>());
                assert_eq!(
                    vs.as_deref(),
                    values
                        .map(|v| v.iter().map(|s| s.to_string()).collect::<Vec<_>>())
                        .as_deref(),
                    "values_of {src:?}"
                );
                let it = m.items_of(e, h).map(|i| {
                    i.items
                        .iter()
                        .map(|it| match it {
                            Item::Value(v) => text(src, v),
                            Item::Pair(k, v) => format!("{}:{}", text(src, k), text(src, v)),
                        })
                        .collect::<Vec<_>>()
                });
                assert_eq!(
                    it.as_deref(),
                    items
                        .map(|v| v.iter().map(|s| s.to_string()).collect::<Vec<_>>())
                        .as_deref(),
                    "items_of {src:?}"
                );
            });
        }
    }

    /// Store shapes → the values `stores` finds for the bindings reaching the last
    /// load of the name (order-aware, per binding).
    #[test]
    fn store_shapes() {
        let cases: &[(&str, &str, &[&str])] = &[
            (
                "rows = []\nfor r in xs:\n    rows.append(r)\nrows",
                "rows",
                &["r"],
            ),
            ("d = {}\nd['k'] = v\nd", "d", &["v"]),
            ("d = {}\nd['k'] += v\nd", "d", &["v"]),
            (
                "rows = []\nrows.extend(a, key=c)\nrows",
                "rows",
                &["a", "c"],
            ),
            ("s = set()\ns.add(a)\ns.update(b)\ns", "s", &["a", "b"]),
            ("q = []\nq.insert(0, a)\nq", "q", &["0", "a"]),
            // An append before the binding fills another value.
            ("rows = f()\nrows.append(a)\nrows = []\nrows", "rows", &[]),
            // Through an alias: not followed.
            (
                "rows = []\nother = rows\nother.append(z)\nrows",
                "rows",
                &[],
            ),
            // Not a mutator / not a name receiver.
            (
                "rows = []\nrows.count(a)\nself.rows.append(b)\nrows",
                "rows",
                &[],
            ),
            (
                "if c:\n    rows = []\n    rows.append(a)\nelse:\n    rows = [b]\nrows",
                "rows",
                &["a"],
            ),
            ("x = []\nx += y\nx", "x", &[]),
        ];
        for (src, name, want) in cases {
            at(src, name, |m, e| {
                let Expr::Name(n) = e else { unreachable!() };
                let got: Vec<String> = m
                    .reaching(n)
                    .iter()
                    .flat_map(|b| m.stores(*b).flat_map(|s| s.values()))
                    .map(|v| text(src, v))
                    .collect();
                assert_eq!(got, *want, "stores {src:?}");
            });
        }
    }

    #[test]
    fn augmented_binding() {
        let src = "x = []\nx += y\nx";
        at(src, "x", |m, e| {
            let Expr::Name(n) = e else { unreachable!() };
            let b = m.single_binding(n).expect("aug binding");
            let (target, value) = m.augmented(b).expect("augmented");
            assert_eq!(text(src, value), "y");
            // The target as read reaches the earlier binding, which the `+=` stores into.
            let Expr::Name(target) = target else {
                panic!("a name")
            };
            let [prev] = m.reaching(target) else {
                panic!("one earlier binding")
            };
            assert_eq!(text(src, m.held_value(*prev).expect("held")), "[]");
            let put: Vec<_> = m.stores(*prev).flat_map(|s| s.values()).collect();
            assert_eq!(put.len(), 1);
            assert!(m.augmented(*prev).is_none());
        });
    }

    /// Loop / comprehension variables → the iterable `iterable_of` answers.
    #[test]
    fn iterable_shapes() {
        let cases: &[(&str, &str, Option<&str>)] = &[
            ("for k, v in d.items():\n    k", "k", Some("d.items()")),
            ("for r in rows:\n    r", "r", Some("rows")),
            ("[y for x in xs for y in x]", "y", Some("x")),
            ("[x for x in xs for y in x]", "x", Some("xs")),
            ("{k: v for k, v in pairs}", "v", Some("pairs")),
            (
                "[i for i, r in enumerate(rows)]",
                "i",
                Some("enumerate(rows)"),
            ),
            ("(r for r in it)", "r", Some("it")),
            ("x = 1\nx", "x", None),
            ("def f(p):\n    p", "p", None),
        ];
        for (src, name, want) in cases {
            at(src, name, |m, e| {
                let Expr::Name(n) = e else { unreachable!() };
                let got = m
                    .reaching(n)
                    .first()
                    .and_then(|b| m.iterable_of(*b))
                    .map(|v| text(src, v));
                assert_eq!(got.as_deref(), *want, "iterable_of {src:?}");
            });
        }
    }

    /// Containers filled after their literal: `items_of` adds what the stores put in
    /// (texts) and is complete only when every store's items are written out.
    #[test]
    fn items_after_stores() {
        let cases: &[(&str, &str, &[&str], bool)] = &[
            ("x = [1]\nx.append(2)\nx", "x", &["1", "2"], true),
            (
                "x = [1]\nx.insert(0, 2)\nx.extend([3, 4])\nx",
                "x",
                &["1", "2", "3", "4"],
                true,
            ),
            ("x = [1]\nx.extend(f())\nx", "x", &["1"], false),
            ("x = [1]\nx[0] = 5\nx", "x", &["1"], false),
            ("d = {'a': 1}\nd['b'] = 2\nd", "d", &["'a'", "'b'"], true),
            (
                "D = {'a': 1}\nD['b'] = 2\nD.update({'c': 3})\nP = D.items()\nP",
                "P",
                &["'a':1", "'b':2", "'c':3"],
                true,
            ),
            (
                "D = {'a': 1}\nD.update(e)\nV = D.values()\nV",
                "V",
                &["1"],
                false,
            ),
            (
                "D = {'a': 1}\nD.setdefault('b', 2)\nK = D.keys()\nK",
                "K",
                &["'a'", "'b'"],
                true,
            ),
            // An append to an earlier value of the name is not this list's.
            ("x = [1]\nx.append(2)\nx = [3]\nx", "x", &["3"], true),
            // Through a name bound to the container.
            ("A = [1]\nA.add(2)\nB = A\nB", "B", &["1", "2"], true),
            // A removal: the items are no longer exactly what it holds.
            ("x = [1]\nx.pop()\nx", "x", &["1"], false),
        ];
        for (src, name, want, complete) in cases {
            at(src, name, |m, e| {
                let it = m.items_of(e, Hops::DEFAULT).expect("literal items");
                let got: Vec<String> = it
                    .items
                    .iter()
                    .map(|it| match it {
                        Item::Value(v) => text(src, v),
                        Item::Pair(k, v) => format!("{}:{}", text(src, k), text(src, v)),
                    })
                    .collect();
                assert_eq!(got, *want, "items {src:?}");
                assert_eq!(it.complete, *complete, "complete {src:?}");
            });
        }
    }

    /// One table for "how many items does this hold?".
    #[test]
    fn item_counts() {
        use Count::{AtMost, Exact, Unknown};
        let cases: &[(&str, Count)] = &[
            // Literals.
            ("x = [1, 2, 3]\nx", Exact(3)),
            ("x = (1, 2)\nx", Exact(2)),
            ("x = []\nx", Exact(0)),
            ("x = {1, 2}\nx", AtMost(2)),
            ("x = {'a': 1, 'b': 2}\nx", Exact(2)),
            ("o = {'a': 1}\nx = {'b': 1, **o}\nx", AtMost(2)),
            ("x = {'a': 1, **o}\nx", Unknown),
            // Names: every path, the largest; exact only when they agree.
            ("if c:\n    x = [1]\nelse:\n    x = [1, 2]\nx", AtMost(2)),
            ("if c:\n    x = [1, 2]\nelse:\n    x = [3, 4]\nx", Exact(2)),
            ("if c:\n    x = [1]\nelse:\n    x = f()\nx", Unknown),
            ("a = [1, 2]\nx = a\nx", Exact(2)),
            ("def f(x):\n    return x", Unknown),
            // Spreads.
            ("a = [1, 2]\nx = [*a, 3]\nx", Exact(3)),
            ("x = [*a, 3]\nx", Unknown),
            // Later stores: counted once, "at most" (a store may sit in a branch).
            ("x = [1]\nx.append(2)\nx", AtMost(2)),
            ("x = [1]\nx.extend([2, 3])\nx", AtMost(3)),
            ("x = [1]\nx.extend(f())\nx", Unknown),
            ("x = [1]\nx[0] = 2\nx", AtMost(1)),
            ("x = [1]\nx[1:] = y\nx", Unknown),
            ("x = {}\nx['k'] = 2\nx", AtMost(1)),
            ("x = [1, 2]\nx.pop()\nx", AtMost(2)),
            ("a = [1]\na.append(2)\nx = a\nx", AtMost(2)),
            // A store that may run more than once: unknown.
            ("x = []\nfor r in data:\n    x.append(r)\nx", Unknown),
            ("x = []\ndef f(r):\n    x.append(r)\nx", Unknown),
            ("x = []\n[x.append(r) for r in data]\nx", Unknown),
            // Views and wrappers.
            ("d = {'a': 1, 'b': 2}\nx = d.items()\nx", Exact(2)),
            ("x = sorted([3, 1])\nx", Exact(2)),
            ("x = set([1, 1])\nx", AtMost(2)),
            ("x = frozenset([1, 1])\nx", AtMost(2)),
            ("x = tuple([1, 2])\nx", Exact(2)),
            ("x = iter([1, 2])\nx", Exact(2)),
            ("x = enumerate([1, 2])\nx", Exact(2)),
            ("x = zip([1, 2, 3], (4, 5))\nx", Exact(2)),
            ("x = [y for y in [1, 2]]\nx", Exact(2)),
            ("x = [y for y in [1, 2] if y]\nx", Unknown),
            ("x = range(3)\nx", Unknown),
            (
                "x = []\nfor b in bikes:\n  for d in reversed(range(3)):\n    if c:\n      x.append({'a': 1})\ndf = f(x, s)\nx",
                Unknown,
            ),
            ("x = []\nfor i in range(800):\n    x.append(i)\nx", Unknown),
        ];
        for (src, want) in cases {
            at(src, "x", |m, e| {
                assert_eq!(m.item_count(e, Hops::DEFAULT), *want, "{src:?}");
            });
        }
    }

    #[test]
    fn items_complete() {
        let src = "if c:\n    L = [1]\nelse:\n    L = f()\nL";
        at(src, "L", |m, e| {
            assert!(
                !m.items_of(e, Hops::DEFAULT)
                    .expect("one known path")
                    .complete
            );
        });
        let src = "L = [1, 2]\nL";
        at(src, "L", |m, e| {
            assert!(m.items_of(e, Hops::DEFAULT).expect("literal").complete);
        });
    }

    #[test]
    fn for_items_pairs() {
        let src = "D = {'a': 1, **E}\nfor k, v in D.items():\n    k";
        at(src, "k", |m, e| {
            let Expr::Name(n) = e else { unreachable!() };
            let b = m.single_binding(n).expect("loop binding");
            let (target, items) = m.for_items(b, Hops::DEFAULT).expect("constant items");
            assert_eq!(text(src, target), "k, v");
            assert!(!items.complete);
            let pairs: Vec<_> = items
                .items
                .iter()
                .filter_map(|i| i.pair())
                .map(|(k, v)| (text(src, k), text(src, v)))
                .collect();
            assert_eq!(pairs, [("'a'".to_string(), "1".to_string())]);
        });
    }
}
