//! Dataflow facts the oracle attaches to a value: one row per fact.
//!
//! Each fact is a [`Fact`] row stating, in one place,
//! - its value when nothing is known ([`Fact::UNKNOWN`], also the start of every
//!   value whose origin sets nothing),
//! - how it merges where control-flow paths meet ([`Fact::merge`]: if/else, loop
//!   back edges, several `return`s),
//! - what one DataFrame, RDD or WindowSpec step does to it ([`Fact::step`]),
//! - whether it survives a call that changes the value's type ([`Fact::KEPT_BY`]:
//!   `to_spark()`, `pandas_api()`, `collect()`, `groupBy(..)`, `list(..)`, ...),
//! - and (in its doc comment) where it starts.
//!
//! The [`facts!`] table below turns the rows into the [`Facts`] struct, its
//! [`Facts::meet`], [`Facts::NONE`], [`Facts::after`] and [`Facts::convert`]. A new
//! fact is one row type + one table line; `infer.rs` only says *which* [`Step`] or
//! [`Conversion`] a call is.

use std::hash::{Hash, Hasher};

use ruff_text_size::{TextRange, TextSize};

use crate::aggregates::Makes;
use crate::types::Ty;

/// One oracle fact.
pub trait Fact {
    type Value: Copy;
    /// The value when nothing is known (the default of every value).
    const UNKNOWN: Self::Value;
    /// The fact where two control-flow paths meet.
    fn merge(a: Self::Value, b: Self::Value) -> Self::Value;
    /// The fact after one DataFrame / RDD / WindowSpec step.
    fn step(v: Self::Value, s: &Step) -> Self::Value;
    /// The type-changing calls the fact survives; every other one forgets it.
    const KEPT_BY: &'static [Conversion];
    /// The fact after a type-changing call: kept when listed in [`Self::KEPT_BY`].
    fn convert(v: Self::Value, c: Conversion) -> Self::Value {
        if Self::KEPT_BY.contains(&c) {
            v
        } else {
            Self::UNKNOWN
        }
    }
}

/// A call that changes the value's type but not the data behind it: the result takes
/// the facts that survive it ([`Fact::KEPT_BY`]). `infer.rs` declares which one a call
/// is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Conversion {
    /// The same rows behind another API, or a handle on them: `psdf.to_spark()`,
    /// `df.pandas_api()`, `rdd.toDF()`, `df.toJSON()`, `df.na.fill(..)`, `groupBy(..)` and
    /// its aggregate, `df.write` / `writeStream` / `writeTo(..)`, `randomSplit`'s frames,
    /// `list(rows)` / `sorted(rows)` / `reversed(rows)`.
    Keep,
    /// The rows pulled to the driver: `collect()`, `take(n)`, `head()`, `toPandas()`,
    /// `psdf.to_pandas()`, `rdd.collect()`. Sets [`FromSpark`].
    Pull,
}

/// A step from one DataFrame (or RDD) to the next, or from one WindowSpec to the next,
/// as far as the facts are concerned. `infer.rs` classifies the call; the rows decide.
/// RDD steps reuse the DataFrame variants (`filter` is [`Step::Reduce`], `coalesce`
/// [`Step::Keep`], `union` [`Step::Combine`], `map` [`Step::Other`]) plus
/// [`Step::Values`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    // ---- DataFrame -> DataFrame (and DataFrame property access)
    /// `limit(n)` (`u64::MAX` for a non-literal `n`).
    Limit(u64),
    /// One row per call: `agg(..)`, `select(<aggregates only>)`.
    Aggregate,
    /// `describe()` / `summary()`: at most 10 rows.
    Describe,
    /// Row-reducing: filter/where/sample/dropna/intersect/subtract.
    Reduce,
    /// One row per distinct value (or distinct key): `distinct()`, `dropDuplicates(..)`,
    /// SQL `SELECT DISTINCT`.
    Distinct,
    /// One row per group: SQL `GROUP BY`, `rdd.reduceByKey(f)`, `rdd.groupByKey()`
    /// (a `GroupedData` aggregate sets the same facts where it is typed).
    Group,
    /// `cache()` / `persist()` / `checkpoint()` / `localCheckpoint()`.
    Cache,
    /// `join` / `crossJoin` / `union*` / `lateralJoin` with the first argument's facts;
    /// `keeps_columns`: the result has the receiver's columns (a union, a semi / anti
    /// join).
    Combine {
        union: bool,
        other: Option<Facts>,
        keeps_columns: bool,
    },
    /// A filter that keeps the row numbered 1 (`WHERE rn = 1` over a `row_number()`): one row
    /// of the `whole` frame, or one per key. Every row was read to number it.
    Pick { whole: bool },
    /// A projection with a generator, after the step for its columns: every row becomes
    /// this many (`select(F.explode("xs"))`).
    Explode(Makes),
    /// Another rows-only step: the receiver's columns, in order (`orderBy`,
    /// `repartition`, `coalesce`, `alias`, `hint`, `withWatermark`, `unpersist`).
    Keep,
    /// A `select(..)` whose arguments say which columns it picks.
    Project(Columns),
    /// A step that adds, drops or renames the columns its constant-string arguments
    /// name (`withColumn("fold", ..)`, `drop("t")`, `toDF("a", "b")`,
    /// `withColumnRenamed("a", "b")`): the hash of the method and those names
    /// ([`crate::transform::Transform::derived_shape`]).
    Derive(u64),
    /// Any other DataFrame -> DataFrame step (`withColumns`, `select`, a property, ...).
    Other,
    // ---- RDD -> RDD
    /// The second item of each pair: `rdd.values()`, `rdd.map(lambda kv: kv[1])`.
    Values,
    // ---- WindowSpec -> WindowSpec
    /// `partitionBy(<at least one key>)`; `call` = the call's range (its arguments are
    /// the keys: [`crate::SemanticModel::window_keys`]); `one_group` = every key is
    /// the same value on every row (`partitionBy(F.lit(1))`:
    /// [`crate::SemanticModel::one_group`]), so the window is still one partition.
    PartitionBy { call: TextRange, one_group: bool },
    /// `orderBy(..)`.
    OrderBy,
    /// `rowsBetween` / `rangeBetween`; `growing` = starts unbounded preceding and
    /// ends at a finite offset.
    Frame { growing: bool },
}

impl Step {
    fn is_window(&self) -> bool {
        matches!(
            self,
            Step::PartitionBy { .. } | Step::OrderBy | Step::Frame { .. }
        )
    }
}

// ------------------------------------------------------------------- columns

/// The latest source position an identity rests on (a binding, the expression that
/// made a frame): `None` for one that rests on nothing but constants. An identity
/// whose anchor lies inside a comprehension may be another frame in each iteration.
pub type Anchor = Option<TextSize>;

/// The latest start of `ranges`.
fn latest(ranges: &[TextRange]) -> Anchor {
    ranges.iter().map(|r| r.start()).max()
}

/// How many columns one `select` argument makes
/// ([`SemanticModel::select_arity`](crate::SemanticModel::select_arity)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arity {
    /// Exactly one column, whatever its name (`F.col("id")`, `"id"`,
    /// `F.explode(xs).alias("x")`).
    One,
    /// Two or more (`F.col("addr.*")`, `F.json_tuple(js, "a", "b")`,
    /// `F.posexplode(xs).alias("p", "v")`).
    Many,
    /// Not known (a parameter, `F.explode(xs)` over an array or a map, `F.inline(..)`).
    Unknown,
}

/// One item of a [`ColumnList::spelled`] list.
#[derive(Debug, Clone)]
pub enum ListItem<'s> {
    /// A string literal: the column name.
    Literal(&'s str),
    /// A name or an attribute chain with no calls, by its dotted parts, and the
    /// bindings reaching its first name.
    Ref {
        path: Vec<&'s str>,
        bindings: Vec<TextRange>,
    },
}

/// The identity of an ordered column list: the names of a literal list
/// (`select("a", "b")`, `select(["a", "b"])`), or the variable holding the list
/// (`select(cols)`: the name and the bindings that reach it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColumnList {
    id: u64,
    at: Anchor,
    /// Exactly one column: by position, any two such frames line up.
    single: bool,
}

impl ColumnList {
    /// A literal list of column names, in order, compared without case as Spark
    /// resolves them.
    pub fn names<'s>(names: impl IntoIterator<Item = &'s str>) -> Self {
        let names: Vec<&str> = names.into_iter().collect();
        let single = matches!(&*names, [n] if !n.contains('*'));
        let mut h = std::hash::DefaultHasher::new();
        0u8.hash(&mut h);
        for n in names {
            n.to_lowercase().hash(&mut h);
        }
        Self {
            id: h.finish(),
            at: None,
            single,
        }
    }

    /// Exactly one column, whatever its name: by position, any two one-column
    /// frames line up.
    pub fn one() -> Self {
        Self {
            id: 3,
            at: None,
            single: true,
        }
    }

    /// A list of column references as written: string literals and names / attribute
    /// chains with no calls (`select(self.user_col, self.item_col)`), each reference
    /// identified by its dotted text and the bindings reaching its first name.
    pub fn spelled<'s>(items: impl IntoIterator<Item = ListItem<'s>>) -> Self {
        let mut h = std::hash::DefaultHasher::new();
        2u8.hash(&mut h);
        let mut at: Anchor = None;
        for item in items {
            match item {
                ListItem::Literal(s) => {
                    0u8.hash(&mut h);
                    s.hash(&mut h);
                }
                ListItem::Ref { path, bindings } => {
                    1u8.hash(&mut h);
                    path.hash(&mut h);
                    bindings.hash(&mut h);
                    at = at.max(latest(&bindings));
                }
            }
        }
        Self {
            id: h.finish(),
            at,
            single: false,
        }
    }

    /// The list a name holds, identified by the name and the bindings reaching it.
    pub fn variable(name: &str, bindings: &[TextRange]) -> Self {
        let mut h = std::hash::DefaultHasher::new();
        1u8.hash(&mut h);
        name.hash(&mut h);
        bindings.hash(&mut h);
        Self {
            id: h.finish(),
            at: latest(bindings),
            single: false,
        }
    }
}

/// Where a frame whose columns are not spelled out came from: two frames with the
/// same origin have the same columns in the same order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Origin {
    /// The value of this expression (a read, a call, an aggregate, ...).
    Expr(TextRange),
    /// The frame a step made here from a known frame (an aggregate, a join, a
    /// `withColumns`, ..): anchored at the latest of its receiver's anchor and the
    /// bindings its arguments read, so a step that reads nothing made per iteration of
    /// a comprehension makes the same columns in each.
    Made { range: TextRange, at: Anchor },
    /// The value of a name reached by these bindings (a parameter, a loop variable, a
    /// name bound on several paths), or of an attribute chain with no calls
    /// (`self.df`, by its dotted text): a hash, anchored at the latest binding (of the
    /// chain's first name).
    Name { id: u64, at: Anchor },
}

impl Origin {
    /// A name reached by `bindings` (their target ranges).
    pub fn bindings(name: &str, bindings: &[TextRange]) -> Self {
        let mut h = std::hash::DefaultHasher::new();
        0u8.hash(&mut h);
        name.hash(&mut h);
        bindings.hash(&mut h);
        Origin::Name {
            id: h.finish(),
            at: latest(bindings),
        }
    }

    /// An attribute chain with no calls, by its dotted text (`self.df`); `root` = the
    /// bindings reaching its first name.
    pub fn path<'s>(parts: impl IntoIterator<Item = &'s str>, root: &[TextRange]) -> Self {
        let mut h = std::hash::DefaultHasher::new();
        1u8.hash(&mut h);
        for p in parts {
            p.hash(&mut h);
        }
        Origin::Name {
            id: h.finish(),
            at: latest(root),
        }
    }

    fn anchor(self) -> Anchor {
        match self {
            Origin::Expr(r) => Some(r.start()),
            Origin::Made { at, .. } | Origin::Name { at, .. } => at,
        }
    }
}

/// Which columns, in which order, a DataFrame has.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Columns {
    /// Not known here. On a value the oracle typed, the model's
    /// `frame_columns` answers [`Columns::SameAs`] its own origin instead.
    #[default]
    Unknown,
    /// Exactly this column list, in order (a `select` of a readable list).
    Known(ColumnList),
    /// The same columns, in the same order, as the frame at this origin.
    SameAs(Origin),
    /// The columns of a frame with a known shape after a [`Step::Derive`]: the same
    /// shape changed the same way names the same columns in the same order.
    Derived(Derived),
}

/// The identity of a derived shape: a hash of the receiver's [`Columns`] and the step
/// ([`Step::Derive`]), anchored where the receiver's identity is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Derived {
    id: u64,
    at: Anchor,
}

impl Columns {
    /// Both sides have the same columns in the same order (neither unknown).
    pub fn agrees(self, other: Columns) -> bool {
        match (self, other) {
            (Columns::Known(a), Columns::Known(b)) => a.single && b.single || a == b,
            _ => self != Columns::Unknown && self == other,
        }
    }

    /// The columns are spelled out in constants: the same list wherever it is read.
    pub(crate) fn is_fixed(self) -> bool {
        matches!(self, Columns::Known(l) if l.at.is_none())
    }

    /// The identity rests on something inside `r` (a binding there, a frame made
    /// there) or is unknown: evaluated once per iteration of a comprehension spanning
    /// `r`, it need not name the same columns each time.
    pub fn rests_within(self, r: TextRange) -> bool {
        self.anchor()
            .is_none_or(|at| at.is_some_and(|a| r.contains(a)))
    }

    /// Where the identity is anchored; `None` when it is unknown.
    pub(crate) fn anchor(self) -> Option<Anchor> {
        match self {
            Columns::Unknown => None,
            Columns::Known(l) => Some(l.at),
            Columns::SameAs(o) => Some(o.anchor()),
            Columns::Derived(d) => Some(d.at),
        }
    }

    /// The columns after a [`Step::Derive`] with this `shape`: unknown when these are.
    pub(crate) fn derive(self, shape: u64) -> Columns {
        let Some(at) = self.anchor() else {
            return Columns::Unknown;
        };
        let mut h = std::hash::DefaultHasher::new();
        self.hash(&mut h);
        shape.hash(&mut h);
        Columns::Derived(Derived { id: h.finish(), at })
    }
}

// ------------------------------------------------------------------- the rows

/// At most this many rows (`u64::MAX` = bounded by a non-literal `limit`).
/// Origin: `createDataFrame(<literal list>)`, `sc.parallelize(<literal list>)`, small
/// `range(n)`, `spark.sql(".. LIMIT n")`, `take(n)`/`head(n)`/`first()` results. Merge: the larger bound if bounded on both
/// paths. Step: `limit` lowers it, aggregates set 1, `describe` 10, join multiplies and
/// union adds the two bounds. A filter that pins every key of a grouped aggregate sets 1
/// where it is typed ([`GroupLookup`]).
pub struct Bounded;
impl Fact for Bounded {
    type Value = Option<u64>;
    const UNKNOWN: Option<u64> = None;
    const KEPT_BY: &'static [Conversion] = &[Conversion::Keep, Conversion::Pull];
    fn merge(a: Option<u64>, b: Option<u64>) -> Option<u64> {
        match (a, b) {
            (Some(a), Some(b)) => Some(a.max(b)),
            _ => None,
        }
    }
    fn step(v: Option<u64>, s: &Step) -> Option<u64> {
        match s {
            Step::Limit(n) => Some(v.map_or(*n, |b| b.min(*n))),
            Step::Aggregate => Some(1),
            Step::Describe => Some(v.map_or(10, |b| b.min(10))),
            Step::Combine { union, other, .. } => match (v, other.and_then(|o| o.bounded)) {
                (Some(a), Some(b)) if *union => Some(a.saturating_add(b)),
                (Some(a), Some(b)) => Some(a.saturating_mul(b)),
                _ => None,
            },
            _ => v,
        }
    }
}

/// The row bound comes from a limit-like step or a small origin, not only from an
/// aggregate: a one-row `agg(..)`, `describe()` / `summary()` or aggregate-only SQL over
/// an unbounded frame still reads every input row. Origin: `createDataFrame(<literal
/// list>)`, small `range(n)`, `spark.sql(".. LIMIT n")` and `EXPLAIN` (not when the query
/// aggregates the table it reads). Merge: on every path. Step: `limit` sets it,
/// aggregates keep it (`df.limit(10).agg(..)` read ten rows), join/union keep it only
/// when both sides have it.
pub struct RowLimited;
impl Fact for RowLimited {
    type Value = bool;
    const UNKNOWN: bool = false;
    const KEPT_BY: &'static [Conversion] = &[Conversion::Keep, Conversion::Pull];
    fn merge(a: bool, b: bool) -> bool {
        a && b
    }
    fn step(v: bool, s: &Step) -> bool {
        match s {
            Step::Limit(_) => true,
            Step::Combine { other, .. } => v && other.is_some_and(|o| o.row_limited),
            _ => v,
        }
    }
}

/// Passed through filter/where/groupBy-agg/distinct/sample. Origin: a GroupedData
/// aggregate. Merge: on every path. Step: set by reducing steps, cleared by
/// join/union.
pub struct Reduced;
impl Fact for Reduced {
    type Value = bool;
    const UNKNOWN: bool = false;
    const KEPT_BY: &'static [Conversion] = &[Conversion::Keep, Conversion::Pull];
    fn merge(a: bool, b: bool) -> bool {
        a && b
    }
    fn step(v: bool, s: &Step) -> bool {
        match s {
            Step::Reduce | Step::Distinct | Step::Group => true,
            Step::Combine { .. } => false,
            _ => v,
        }
    }
}

/// What one row of a frame stands for, when a grouping or de-duplication says so.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum PerKey {
    /// Not known: an input row, usually.
    #[default]
    No,
    /// A distinct value or key (`select("year").distinct()`).
    Distinct,
    /// A group (`groupBy("status").count()`).
    Group,
}

/// The frame has one row per group or distinct value ([`PerKey`]): usually few, but how
/// many depends on the data. Origin: a GroupedData aggregate. Merge and join / union:
/// what both sides are at least. Step: set by a grouping or de-duplicating step, kept by
/// every other one.
pub struct RowPerKey;
impl Fact for RowPerKey {
    type Value = PerKey;
    const UNKNOWN: PerKey = PerKey::No;
    const KEPT_BY: &'static [Conversion] = &[Conversion::Keep, Conversion::Pull];
    fn merge(a: PerKey, b: PerKey) -> PerKey {
        a.min(b)
    }
    fn step(v: PerKey, s: &Step) -> PerKey {
        match s {
            Step::Group => PerKey::Group,
            Step::Distinct => v.max(PerKey::Distinct),
            Step::Combine { other, .. } => v.min(other.map_or(PerKey::No, |o| o.per_key)),
            _ => v,
        }
    }
}

/// A few column names, compared without case (hashes: the fact stays `Copy` and means the
/// same in every file).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct NameSet {
    len: u8,
    /// Sorted; zero past `len`.
    ids: [u32; NameSet::MAX],
}

impl NameSet {
    /// The most names a set holds.
    pub const MAX: usize = 6;

    /// No names.
    pub const NONE: NameSet = NameSet {
        len: 0,
        ids: [0; NameSet::MAX],
    };

    fn id(name: &str) -> u32 {
        let mut h = std::hash::DefaultHasher::new();
        name.to_lowercase().hash(&mut h);
        h.finish() as u32
    }

    fn ids(&self) -> &[u32] {
        &self.ids[..usize::from(self.len)]
    }

    fn of_ids(ids: impl IntoIterator<Item = u32>) -> Option<NameSet> {
        let mut v: Vec<u32> = ids.into_iter().collect();
        v.sort_unstable();
        v.dedup();
        let mut out = NameSet::default();
        out.ids.get_mut(..v.len())?.copy_from_slice(&v);
        out.len = u8::try_from(v.len()).ok()?;
        Some(out)
    }

    /// The set of `names`; `None` when there are more than [`NameSet::MAX`].
    pub fn of<'s>(names: impl IntoIterator<Item = &'s str>) -> Option<NameSet> {
        Self::of_ids(names.into_iter().map(Self::id))
    }

    /// The names of both sets (`self` when they are too many for one).
    pub fn and(self, other: NameSet) -> NameSet {
        Self::of_ids(self.ids().iter().chain(other.ids()).copied()).unwrap_or(self)
    }

    /// The names that are also in `other`.
    pub fn within(self, other: NameSet) -> NameSet {
        Self::of_ids(
            self.ids()
                .iter()
                .copied()
                .filter(|i| other.ids().contains(i)),
        )
        .unwrap_or_default()
    }

    /// The names that are not in `other`.
    pub fn without(self, other: NameSet) -> NameSet {
        Self::of_ids(
            self.ids()
                .iter()
                .copied()
                .filter(|i| !other.ids().contains(i)),
        )
        .unwrap_or_default()
    }

    pub fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// Looking groups up by their keys ([`GroupLookup`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Lookup {
    /// The columns that together name one row of a grouped aggregate and are not pinned
    /// to one value yet (`groupBy("a", "b").count().filter("a = 1")`: `b`); `None` when
    /// the frame is none, or such a column was rewritten, renamed or dropped since.
    pub open_keys: Option<NameSet>,
    /// The columns a filter compared for equality with a value: the same value on every
    /// row.
    pub pinned: NameSet,
    /// The frame's row bound comes from a lookup: every key was pinned, so at most one
    /// row is left, but the aggregate below read all of its input. Also set where one row
    /// is left of a numbered frame ([`RowNumbers`]) and for the few counts a SQL statement
    /// answers: getting the rows again is not cheap.
    pub found: bool,
}

impl Lookup {
    /// Every key has one value: at most one row.
    pub fn one_group(&self) -> bool {
        self.open_keys.is_some_and(NameSet::is_empty)
    }

    /// Nothing known about the frame's keys and values any more.
    fn forget(self) -> Lookup {
        Lookup {
            found: self.found,
            ..Lookup::default()
        }
    }
}

/// Which columns name a row of the frame and which hold one value ([`Lookup`]): a grouped
/// aggregate filtered on every key is one row. Origin: a filter (`pinned`), a `GroupedData`
/// aggregate (`open_keys`), both set where the call is typed (its arguments name the
/// columns, [`crate::grouping`]). Merge: keys equal on both paths, else
/// unknown; names pinned on both; `found` on any path. Step: a step that keeps or drops rows and keeps the columns
/// keeps it; any other forgets the names, unless its arguments say which columns it
/// changes ([`crate::transform::Transform::renames`]).
pub struct GroupLookup;
impl Fact for GroupLookup {
    type Value = Lookup;
    const UNKNOWN: Lookup = Lookup {
        open_keys: None,
        pinned: NameSet::NONE,
        found: false,
    };
    const KEPT_BY: &'static [Conversion] = &[];
    fn convert(v: Lookup, _: Conversion) -> Lookup {
        v.forget()
    }
    fn merge(a: Lookup, b: Lookup) -> Lookup {
        Lookup {
            open_keys: a.open_keys.filter(|_| a.open_keys == b.open_keys),
            pinned: a.pinned.within(b.pinned),
            found: a.found || b.found,
        }
    }
    fn step(v: Lookup, s: &Step) -> Lookup {
        match s {
            Step::Limit(_) | Step::Reduce | Step::Distinct | Step::Cache | Step::Keep => v,
            Step::Combine { other, .. } => Lookup {
                found: v.found || other.is_some_and(|o| o.lookup.found),
                ..v.forget()
            },
            _ => v.forget(),
        }
    }
}

/// The columns that number a frame's rows 1, 2, 3, .. ([`RowNumbers`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Numbered {
    /// Over the whole frame: one row holds each number.
    pub all: NameSet,
    /// Within each key of the window (or of a window whose keys are not known): one row
    /// per key holds each number.
    pub per_key: NameSet,
}

impl Numbered {
    pub fn is_empty(self) -> bool {
        self.all.is_empty() && self.per_key.is_empty()
    }
}

/// Which columns hold `F.row_number().over(w)` ([`Numbered`]): a filter that pins one
/// (`rn = 1`) leaves one row, or one row per key. `rank` and `dense_rank` give tied rows
/// the same number, so they are not listed. Origin: a `withColumn` / `select` that makes
/// such a column, set where the call is typed ([`crate::grouping`]). Merge: on both paths.
/// Step: as [`GroupLookup`]: kept by a step that keeps or drops rows and keeps the column.
pub struct RowNumbers;
impl Fact for RowNumbers {
    type Value = Numbered;
    const UNKNOWN: Numbered = Numbered {
        all: NameSet::NONE,
        per_key: NameSet::NONE,
    };
    const KEPT_BY: &'static [Conversion] = &[];
    fn merge(a: Numbered, b: Numbered) -> Numbered {
        // Over the whole frame on one path, per key on the other: per key.
        let any = |n: Numbered| n.all.and(n.per_key);
        let all = a.all.within(b.all);
        Numbered {
            all,
            per_key: any(a).within(any(b)).without(all),
        }
    }
    fn step(v: Numbered, s: &Step) -> Numbered {
        match s {
            Step::Limit(_) | Step::Reduce | Step::Distinct | Step::Cache | Step::Keep => v,
            _ => Numbered::default(),
        }
    }
}

/// Parameters of one function, by position (the first 32).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Params {
    /// The function's scope (0 with no parameter).
    of: u32,
    set: u32,
}

impl Params {
    /// Parameter `i` of the function whose scope is `of`.
    pub fn one(of: u32, i: usize) -> Option<Params> {
        (i < 32).then(|| Params { of, set: 1 << i })
    }

    pub fn is_none_needed(self) -> bool {
        self.set == 0
    }

    pub fn belongs_to(self, scope: u32) -> bool {
        self.of == scope
    }

    pub fn has(self, i: usize) -> bool {
        i < 32 && self.set & (1 << i) != 0
    }

    /// Both sets; `None` for parameters of two functions.
    pub fn and(self, o: Params) -> Option<Params> {
        let of = match (self.set, o.set) {
            (_, 0) => self.of,
            (0, _) => o.of,
            _ if self.of == o.of => self.of,
            _ => return None,
        };
        Some(Params {
            of,
            set: self.set | o.set,
        })
    }
}

/// The frame holds a few rows whenever these parameters of the function around it do
/// (`return df.withColumn(..)`, `return summary.union(df.limit(1))`): a call reads the
/// answer off its arguments. `None`: not even then, or not known. Origin: a parameter that
/// is a frame. Merge: what both paths need. Step: `limit` and aggregates need nothing any
/// more, a join or union needs what both sides do.
pub struct FewWhen;
impl Fact for FewWhen {
    type Value = Option<Params>;
    const UNKNOWN: Option<Params> = None;
    const KEPT_BY: &'static [Conversion] = &[Conversion::Keep];
    fn merge(a: Option<Params>, b: Option<Params>) -> Option<Params> {
        a?.and(b?)
    }
    fn step(v: Option<Params>, s: &Step) -> Option<Params> {
        match s {
            Step::Limit(_) | Step::Aggregate | Step::Describe => Some(Params::default()),
            Step::Combine { other, .. } => v?.and(other.and_then(|o| o.few_rows_when())?),
            _ => v,
        }
    }
}

/// The value itself is the result of `cache()`/`persist()` (or the name after a
/// `df.cache()` statement). Merge: on every path. Step: set by the cache step, cleared
/// by every other DataFrame step (a derived frame is not the cached one); window steps
/// keep it.
pub struct Cached;
impl Fact for Cached {
    type Value = bool;
    const UNKNOWN: bool = false;
    const KEPT_BY: &'static [Conversion] = &[];
    fn merge(a: bool, b: bool) -> bool {
        a && b
    }
    fn step(v: bool, s: &Step) -> bool {
        match s {
            Step::Cache => true,
            s if s.is_window() => v,
            _ => false,
        }
    }
}

/// A streaming DataFrame. Origin: `spark.readStream`, a `DataStreamReader` load,
/// `spec.build(withStreaming=True)`. Merge: on any path. Step: kept.
pub struct Streaming;
impl Fact for Streaming {
    type Value = bool;
    const UNKNOWN: bool = false;
    const KEPT_BY: &'static [Conversion] = &[Conversion::Keep];
    fn merge(a: bool, b: bool) -> bool {
        a || b
    }
    fn step(v: bool, _: &Step) -> bool {
        v
    }
}

/// For lists / pandas frames: produced on the driver from a Spark value
/// (`collect`, `toPandas`, ...). Merge: on any path. Step: kept. Conversion: set by a
/// pull.
pub struct FromSpark;
impl Fact for FromSpark {
    type Value = bool;
    const UNKNOWN: bool = false;
    const KEPT_BY: &'static [Conversion] = &[Conversion::Keep];
    fn convert(v: bool, c: Conversion) -> bool {
        c == Conversion::Pull || (Self::KEPT_BY.contains(&c) && v)
    }
    fn merge(a: bool, b: bool) -> bool {
        a || b
    }
    fn step(v: bool, _: &Step) -> bool {
        v
    }
}

/// The type is that of some paths only, and nobody knows what the others give: `return pdf
/// if local else read()`. Kept for values that are no frame. Such a type says nothing
/// against a frame once the value is used as one ([`crate::evidence::after_uses`]). Origin:
/// `TypeInfo::join`. Merge: on some path. Lost by every step and conversion.
pub struct OnePath;
impl Fact for OnePath {
    type Value = bool;
    const UNKNOWN: bool = false;
    const KEPT_BY: &'static [Conversion] = &[];
    fn merge(a: bool, b: bool) -> bool {
        a || b
    }
    fn step(_: bool, _: &Step) -> bool {
        false
    }
}

/// DataFrame built from driver-side data (or a catalog metadata command such as
/// `spark.sql("SHOW TBLPROPERTIES t")`) and kept through row-wise steps: it fits in
/// driver memory, so a shuffle or a collect of it is cheap. Origin: the origin table
/// ([`crate::origin`]: driver data by [`Local::of_data`] or a known item count,
/// `SqlText::catalog_metadata`; `df.rdd` keeps the frame's fact). Merge: on every path. Step: kept; a join/union is
/// local only when both sides are.
pub struct Local;
impl Local {
    /// Data an origin builds a frame from (`createDataFrame(data)`, `ps.DataFrame(data)`,
    /// [`crate::origin`]): local when it is a list, tuple, dict, pandas or numpy value.
    pub fn of_data(data: Ty) -> bool {
        matches!(data, Ty::List(_) | Ty::Tuple | Ty::Dict) || data.is_local_data()
    }
}
impl Fact for Local {
    type Value = bool;
    const UNKNOWN: bool = false;
    const KEPT_BY: &'static [Conversion] = &[Conversion::Keep, Conversion::Pull];
    fn merge(a: bool, b: bool) -> bool {
        a && b
    }
    fn step(v: bool, s: &Step) -> bool {
        match s {
            Step::Combine { other, .. } => v && other.is_some_and(|o| o.local),
            _ => v,
        }
    }
}

/// Read from one document that one task holds in memory as a whole (`multiLine` JSON:
/// [`crate::reader::Chain::one_document`]). Pulling it is fine; how many rows are in it is
/// not known, and each job over it reads all of it again. Merge and step: as [`Local`].
pub struct OneDocument;
impl Fact for OneDocument {
    type Value = bool;
    const UNKNOWN: bool = false;
    const KEPT_BY: &'static [Conversion] = &[Conversion::Keep, Conversion::Pull];
    fn merge(a: bool, b: bool) -> bool {
        a && b
    }
    fn step(v: bool, s: &Step) -> bool {
        match s {
            Step::Combine { other, .. } => v && other.is_some_and(|o| o.document || o.local),
            _ => v,
        }
    }
}

/// The partition keys of a WindowSpec, known on every path or not at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PartitionKeys {
    /// Origin unknown (a parameter, an annotated helper result), or partitioned on
    /// some paths only.
    #[default]
    Unknown,
    /// Built from the `Window` class and never given a non-empty `partitionBy`: a
    /// single-partition window.
    None,
    /// Has `partitionBy` with at least one key on every path, but which call is not
    /// known: different calls on different paths, or a helper's summary from another
    /// file (the call is in that file).
    Keyed,
    /// The `partitionBy(..)` call (its range) whose arguments are the keys: the last
    /// one wins, as in Spark (`w.partitionBy("a").partitionBy("b")` is keyed by `b`).
    Call(TextRange),
}

impl PartitionKeys {
    /// The keys as a summary exported to other files sees them: the call is in this
    /// file, so a keyed spec stays keyed without its call.
    pub fn exported(self) -> PartitionKeys {
        match self {
            PartitionKeys::Call(_) => PartitionKeys::Keyed,
            k => k,
        }
    }
}

/// WindowSpec partition keys ([`PartitionKeys`]). Origin: [`PartitionKeys::None`] for
/// the `Window` class ([`Facts::WINDOW_CLASS`]). Merge: equal on both paths; two keyed
/// specs (different calls, or a call and an unnamed one) stay keyed; else unknown.
/// Step: `partitionBy(<keys>)` replaces them (keys that make one group leave a
/// single-partition window: [`PartitionKeys::None`]). A summary exported to other files keeps
/// only that they are keyed ([`PartitionKeys::exported`]). Read through
/// [`crate::SemanticModel::window_keys`].
pub struct WinKeys;
impl Fact for WinKeys {
    type Value = PartitionKeys;
    const UNKNOWN: PartitionKeys = PartitionKeys::Unknown;
    const KEPT_BY: &'static [Conversion] = &[];
    fn merge(a: PartitionKeys, b: PartitionKeys) -> PartitionKeys {
        use PartitionKeys::{Call, Keyed, Unknown};
        match (a, b) {
            _ if a == b => a,
            (Call(_) | Keyed, Call(_) | Keyed) => Keyed,
            _ => Unknown,
        }
    }
    fn step(v: PartitionKeys, s: &Step) -> PartitionKeys {
        match s {
            Step::PartitionBy {
                one_group: true, ..
            } => PartitionKeys::None,
            Step::PartitionBy { call, .. } => PartitionKeys::Call(*call),
            _ => v,
        }
    }
}

/// WindowSpec has `orderBy`. Merge: on any path. Step: set by `orderBy`.
pub struct WinOrdered;
impl Fact for WinOrdered {
    type Value = bool;
    const UNKNOWN: bool = false;
    const KEPT_BY: &'static [Conversion] = &[];
    fn merge(a: bool, b: bool) -> bool {
        a || b
    }
    fn step(v: bool, s: &Step) -> bool {
        v || matches!(s, Step::OrderBy)
    }
}

/// WindowSpec has `rowsBetween`/`rangeBetween`. Merge: on any path. Step: set by a
/// frame.
pub struct WinFramed;
impl Fact for WinFramed {
    type Value = bool;
    const UNKNOWN: bool = false;
    const KEPT_BY: &'static [Conversion] = &[];
    fn merge(a: bool, b: bool) -> bool {
        a || b
    }
    fn step(v: bool, s: &Step) -> bool {
        v || matches!(s, Step::Frame { .. })
    }
}

/// WindowSpec: the (last) explicit frame starts unbounded preceding and ends at a
/// finite offset (a running frame that grows with every row). Merge: on every path.
/// Step: each frame replaces it.
pub struct WinFrameGrowing;
impl Fact for WinFrameGrowing {
    type Value = bool;
    const UNKNOWN: bool = false;
    const KEPT_BY: &'static [Conversion] = &[];
    fn merge(a: bool, b: bool) -> bool {
        a && b
    }
    fn step(v: bool, s: &Step) -> bool {
        match s {
            Step::Frame { growing } => *growing,
            _ => v,
        }
    }
}

/// Reader / writer: rooted at a fresh builder on every path (`spark.read`,
/// `spark.readStream`, `df.write`, `df.writeStream`, `df.writeTo(..)`), so every
/// builder call that configured it is in view. A builder that is a parameter, a
/// helper's result or anything else of unknown origin is not fresh. Origin: those
/// properties / methods ([`Facts::FRESH_BUILDER`]). Merge: on every path. Step:
/// DataFrame and window steps never apply to builders (kept); a builder call
/// (`option`, `format`, `mode`, ...) keeps it: the oracle copies it from the
/// receiver whenever a reader / writer method returns a reader / writer.
pub struct FreshBuilder;
impl Fact for FreshBuilder {
    type Value = bool;
    const UNKNOWN: bool = false;
    const KEPT_BY: &'static [Conversion] = &[];
    fn merge(a: bool, b: bool) -> bool {
        a && b
    }
    fn step(v: bool, _: &Step) -> bool {
        v
    }
}

/// Which columns, in which order, the frame has ([`Columns`]). Origin: none
/// ([`Columns::Unknown`]: the model's `frame_columns` names the value's own origin).
/// Merge: equal on both paths, else unknown. Step: rows-only steps (`limit`, filters,
/// de-duplication, caches, sorts, repartitions, `alias`, `hint`, a union, a semi / anti
/// join: [`Step::Keep`] and the column-keeping [`Step::Combine`]) keep it, a `select` of a
/// readable list sets it ([`Step::Project`]), a step that changes the columns its
/// constant arguments name derives a shape from it ([`Step::Derive`]), any other step
/// forgets it.
pub struct FrameColumns;
impl Fact for FrameColumns {
    type Value = Columns;
    const UNKNOWN: Columns = Columns::Unknown;
    const KEPT_BY: &'static [Conversion] = &[];
    fn merge(a: Columns, b: Columns) -> Columns {
        match (a, b) {
            _ if a == b => a,
            (Columns::Known(x), Columns::Known(y)) if x.single && y.single => {
                Columns::Known(ColumnList::one())
            }
            _ => Columns::Unknown,
        }
    }
    fn step(v: Columns, s: &Step) -> Columns {
        match s {
            Step::Limit(_)
            | Step::Reduce
            | Step::Pick { .. }
            | Step::Distinct
            | Step::Cache
            | Step::Keep
            | Step::Explode(_) => v,
            Step::Combine { keeps_columns, .. } => {
                if *keeps_columns {
                    v
                } else {
                    Columns::Unknown
                }
            }
            Step::Project(c) => *c,
            Step::Derive(shape) => v.derive(*shape),
            Step::Aggregate | Step::Group | Step::Describe | Step::Other | Step::Values => {
                Columns::Unknown
            }
            Step::PartitionBy { .. } | Step::OrderBy | Step::Frame { .. } => v,
        }
    }
}

/// What an RDD holds when it was read from files as text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FileText {
    /// Not read from text files, or not known on every path.
    #[default]
    Unknown,
    /// `(path, contents)` pairs of whole files: `sc.wholeTextFiles(p)`.
    PathAndText,
    /// The raw text of files: the lines of `sc.textFile(p)`, the contents of
    /// `sc.wholeTextFiles(p).values()`. `spark.read.json(p)` / `spark.read.text(p)`
    /// could read the same files directly.
    Text,
}

/// RDD of raw file text ([`FileText`]). Origin: `sc.textFile(p)` ([`FileText::Text`]),
/// `sc.wholeTextFiles(p)` ([`FileText::PathAndText`]). Merge: equal on both paths, else
/// unknown. Step: [`Step::Values`] turns `(path, contents)` pairs into the contents;
/// rows-only steps (`filter`, `distinct`, `sample`, `coalesce`, `repartition`, `cache`:
/// [`Step::Reduce`], [`Step::Keep`], [`Step::Cache`], [`Step::Limit`]) keep it, a union
/// keeps it when both sides hold the same text; every other step (`map`, `flatMap`, a
/// join) changes the values and forgets it.
pub struct RawText;
impl Fact for RawText {
    type Value = FileText;
    const UNKNOWN: FileText = FileText::Unknown;
    const KEPT_BY: &'static [Conversion] = &[];
    fn merge(a: FileText, b: FileText) -> FileText {
        if a == b { a } else { FileText::Unknown }
    }
    fn step(v: FileText, s: &Step) -> FileText {
        match s {
            Step::Values if v == FileText::PathAndText => FileText::Text,
            Step::Reduce | Step::Distinct | Step::Keep | Step::Cache | Step::Limit(_) => v,
            Step::Combine {
                union: true,
                other: Some(o),
                ..
            } if o.file_text == v => v,
            _ => FileText::Unknown,
        }
    }
}

// ------------------------------------------------------------------- the table

macro_rules! facts {
    ($( $(#[$doc:meta])* $field:ident : $row:ident, )*) => {
        /// Dataflow facts attached to a value (mostly DataFrame values): one field
        /// per [`Fact`] row.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub struct Facts {
            $( $(#[$doc])* pub $field: <$row as Fact>::Value, )*
        }

        impl Facts {
            /// Nothing known.
            pub const NONE: Facts = Facts { $( $field: <$row as Fact>::UNKNOWN, )* };

            /// The facts where two control-flow paths meet.
            pub fn meet(self, other: Facts) -> Facts {
                Facts { $( $field: <$row as Fact>::merge(self.$field, other.$field), )* }
            }

            /// The facts after one step, each fact on its own ([`Facts::after`]).
            fn each_after(self, s: &Step) -> Facts {
                Facts { $( $field: <$row as Fact>::step(self.$field, s), )* }
            }

            /// The facts after each of `steps`, in order (a chain of DataFrame steps,
            /// the steps of a SQL query: [`crate::sql::QueryRows`]).
            pub fn fold(self, steps: &[Step]) -> Facts {
                steps.iter().fold(self, |f, s| f.after(s))
            }

            /// The facts of the result of a type-changing call on a value with these
            /// facts.
            pub fn convert(self, c: Conversion) -> Facts {
                Facts { $( $field: <$row as Fact>::convert(self.$field, c), )* }
            }
        }
    };
}

facts! {
    /// See [`Bounded`].
    bounded: Bounded,
    /// See [`RowLimited`].
    row_limited: RowLimited,
    /// See [`Reduced`].
    reduced: Reduced,
    /// See [`RowPerKey`].
    per_key: RowPerKey,
    /// See [`GroupLookup`].
    lookup: GroupLookup,
    /// See [`RowNumbers`].
    numbered: RowNumbers,
    /// See [`FewWhen`].
    few_when: FewWhen,
    /// See [`Cached`].
    cached: Cached,
    /// See [`Streaming`].
    streaming: Streaming,
    /// See [`FromSpark`].
    from_spark: FromSpark,
    /// See [`Local`].
    local: Local,
    /// See [`OneDocument`].
    document: OneDocument,
    /// See [`OnePath`].
    one_path: OnePath,
    /// See [`WinKeys`].
    win_keys: WinKeys,
    /// See [`WinOrdered`].
    win_ordered: WinOrdered,
    /// See [`WinFramed`].
    win_framed: WinFramed,
    /// See [`WinFrameGrowing`].
    win_frame_growing: WinFrameGrowing,
    /// See [`FreshBuilder`].
    fresh_builder: FreshBuilder,
    /// See [`FrameColumns`].
    columns: FrameColumns,
    /// See [`RawText`].
    file_text: RawText,
}

impl Default for Facts {
    fn default() -> Self {
        Self::NONE
    }
}

impl Facts {
    /// A spec built from the `Window` class: global until partitioned.
    pub const WINDOW_CLASS: Facts = Facts {
        win_keys: PartitionKeys::None,
        ..Facts::NONE
    };

    /// A reader / writer straight from `spark.read` / `df.write` / `df.writeTo(..)`.
    pub const FRESH_BUILDER: Facts = Facts {
        fresh_builder: true,
        ..Facts::NONE
    };

    /// The facts after one DataFrame / RDD / WindowSpec step. How many rows are left when
    /// each becomes several ([`Step::Explode`]) depends on more than one fact: an array
    /// column of a few rows (`limit(5)`, rows built here, one row looked up) is a few more,
    /// but one row that aggregates a whole frame can hold all of it (`collect_list`).
    pub fn after(self, s: &Step) -> Facts {
        if let Step::Pick { whole } = s {
            let mut f = self.each_after(&Step::Reduce);
            if !whole {
                f.per_key = f.per_key.max(PerKey::Distinct);
            } else if f.bounded.is_none_or(|n| n > 1) {
                f.bounded = Some(1);
                f.lookup.found = true;
            }
            return f;
        }
        let mut f = self.each_after(s);
        let Step::Explode(makes) = s else { return f };
        let small_input = self.row_limited || self.local || self.document || self.lookup.found;
        match makes {
            Makes::One => return f,
            Makes::Few => {}
            Makes::Column | Makes::Range if small_input => {}
            _ => {
                f.bounded = None;
                f.few_when = None;
            }
        }
        if *makes > Makes::Few {
            f.per_key = PerKey::No;
            f.few_when = f.few_when.filter(|p| p.is_none_needed());
        }
        if *makes == Makes::Many {
            f.local = false;
            f.document = false;
            f.row_limited = false;
        }
        f.bounded = f.bounded.map(|_| u64::MAX);
        f
    }

    /// The parameters that have to hold a few rows for this frame to ([`FewWhen`]): none
    /// when it is known to hold few.
    pub fn few_rows_when(&self) -> Option<Params> {
        if self.bounded.is_some() || self.local || self.document {
            Some(Params::default())
        } else {
            self.few_when
        }
    }

    /// These facts with nothing said about how many rows there are.
    pub fn without_row_counts(&self) -> Facts {
        Facts {
            bounded: None,
            row_limited: false,
            reduced: false,
            per_key: PerKey::No,
            lookup: GroupLookup::UNKNOWN,
            numbered: RowNumbers::UNKNOWN,
            few_when: None,
            local: false,
            document: false,
            ..*self
        }
    }

    /// Only what the facts say about how many rows there are: what stays true of a frame
    /// handed on by name (a temp view, the result of a function).
    pub fn row_counts(&self) -> Facts {
        Facts {
            bounded: self.bounded,
            row_limited: self.row_limited,
            reduced: self.reduced,
            per_key: self.per_key,
            lookup: self.lookup.forget(),
            few_when: self.few_rows_when(),
            local: self.local,
            document: self.document,
            ..Facts::NONE
        }
    }

    /// An RDD of raw file text ([`FileText::Text`]) on every path.
    pub fn raw_file_text(&self) -> bool {
        self.file_text == FileText::Text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: bool = true;
    const F: bool = false;

    /// `(a, b) -> merged` for a bool row.
    fn merges<R: Fact<Value = bool>>(and: bool) {
        for (a, b) in [(F, F), (F, T), (T, F), (T, T)] {
            let want = if and { a && b } else { a || b };
            assert_eq!(R::merge(a, b), want, "merge({a}, {b})");
        }
    }

    const DF_STEPS: &[Step] = &[
        Step::Limit(5),
        Step::Aggregate,
        Step::Describe,
        Step::Reduce,
        Step::Cache,
        Step::Combine {
            union: false,
            other: None,
            keeps_columns: false,
        },
        Step::Keep,
        Step::Project(Columns::Unknown),
        Step::Other,
        Step::Values,
    ];
    const PARTITION_BY: Step = Step::PartitionBy {
        call: TextRange::new(TextSize::new(0), TextSize::new(0)),
        one_group: false,
    };
    const WIN_STEPS: &[Step] = &[
        PARTITION_BY,
        Step::OrderBy,
        Step::Frame { growing: true },
        Step::Frame { growing: false },
    ];

    #[test]
    fn bounded() {
        let b = Bounded::merge;
        assert_eq!(b(Some(3), Some(7)), Some(7));
        assert_eq!(b(Some(3), None), None);
        assert_eq!(b(None, None), None);
        let s = Bounded::step;
        let combine = |union, o: Option<u64>| Step::Combine {
            union,
            other: Some(Facts {
                bounded: o,
                ..Facts::NONE
            }),
            keeps_columns: false,
        };
        for (v, step, want) in [
            (None, Step::Limit(5), Some(5)),
            (Some(3), Step::Limit(5), Some(3)),
            (Some(9), Step::Limit(u64::MAX), Some(9)),
            (None, Step::Aggregate, Some(1)),
            (Some(50), Step::Aggregate, Some(1)),
            (None, Step::Describe, Some(10)),
            (Some(4), Step::Describe, Some(4)),
            (Some(4), combine(true, Some(5)), Some(9)),
            (Some(4), combine(false, Some(5)), Some(20)),
            (Some(u64::MAX), combine(false, Some(5)), Some(u64::MAX)),
            (Some(4), combine(false, None), None),
            (
                Some(4),
                Step::Combine {
                    union: true,
                    other: None,
                    keeps_columns: false,
                },
                None,
            ),
            (Some(4), Step::Reduce, Some(4)),
            (Some(4), Step::Cache, Some(4)),
            (Some(4), Step::Other, Some(4)),
            (Some(4), PARTITION_BY, Some(4)),
        ] {
            assert_eq!(s(v, &step), want, "{v:?} after {step:?}");
        }
    }

    #[test]
    fn row_limited() {
        merges::<RowLimited>(true);
        let combine = |o: bool| Step::Combine {
            union: true,
            other: Some(Facts {
                row_limited: o,
                ..Facts::NONE
            }),
            keeps_columns: false,
        };
        for (v, step, want) in [
            (F, Step::Limit(5), T),
            (F, Step::Limit(u64::MAX), T),
            // A one-row aggregate of an unbounded frame still reads all of it.
            (F, Step::Aggregate, F),
            (F, Step::Describe, F),
            (T, Step::Aggregate, T),
            (T, Step::Describe, T),
            (T, combine(true), T),
            (T, combine(false), F),
            (
                T,
                Step::Combine {
                    union: false,
                    other: None,
                    keeps_columns: false,
                },
                F,
            ),
            (T, Step::Reduce, T),
            (T, Step::Cache, T),
            (T, Step::Other, T),
            (F, Step::Other, F),
        ] {
            assert_eq!(RowLimited::step(v, &step), want, "{v} after {step:?}");
        }
    }

    #[test]
    fn reduced() {
        merges::<Reduced>(true);
        for (v, step, want) in [
            (F, Step::Reduce, T),
            (
                T,
                Step::Combine {
                    union: true,
                    other: None,
                    keeps_columns: false,
                },
                F,
            ),
            (T, Step::Limit(1), T),
            (T, Step::Aggregate, T),
            (T, Step::Cache, T),
            (T, Step::Other, T),
            (F, Step::Other, F),
        ] {
            assert_eq!(Reduced::step(v, &step), want, "{v} after {step:?}");
        }
    }

    #[test]
    fn row_per_key() {
        use PerKey::{Distinct, Group, No};
        let m = RowPerKey::merge;
        assert_eq!((m(Group, Group), m(Group, Distinct)), (Group, Distinct));
        assert_eq!((m(Group, No), m(No, Distinct)), (No, No));
        let with = |k: Option<PerKey>| Step::Combine {
            union: true,
            other: k.map(|per_key| Facts {
                per_key,
                ..Facts::NONE
            }),
            keeps_columns: true,
        };
        for (v, step, want) in [
            (No, Step::Group, Group),
            (No, Step::Distinct, Distinct),
            (Group, Step::Distinct, Group),
            (Distinct, Step::Group, Group),
            (Group, Step::Reduce, Group),
            (Group, Step::Other, Group),
            (Group, Step::Keep, Group),
            (No, Step::Reduce, No),
            (Group, with(Some(Group)), Group),
            (Group, with(Some(Distinct)), Distinct),
            (Group, with(Some(No)), No),
            (Group, with(None), No),
        ] {
            assert_eq!(RowPerKey::step(v, &step), want, "{v:?} after {step:?}");
        }
    }

    #[test]
    fn group_lookup() {
        let set = |names: &[&str]| NameSet::of(names.iter().copied()).expect("fits");
        let look = |keys: &[&str], pinned: &[&str], found| Lookup {
            open_keys: Some(set(keys)),
            pinned: set(pinned),
            found,
        };
        assert_eq!(set(&["a", "B"]), set(&["b", "A", "a"]));
        assert_eq!(NameSet::of(["a", "b", "c", "d", "e", "f", "g"]), None);
        assert_eq!(set(&["a", "b"]).without(set(&["A"])), set(&["b"]));
        assert_eq!(set(&["a"]).and(set(&["b"])), set(&["b", "a"]));
        assert!(look(&[], &["a"], F).one_group());
        assert!(!look(&["b"], &["a"], F).one_group());
        assert!(!Lookup::default().one_group());

        let v = look(&["a"], &["b"], T);
        let gone = Lookup {
            found: T,
            ..Lookup::default()
        };
        assert_eq!(GroupLookup::merge(v, look(&["a"], &["b"], F)), v);
        assert_eq!(GroupLookup::merge(v, Lookup::default()), gone);
        assert_eq!(
            GroupLookup::merge(v, look(&["a"], &["c", "b"], F)),
            look(&["a"], &["b"], T)
        );
        assert_eq!(GroupLookup::convert(v, Conversion::Keep), gone);
        for s in DF_STEPS {
            let keeps = matches!(
                s,
                Step::Limit(_) | Step::Reduce | Step::Cache | Step::Keep | Step::Distinct
            );
            let want = if keeps { v } else { gone };
            assert_eq!(GroupLookup::step(v, s), want, "after {s:?}");
        }
        // The row bound of a join with a looked-up row rests on the lookup too.
        let join = Step::Combine {
            union: false,
            other: Some(Facts {
                lookup: v,
                ..Facts::NONE
            }),
            keeps_columns: false,
        };
        assert_eq!(GroupLookup::step(Lookup::default(), &join), gone);
    }

    #[test]
    fn row_numbers() {
        let set = |names: &[&str]| NameSet::of(names.iter().copied()).expect("fits");
        let n = |all: &[&str], per_key: &[&str]| Numbered {
            all: set(all),
            per_key: set(per_key),
        };
        for (a, b, want) in [
            (n(&["a"], &["b"]), n(&["a"], &["b"]), n(&["a"], &["b"])),
            (n(&["a"], &[]), n(&[], &["a"]), n(&[], &["a"])),
            (n(&["a"], &["b"]), Numbered::default(), Numbered::default()),
        ] {
            assert_eq!(RowNumbers::merge(a, b), want);
            assert_eq!(RowNumbers::merge(b, a), want);
        }
        let v = n(&["a"], &["b"]);
        for s in DF_STEPS {
            let keeps = matches!(
                s,
                Step::Limit(_) | Step::Reduce | Step::Cache | Step::Keep | Step::Distinct
            );
            let want = if keeps { v } else { Numbered::default() };
            assert_eq!(RowNumbers::step(v, s), want, "after {s:?}");
        }
    }

    #[test]
    fn few_when() {
        let (p, q, other) = (Params::one(7, 0), Params::one(7, 1), Params::one(8, 0));
        let both = p.zip(q).and_then(|(p, q)| p.and(q));
        let none = Some(Params::default());
        for (a, b, want) in [
            (p, p, p),
            (p, q, both),
            (p, none, p),
            (p, None, None),
            // Parameters of two functions.
            (p, other, None),
        ] {
            assert_eq!(FewWhen::merge(a, b), want);
            assert_eq!(FewWhen::merge(b, a), want);
        }
        let with = |o: Facts| Step::Combine {
            union: true,
            other: Some(o),
            keeps_columns: true,
        };
        let few = Facts {
            bounded: Some(3),
            ..Facts::NONE
        };
        let param = Facts {
            few_when: q,
            ..Facts::NONE
        };
        for (s, want) in [
            (Step::Limit(3), none),
            (Step::Aggregate, none),
            (Step::Reduce, p),
            (Step::Other, p),
            (with(few), p),
            (with(param), both),
            (with(Facts::NONE), None),
        ] {
            assert_eq!(FewWhen::step(p, &s), want, "after {s:?}");
        }
    }

    /// (facts before, what the generator makes, rows and `local` after).
    #[test]
    fn explode() {
        let agg = Facts::NONE.after(&Step::Aggregate);
        let few = Facts::NONE.after(&Step::Limit(1));
        let made_here = Facts {
            local: true,
            ..Facts::NONE
        };
        let many = Some(u64::MAX);
        for (f, makes, want) in [
            (few, Makes::One, (Some(1), F)),
            (few, Makes::Few, (many, F)),
            (few, Makes::Column, (many, F)),
            (few, Makes::Range, (many, F)),
            (few, Makes::Many, (None, F)),
            // One row can hold every row of the frame below (`collect_list`).
            (agg, Makes::Few, (many, F)),
            (agg, Makes::Column, (None, F)),
            (made_here, Makes::Column, (None, T)),
            (made_here, Makes::Many, (None, F)),
        ] {
            let g = f.after(&Step::Explode(makes));
            assert_eq!((g.bounded, g.local), want, "{makes:?}");
        }
        let grouped = Facts::NONE.after(&Step::Group);
        let g = grouped.after(&Step::Explode(Makes::Column));
        assert_eq!(g.per_key, PerKey::No);
    }

    #[test]
    fn cached() {
        merges::<Cached>(true);
        assert!(Cached::step(F, &Step::Cache));
        for s in DF_STEPS.iter().filter(|s| **s != Step::Cache) {
            assert!(
                !Cached::step(T, s),
                "derived frame after {s:?} is not the cache"
            );
        }
        for s in WIN_STEPS {
            assert!(Cached::step(T, s) && !Cached::step(F, s));
        }
    }

    #[test]
    fn streaming_and_from_spark_are_kept() {
        merges::<Streaming>(false);
        merges::<FromSpark>(false);
        for s in DF_STEPS.iter().chain(WIN_STEPS) {
            for v in [T, F] {
                assert_eq!(Streaming::step(v, s), v);
                assert_eq!(FromSpark::step(v, s), v);
            }
        }
    }

    #[test]
    fn local() {
        merges::<Local>(true);
        assert!(Local::of_data(Ty::List(crate::types::Elem::Row)));
        assert!(Local::of_data(Ty::Tuple) && Local::of_data(Ty::PandasFrame));
        assert!(Local::of_data(Ty::Dict));
        assert!(!Local::of_data(Ty::DataFrame) && !Local::of_data(Ty::Unknown));
        let with = |l| Step::Combine {
            union: false,
            other: Some(Facts {
                local: l,
                ..Facts::NONE
            }),
            keeps_columns: false,
        };
        assert!(Local::step(T, &with(T)));
        assert!(!Local::step(T, &with(F)) && !Local::step(F, &with(T)));
        assert!(!Local::step(
            T,
            &Step::Combine {
                union: true,
                other: None,
                keeps_columns: false
            }
        ));
        for s in [
            Step::Reduce,
            Step::Limit(1),
            Step::Cache,
            Step::Aggregate,
            Step::Other,
        ] {
            assert!(Local::step(T, &s));
        }
    }

    #[test]
    fn one_document() {
        merges::<OneDocument>(true);
        let with = |o: Facts| Step::Combine {
            union: true,
            other: Some(o),
            keeps_columns: false,
        };
        let (doc, local) = (
            Facts {
                document: T,
                ..Facts::NONE
            },
            Facts {
                local: T,
                ..Facts::NONE
            },
        );
        assert!(OneDocument::step(T, &with(doc)) && OneDocument::step(T, &with(local)));
        assert!(!OneDocument::step(T, &with(Facts::NONE)) && !OneDocument::step(F, &with(doc)));
        assert!(OneDocument::step(T, &Step::Reduce));
    }

    #[test]
    fn win_keys() {
        let at = |a: u32| TextRange::new(TextSize::new(a), TextSize::new(a + 1));
        let (c1, c2) = (PartitionKeys::Call(at(1)), PartitionKeys::Call(at(5)));
        use PartitionKeys::{Keyed, None as NoKeys, Unknown};
        for (a, b, want) in [
            (NoKeys, NoKeys, NoKeys),
            (c1, c1, c1),
            (Keyed, Keyed, Keyed),
            // Keyed on every path, by different calls.
            (c1, c2, Keyed),
            (c1, Keyed, Keyed),
            (NoKeys, c1, Unknown),
            (NoKeys, Keyed, Unknown),
            (c1, Unknown, Unknown),
            (Keyed, Unknown, Unknown),
            (Unknown, Unknown, Unknown),
        ] {
            assert_eq!(WinKeys::merge(a, b), want);
            assert_eq!(WinKeys::merge(b, a), want);
        }
        for v in [NoKeys, c1, Keyed, Unknown] {
            let by = |one_group| Step::PartitionBy {
                call: at(5),
                one_group,
            };
            assert_eq!(WinKeys::step(v, &by(false)), c2);
            assert_eq!(WinKeys::step(v, &by(true)), NoKeys);
            for s in [Step::OrderBy, Step::Frame { growing: true }, Step::Other] {
                assert_eq!(WinKeys::step(v, &s), v);
            }
        }
        assert_eq!(Facts::WINDOW_CLASS.win_keys, NoKeys);
        assert_eq!(Facts::NONE.win_keys, Unknown);
        assert_eq!(c1.exported(), Keyed);
        for v in [NoKeys, Keyed, Unknown] {
            assert_eq!(v.exported(), v);
        }
    }

    #[test]
    fn window_order_and_frames() {
        merges::<WinOrdered>(false);
        merges::<WinFramed>(false);
        merges::<WinFrameGrowing>(true);
        assert!(WinOrdered::step(F, &Step::OrderBy) && WinOrdered::step(T, &PARTITION_BY));
        assert!(!WinOrdered::step(F, &Step::Frame { growing: true }));
        assert!(WinFramed::step(F, &Step::Frame { growing: false }));
        assert!(!WinFramed::step(F, &Step::OrderBy));
        assert!(WinFrameGrowing::step(F, &Step::Frame { growing: true }));
        assert!(!WinFrameGrowing::step(T, &Step::Frame { growing: false }));
        assert!(WinFrameGrowing::step(T, &Step::OrderBy));
    }

    #[test]
    fn fresh_builder() {
        merges::<FreshBuilder>(true);
        for s in DF_STEPS.iter().chain(WIN_STEPS) {
            assert!(FreshBuilder::step(T, s) && !FreshBuilder::step(F, s));
        }
        assert_eq!(
            (
                Facts::FRESH_BUILDER.fresh_builder,
                Facts::NONE.fresh_builder
            ),
            (true, false)
        );
    }

    #[test]
    fn table_drives_meet_and_after() {
        let a = Facts {
            bounded: Some(2),
            cached: true,
            streaming: true,
            win_keys: PartitionKeys::None,
            ..Facts::NONE
        };
        let m = a.meet(Facts::NONE);
        assert_eq!(m.bounded, None);
        assert!(!m.cached && m.streaming);
        assert_eq!(m.win_keys, PartitionKeys::Unknown);
        assert_eq!(Facts::default(), Facts::NONE);
        let b = a.after(&Step::Limit(1));
        assert_eq!(b.bounded, Some(1));
        assert!(!b.cached && b.streaming);
    }

    #[test]
    fn raw_text() {
        use FileText::{PathAndText, Text, Unknown};
        let union = |o| Step::Combine {
            union: true,
            other: Some(Facts {
                file_text: o,
                ..Facts::NONE
            }),
            keeps_columns: true,
        };
        for (a, b, want) in [
            (Text, Text, Text),
            (PathAndText, PathAndText, PathAndText),
            (Text, PathAndText, Unknown),
            (Text, Unknown, Unknown),
            (Unknown, Unknown, Unknown),
        ] {
            assert_eq!(RawText::merge(a, b), want);
            assert_eq!(RawText::merge(b, a), want);
        }
        for (v, step, want) in [
            (PathAndText, Step::Values, Text),
            (Text, Step::Values, Unknown),
            (Unknown, Step::Values, Unknown),
            (Text, Step::Other, Unknown),
            (PathAndText, Step::Other, Unknown),
            (Text, Step::Reduce, Text),
            (Text, Step::Keep, Text),
            (Text, Step::Cache, Text),
            (PathAndText, Step::Reduce, PathAndText),
            (Text, union(Text), Text),
            (Text, union(PathAndText), Unknown),
            (Text, union(Unknown), Unknown),
            (
                Text,
                Step::Combine {
                    union: true,
                    other: None,
                    keeps_columns: true,
                },
                Unknown,
            ),
            (
                Text,
                Step::Combine {
                    union: false,
                    other: Some(Facts {
                        file_text: Text,
                        ..Facts::NONE
                    }),
                    keeps_columns: false,
                },
                Unknown,
            ),
            (Text, Step::Aggregate, Unknown),
        ] {
            assert_eq!(RawText::step(v, &step), want, "{v:?} after {step:?}");
        }
        let f = |file_text| Facts {
            file_text,
            ..Facts::NONE
        };
        assert!(f(Text).raw_file_text());
        assert!(!f(PathAndText).raw_file_text() && !Facts::NONE.raw_file_text());
    }

    /// Which facts each conversion keeps: (conversion, kept facts).
    #[test]
    fn conversions() {
        use Conversion::*;
        let all = Facts {
            bounded: Some(3),
            row_limited: true,
            reduced: true,
            per_key: PerKey::Group,
            lookup: Lookup {
                open_keys: NameSet::of(["a"]),
                pinned: NameSet::default(),
                found: true,
            },
            numbered: Numbered {
                all: NameSet::of(["n"]).expect("fits"),
                per_key: NameSet::of(["m"]).expect("fits"),
            },
            few_when: Params::one(7, 1),
            cached: true,
            streaming: true,
            from_spark: true,
            local: true,
            document: true,
            one_path: true,
            win_keys: PartitionKeys::None,
            win_ordered: true,
            win_framed: true,
            win_frame_growing: true,
            fresh_builder: true,
            columns: Columns::Known(ColumnList::names(["a"])),
            file_text: FileText::Text,
        };
        // (conversion, bounded, row_limited, reduced, streaming, from_spark, local):
        // the row facts survive; a pull leaves streaming behind and marks driver data.
        for (c, want) in [
            (Keep, (Some(3), T, T, T, T, T)),
            (Pull, (Some(3), T, T, F, T, T)),
        ] {
            let f = all.convert(c);
            let got = (
                f.bounded,
                f.row_limited,
                f.reduced,
                f.streaming,
                f.from_spark,
                f.local,
            );
            assert_eq!(got, want, "{c:?}");
            assert_eq!(f.per_key, PerKey::Group, "{c:?}");
            assert_eq!(f.few_when.is_some(), c == Keep, "{c:?}");
            // Where the bound comes from is kept, the column names are not.
            assert_eq!((f.lookup.found, f.lookup.open_keys), (true, None), "{c:?}");
            // Never kept: what belongs to the old value itself.
            assert_eq!(
                Facts {
                    bounded: None,
                    row_limited: false,
                    reduced: false,
                    per_key: PerKey::No,
                    lookup: Lookup::default(),
                    few_when: None,
                    streaming: false,
                    from_spark: false,
                    local: false,
                    document: false,
                    ..f
                },
                Facts::NONE,
                "{c:?}"
            );
        }
        // A pull marks driver data even when nothing else is known.
        assert!(Facts::NONE.convert(Pull).from_spark);
        assert_eq!(Facts::NONE.convert(Keep), Facts::NONE);
    }

    #[test]
    fn frame_columns() {
        use Columns::{Known, SameAs, Unknown};
        let x = SameAs(Origin::Expr(TextRange::default()));
        let list = Known(ColumnList::names(["a", "b"]));
        assert_eq!(FrameColumns::merge(x, x), x);
        assert_eq!(FrameColumns::merge(list, list), list);
        assert_eq!(FrameColumns::merge(x, list), Unknown);
        assert_eq!(FrameColumns::merge(Unknown, x), Unknown);
        let combine = |keeps_columns| Step::Combine {
            union: true,
            other: None,
            keeps_columns,
        };
        for (step, want) in [
            (Step::Limit(3), x),
            (Step::Reduce, x),
            (Step::Cache, x),
            (Step::Keep, x),
            (combine(true), x),
            (combine(false), Unknown),
            (Step::Project(list), list),
            (Step::Aggregate, Unknown),
            (Step::Describe, Unknown),
            (Step::Other, Unknown),
            (PARTITION_BY, x),
        ] {
            assert_eq!(FrameColumns::step(x, &step), want, "{step:?}");
        }
        // A derived shape: the same step on the same shape agrees, nothing else does.
        let derive = |v, k| FrameColumns::step(v, &Step::Derive(k));
        assert!(derive(x, 1).agrees(derive(x, 1)));
        assert!(!derive(x, 1).agrees(derive(x, 2)) && !derive(x, 1).agrees(derive(list, 1)));
        assert!(!derive(x, 1).agrees(x));
        assert_eq!(derive(Unknown, 1), Unknown);
        assert_eq!(ColumnList::names(["a", "b"]), ColumnList::names(["a", "b"]));
        assert_ne!(ColumnList::names(["a", "b"]), ColumnList::names(["b", "a"]));
        assert_ne!(ColumnList::names(["a"]), ColumnList::variable("a", &[]));
        let r = [TextRange::default()];
        assert_ne!(Origin::bindings("a", &r), Origin::path(["a"], &r));
        let inner = TextRange::new(TextSize::new(5), TextSize::new(9));
        let at = |n: u32| [TextRange::at(TextSize::new(n), TextSize::new(1))];
        assert!(SameAs(Origin::bindings("a", &at(6))).rests_within(inner));
        assert!(!SameAs(Origin::bindings("a", &at(2))).rests_within(inner));
        assert!(Known(ColumnList::variable("c", &at(6))).rests_within(inner));
        assert!(!list.rests_within(inner) && Unknown.rests_within(inner));
        assert!(list.agrees(list) && !Unknown.agrees(Unknown) && !x.agrees(list));
        assert_eq!(Facts::NONE.columns, Unknown);
    }
}
