//! "What does this transformation do to the plan?" — the ONE table of lazy DataFrame
//! steps, the transformation counterpart of [`crate::call_run`].
//!
//! A row says, for one (receiver, method) pair, whether the step shuffles (and which
//! arguments are its keys), combines its DataFrame argument into the result, runs
//! opaque Python, caches or checkpoints, has an effect even when its result is
//! discarded (a temp view, printed output), is a narrow per-partition step, which rows
//! it keeps (the oracle's [`crate::Step`] classification), which columns it keeps, and
//! whether a filter on other columns commutes with it. Rules, the oracle and the
//! project-level analysis ask the row; they never keep their own method lists. A new transformation is
//! one row here plus a [`tests`] case.
//!
//! Argument-dependent answers stay next to their row: the shuffle keys
//! ([`Shuffle::key_args`]; a window's are the oracle's window keys fact,
//! [`SemanticModel::window_keys`]), a checkpoint's `eager=` ([`checkpoint_runs_now`]) and
//! the join type / `allowMissingColumns=` that decide whether the columns are kept
//! ([`Cols`]).
//!
//! "Is the plan behind this frame expensive?" is one answer: [`call_cost`] says what
//! one step of a chain adds (an expensive row, expensive SQL, a costly read, a Python
//! UDF or a window in its arguments) and [`SemanticModel::upstream_expensive`] asks it
//! along the chain and through every binding a name holds. The project-level
//! analysis asks [`call_cost`] for each step it records.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr};

use crate::facts::PartitionKeys;
use crate::infer::call_arg;
use crate::model::SemanticModel;
use crate::spark_call::SparkCall;
use crate::types::Ty;
use crate::udf_refs::UdfRefs;
use crate::values::Hops;

/// How a shuffle distributes the rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Part {
    /// Hash-partitioned by its keys (`groupBy`, `join`, `repartition(cols)`,
    /// `distinct`, set operations). With no key columns: round robin / all columns.
    Hash,
    /// Range-partitioned by its keys (`orderBy`, `sort`, `repartitionByRange`).
    Range,
    /// Everything into one partition (a keyless `df.agg(..)`).
    Single,
}

/// Which arguments of the call are the shuffle keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Keys {
    /// Every positional argument (`groupBy("a", "b")`, `orderBy(..)`).
    Args,
    /// Every positional argument except number constants (`repartition(8, "k")`,
    /// `repartition(N, "k")` with `N = 8`): the shared constant reader asks.
    NonNumberArgs,
    /// One argument, by position or keyword (`join(o, on=..)`, `dropDuplicates(subset)`).
    Arg(usize, &'static str),
    /// All columns of the frame (`distinct()`, set operations): no key arguments.
    AllColumns,
    /// The keys of the `groupBy` the grouped data came from.
    Grouping,
    /// The `partitionBy` of the window specification (`F.x().over(w)`): the oracle's
    /// window keys fact of the `window` argument.
    Window,
    /// No keys (a keyless aggregate).
    None,
}

/// A step that exchanges rows between partitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Shuffle {
    pub part: Part,
    pub keys: Keys,
}

impl Shuffle {
    /// The key argument expressions of `call` (empty when the keys are not arguments or
    /// absent). For [`Keys::Window`] (`call` = the `over(w)` call) the arguments of the
    /// `partitionBy` that keyed `w` on every path (empty when unpartitioned or unknown).
    /// `None` for [`Keys::Grouping`] / [`Keys::None`]: the keys are elsewhere or there
    /// are none.
    pub fn key_args<'a, 'e>(
        &self,
        model: &SemanticModel<'a>,
        call: &'e ast::ExprCall,
    ) -> Option<Vec<&'e Expr>>
    where
        'a: 'e,
    {
        let args = &call.arguments.args;
        Some(match self.keys {
            Keys::Args => args.iter().collect(),
            Keys::NonNumberArgs => args
                .iter()
                .filter(|a| !model.constant(a).is_some_and(|c| c.as_num().is_some()))
                .collect(),
            Keys::Arg(i, kw) => call_arg(call, i, kw).into_iter().collect(),
            Keys::AllColumns => Vec::new(),
            Keys::Window => match call_arg(call, 0, "window").map(|w| model.window_keys(w)) {
                Some(WindowKeys::Keys(k)) => k.iter().collect(),
                _ => Vec::new(),
            },
            Keys::Grouping | Keys::None => return None,
        })
    }
}

/// How a DataFrame argument flows into the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Combine {
    /// `join` / `crossJoin` / `lateralJoin`.
    Join,
    /// `union` / `unionAll` / `unionByName`.
    Union,
    /// `intersect` / `intersectAll` / `subtract` / `exceptAll` (rows of the receiver).
    SetOp,
}

/// What a caching step keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Cache {
    /// `cache()` / `persist()`: executor memory / disk, lazily.
    Memory,
    /// `checkpoint()` (reliable storage) / `localCheckpoint()` (executor storage):
    /// eager unless `eager=False`.
    Checkpoint { local: bool },
}

/// An effect a call has even when its result is discarded (besides caching).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Effect {
    /// Registers a temporary view (`createOrReplaceTempView`, `registerTempTable`).
    View,
    /// Prints to stdout (`printSchema`, `explain`).
    Print,
    /// `unpersist()`: frees the cached blocks.
    Unpersist,
}

/// A narrow step: no shuffle, every output partition is one input partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Narrow {
    /// Per-row column work, every row kept (`select`, `withColumn`, `drop`, `alias`).
    Project,
    /// Drops rows (`filter`, `where`, `dropna`).
    Filter,
    /// Rewrites values in place (`fillna`, `replace`).
    Fill,
    /// Sorts each partition (`sortWithinPartitions`).
    SortWithin,
    /// Marks the plan without touching data (`cache`, `persist`, `hint`).
    Mark,
}

/// What the step does to the row set, as far as the oracle's row facts care.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rows {
    /// Not one of the shapes below (kept, reordered, multiplied, unknown).
    Other,
    /// Keeps a subset of the rows (`filter`, `distinct`, `sample`, set operations).
    Reduce,
    /// `limit(n)`.
    Limit,
    /// One row per call (`agg(..)`).
    Aggregate,
    /// `describe()` / `summary()`: a few statistics rows.
    Describe,
}

/// Which columns, in which order, the result has.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Cols {
    /// Exactly the receiver's columns, in order (rows only: `filter`, `orderBy`,
    /// `cache`, `union`).
    Keep,
    /// The columns the arguments pick (`select(..)`): read from the arguments.
    Select,
    /// Only the columns the arguments name, in a form the column list cannot read
    /// (`selectExpr` SQL text, `agg` / `groupBy` aggregates): the step prunes a `*`.
    Named,
    /// A join: a `left_semi` / `left_anti` join keeps the receiver's columns, any other
    /// join type changes them.
    Join,
    /// `unionByName(other, allowMissingColumns=True)` adds the other side's columns;
    /// otherwise the receiver's columns are kept.
    UnionByName,
    /// Something else (added, dropped, renamed or aggregated columns).
    Change,
}

/// Whether a filter on columns the step does not create commutes with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Commutes {
    Never,
    Always,
    /// Only when the call has no arguments (`dropDuplicates()` on every column).
    NoArgs,
}

/// One transformation row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transform {
    pub recv: Ty,
    pub method: &'static str,
    pub shuffle: Option<Shuffle>,
    pub combine: Option<Combine>,
    /// Runs opaque Python over the rows (`mapInPandas`, `applyInPandas`).
    pub python: bool,
    pub cache: Option<Cache>,
    pub effect: Option<Effect>,
    pub narrow: Option<Narrow>,
    pub rows: Rows,
    pub cols: Cols,
    pub commutes: Commutes,
}

impl Transform {
    /// Adds a shuffle, a join or opaque Python work to the plan: what makes a lineage
    /// worth caching when it is recomputed (PRF006 and the project-level analysis'
    /// "expensive" steps ask this).
    pub fn expensive(&self) -> bool {
        self.shuffle.is_some() || self.python || self.combine == Some(Combine::Join)
    }

    /// Hash-partitions the rows by key columns (Spark can reuse the partitioning).
    pub fn hash_partitioned(&self) -> bool {
        self.shuffle.is_some_and(|s| s.part == Part::Hash)
    }

    /// The step does something even when its result is discarded: caches,
    /// checkpoints, unpersists, registers a view or prints.
    pub fn side_effect(&self) -> bool {
        self.cache.is_some() || self.effect.is_some()
    }

    /// The result's partition count and layout are the receiver's: a narrow step that
    /// neither sorts nor moves rows between partitions.
    pub fn keeps_partitions(&self) -> bool {
        matches!(
            self.narrow,
            Some(Narrow::Project | Narrow::Filter | Narrow::Fill | Narrow::Mark)
        )
    }

    /// A shuffle that only moves or orders the rows (`repartition`, `orderBy`): every
    /// row and column kept, nothing derived.
    pub fn reshapes_only(&self) -> bool {
        self.shuffle.is_some()
            && self.combine.is_none()
            && self.rows == Rows::Other
            && self.cols == Cols::Keep
    }

    /// Computes per key: a join, a grouping (`groupBy` / `rollup` / `cube`) or a
    /// window, the steps a `repartition` by other keys does not prepare.
    pub fn per_key(&self) -> bool {
        self.combine == Some(Combine::Join)
            || self.shuffle.is_some_and(|s| {
                s.part == Part::Hash && matches!(s.keys, Keys::Args | Keys::Window)
            })
    }

    /// The result keeps only the columns the arguments name (`select`, `selectExpr`,
    /// `agg`, `groupBy`): a `*` upstream is pruned there.
    pub fn prunes_columns(&self) -> bool {
        matches!(self.cols, Cols::Select | Cols::Named)
    }

    /// A projection-only step (or a per-partition sort) that does no work worth a
    /// shuffle of its own.
    pub fn cheap(&self) -> bool {
        matches!(self.narrow, Some(Narrow::Project | Narrow::SortWithin))
    }

    /// The result has exactly the receiver's columns, in the same order: a rows-only
    /// step, a `left_semi` / `left_anti` join (`how=` or the third argument, a
    /// constant), a `unionByName` without `allowMissingColumns=True`.
    pub fn keeps_columns(&self, model: &SemanticModel, call: &ast::ExprCall) -> bool {
        match self.cols {
            Cols::Keep => true,
            Cols::Join => {
                let how = call
                    .arguments
                    .find_keyword("how")
                    .map(|k| &k.value)
                    .or_else(|| call.arguments.args.get(2));
                how.and_then(|h| model.const_str(h)).is_some_and(|h| {
                    matches!(
                        h.to_ascii_lowercase().replace('_', "").as_str(),
                        "semi" | "leftsemi" | "anti" | "leftanti"
                    )
                })
            }
            Cols::UnionByName => call_arg(call, 1, "allowMissingColumns")
                .is_none_or(|a| matches!(a, Expr::BooleanLiteral(b) if !b.value)),
            Cols::Select | Cols::Named | Cols::Change => false,
        }
    }

    /// Whether a filter on other columns commutes with this call.
    pub fn commutes_with_filter(&self, call: &ast::ExprCall) -> bool {
        match self.commutes {
            Commutes::Never => false,
            Commutes::Always => true,
            Commutes::NoArgs => {
                call.arguments.args.is_empty() && call.arguments.keywords.is_empty()
            }
        }
    }
}

// ------------------------------------------------------------------- row builders

const fn t(recv: Ty, method: &'static str) -> Transform {
    Transform {
        recv,
        method,
        shuffle: None,
        combine: None,
        python: false,
        cache: None,
        effect: None,
        narrow: None,
        rows: Rows::Other,
        cols: Cols::Change,
        commutes: Commutes::Never,
    }
}

impl Transform {
    const fn shuffle(mut self, part: Part, keys: Keys) -> Self {
        self.shuffle = Some(Shuffle { part, keys });
        self
    }
    const fn combine(mut self, c: Combine) -> Self {
        self.combine = Some(c);
        self
    }
    const fn python(mut self) -> Self {
        self.python = true;
        self
    }
    const fn cache(mut self, c: Cache) -> Self {
        self.cache = Some(c);
        self
    }
    const fn effect(mut self, e: Effect) -> Self {
        self.effect = Some(e);
        self
    }
    const fn narrow(mut self, n: Narrow) -> Self {
        self.narrow = Some(n);
        self
    }
    const fn rows(mut self, r: Rows) -> Self {
        self.rows = r;
        self
    }
    const fn cols(mut self, c: Cols) -> Self {
        self.cols = c;
        self
    }
    /// Keeps the receiver's columns.
    const fn keep(self) -> Self {
        self.cols(Cols::Keep)
    }
    const fn commutes(mut self, c: Commutes) -> Self {
        self.commutes = c;
        self
    }
}

const DF: Ty = Ty::DataFrame;
const GD: Ty = Ty::GroupedData;

use Commutes::{Always, NoArgs};
const HASH: Part = Part::Hash;
const RANGE: Part = Part::Range;
const SINGLE: Part = Part::Single;

/// Every DataFrame / GroupedData transformation the rules and the project analysis
/// distinguish: (receiver, method) → what it does to the plan.
pub const ROWS: &[Transform] = &[
    // ---- joins and set operations
    t(DF, "join")
        .shuffle(HASH, Keys::Arg(1, "on"))
        .combine(Combine::Join)
        .cols(Cols::Join),
    t(DF, "crossJoin").combine(Combine::Join),
    t(DF, "lateralJoin").combine(Combine::Join),
    t(DF, "union").combine(Combine::Union).keep(),
    t(DF, "unionAll").combine(Combine::Union).keep(),
    t(DF, "unionByName")
        .combine(Combine::Union)
        .cols(Cols::UnionByName),
    t(DF, "intersect")
        .shuffle(HASH, Keys::AllColumns)
        .combine(Combine::SetOp)
        .rows(Rows::Reduce)
        .keep(),
    t(DF, "intersectAll")
        .shuffle(HASH, Keys::AllColumns)
        .combine(Combine::SetOp)
        .rows(Rows::Reduce)
        .keep(),
    t(DF, "subtract")
        .shuffle(HASH, Keys::AllColumns)
        .combine(Combine::SetOp)
        .rows(Rows::Reduce)
        .keep(),
    t(DF, "exceptAll")
        .shuffle(HASH, Keys::AllColumns)
        .combine(Combine::SetOp)
        .rows(Rows::Reduce)
        .keep(),
    // ---- aggregation and de-duplication
    t(DF, "groupBy").shuffle(HASH, Keys::Args).cols(Cols::Named),
    t(DF, "groupby").shuffle(HASH, Keys::Args).cols(Cols::Named),
    t(DF, "rollup").shuffle(HASH, Keys::Args).cols(Cols::Named),
    t(DF, "cube").shuffle(HASH, Keys::Args).cols(Cols::Named),
    t(DF, "agg")
        .shuffle(SINGLE, Keys::None)
        .rows(Rows::Aggregate)
        .cols(Cols::Named),
    t(DF, "distinct")
        .shuffle(HASH, Keys::AllColumns)
        .rows(Rows::Reduce)
        .keep()
        .commutes(Always),
    t(DF, "dropDuplicates")
        .shuffle(HASH, Keys::Arg(0, "subset"))
        .rows(Rows::Reduce)
        .keep()
        .commutes(NoArgs),
    t(DF, "drop_duplicates")
        .shuffle(HASH, Keys::Arg(0, "subset"))
        .rows(Rows::Reduce)
        .keep()
        .commutes(NoArgs),
    t(DF, "dropDuplicatesWithinWatermark")
        .rows(Rows::Reduce)
        .keep(),
    t(DF, "describe").rows(Rows::Describe),
    t(DF, "summary").rows(Rows::Describe),
    // Every GroupedData method runs the grouping's shuffle.
    t(GD, "agg").shuffle(HASH, Keys::Grouping),
    t(GD, "avg").shuffle(HASH, Keys::Grouping),
    t(GD, "count").shuffle(HASH, Keys::Grouping),
    t(GD, "max").shuffle(HASH, Keys::Grouping),
    t(GD, "mean").shuffle(HASH, Keys::Grouping),
    t(GD, "min").shuffle(HASH, Keys::Grouping),
    t(GD, "sum").shuffle(HASH, Keys::Grouping),
    t(GD, "pivot").shuffle(HASH, Keys::Grouping),
    t(GD, "apply").shuffle(HASH, Keys::Grouping).python(),
    t(GD, "applyInPandas")
        .shuffle(HASH, Keys::Grouping)
        .python(),
    t(GD, "applyInArrow").shuffle(HASH, Keys::Grouping).python(),
    t(GD, "applyInPandasWithState")
        .shuffle(HASH, Keys::Grouping)
        .python(),
    t(GD, "transformWithState")
        .shuffle(HASH, Keys::Grouping)
        .python(),
    t(GD, "transformWithStateInPandas")
        .shuffle(HASH, Keys::Grouping)
        .python(),
    // ---- sorting and partitioning
    t(DF, "orderBy")
        .shuffle(RANGE, Keys::Args)
        .keep()
        .commutes(Always),
    t(DF, "sort")
        .shuffle(RANGE, Keys::Args)
        .keep()
        .commutes(Always),
    t(DF, "sortWithinPartitions")
        .narrow(Narrow::SortWithin)
        .keep()
        .commutes(Always),
    t(DF, "repartition")
        .shuffle(HASH, Keys::NonNumberArgs)
        .keep()
        .commutes(Always),
    t(DF, "repartitionByRange")
        .shuffle(RANGE, Keys::Args)
        .keep()
        .commutes(Always),
    t(DF, "coalesce").keep().commutes(Always),
    t(DF, "hint").narrow(Narrow::Mark).keep().commutes(Always),
    // ---- opaque Python
    t(DF, "mapInPandas").python(),
    t(DF, "mapInArrow").python(),
    // ---- caching
    t(DF, "cache")
        .cache(Cache::Memory)
        .narrow(Narrow::Mark)
        .keep()
        .commutes(Always),
    t(DF, "persist")
        .cache(Cache::Memory)
        .narrow(Narrow::Mark)
        .keep()
        .commutes(Always),
    t(DF, "checkpoint")
        .cache(Cache::Checkpoint { local: false })
        .keep(),
    t(DF, "localCheckpoint")
        .cache(Cache::Checkpoint { local: true })
        .keep(),
    t(DF, "unpersist").effect(Effect::Unpersist).keep(),
    // ---- side effects (the result is not a plan step)
    t(DF, "createOrReplaceTempView").effect(Effect::View),
    t(DF, "createTempView").effect(Effect::View),
    t(DF, "createGlobalTempView").effect(Effect::View),
    t(DF, "createOrReplaceGlobalTempView").effect(Effect::View),
    t(DF, "registerTempTable").effect(Effect::View),
    t(DF, "printSchema").effect(Effect::Print),
    t(DF, "explain").effect(Effect::Print),
    // ---- narrow per-row steps
    t(DF, "select").narrow(Narrow::Project).cols(Cols::Select),
    t(DF, "selectExpr")
        .narrow(Narrow::Project)
        .cols(Cols::Named),
    t(DF, "withColumn").narrow(Narrow::Project),
    t(DF, "withColumns").narrow(Narrow::Project),
    t(DF, "withColumnRenamed").narrow(Narrow::Project),
    t(DF, "withColumnsRenamed").narrow(Narrow::Project),
    t(DF, "withMetadata").narrow(Narrow::Project),
    t(DF, "toDF").narrow(Narrow::Project),
    t(DF, "drop").narrow(Narrow::Project).commutes(Always),
    t(DF, "alias")
        .narrow(Narrow::Project)
        .keep()
        .commutes(Always),
    t(DF, "filter")
        .narrow(Narrow::Filter)
        .rows(Rows::Reduce)
        .keep(),
    t(DF, "where")
        .narrow(Narrow::Filter)
        .rows(Rows::Reduce)
        .keep(),
    t(DF, "dropna")
        .narrow(Narrow::Filter)
        .rows(Rows::Reduce)
        .keep(),
    t(DF, "fillna").narrow(Narrow::Fill).keep(),
    t(DF, "replace").narrow(Narrow::Fill).keep(),
    // ---- row-count steps
    t(DF, "limit").rows(Rows::Limit).keep(),
    t(DF, "sample").rows(Rows::Reduce).keep(),
    t(DF, "sampleBy").rows(Rows::Reduce).keep(),
    t(DF, "withWatermark").keep(),
    // ---- column steps
    WINDOW,
];

/// The window shuffle of `F.x().over(w)`: hash-partitioned by the spec's
/// `partitionBy` keys (the oracle's window keys fact).
pub const WINDOW: Transform = t(Ty::Column, "over").shuffle(HASH, Keys::Window);

/// The row for `recv.method(..)`, if it is a transformation the table knows.
pub fn row(recv: Ty, method: &str) -> Option<&'static Transform> {
    ROWS.iter().find(|r| r.recv == recv && r.method == method)
}

/// The row for a DataFrame method.
pub fn frame_row(method: &str) -> Option<&'static Transform> {
    row(DF, method)
}

/// The row of a typed Spark call.
pub fn of_call(sc: &SparkCall) -> Option<&'static Transform> {
    row(sc.class(), sc.method)
}

/// Reader formats whose scan parses text or goes through a remote database
/// (`csv`, `json`, `jdbc`, `xml`): costly enough to count as expensive lineage.
pub const COSTLY_FORMATS: &[&str] = &["csv", "json", "jdbc", "xml"];

/// Whether a reader format (any case) is one of [`COSTLY_FORMATS`].
pub fn costly_format(format: &str) -> bool {
    COSTLY_FORMATS.contains(&format.to_ascii_lowercase().as_str())
}

// ------------------------------------------------------------------- window keys

/// The partition keys of a window specification, from the oracle's window keys fact
/// ([`PartitionKeys`]).
#[derive(Debug, Clone, Copy)]
pub enum WindowKeys<'a> {
    /// Not known on every path (a parameter, a helper in another file, different
    /// `partitionBy` calls on different paths).
    Unknown,
    /// Built from the `Window` class without `partitionBy` keys: one partition.
    Global,
    /// The arguments of the `partitionBy(..)` that keyed it (the last one).
    Keys(&'a [Expr]),
}

impl<'a> SemanticModel<'a> {
    /// The partition keys of the window specification `spec` (`w` of `.over(w)`).
    pub fn window_keys(&self, spec: &Expr) -> WindowKeys<'a> {
        let t = self.ty_of(spec);
        if t.ty != Ty::WindowSpec {
            return WindowKeys::Unknown;
        }
        match t.facts.win_keys {
            PartitionKeys::Unknown => WindowKeys::Unknown,
            PartitionKeys::None => WindowKeys::Global,
            PartitionKeys::Call(r) => match self.partition_calls.get(&r) {
                Some(c) => WindowKeys::Keys(&c.arguments.args),
                None => WindowKeys::Unknown,
            },
        }
    }
}

/// The first `x.over(..)` call in `call`'s arguments (not inside lambdas): the step
/// computes a window over the frame (`withColumn("r", F.rank().over(w))`).
pub fn window_of(call: &ast::ExprCall) -> Option<&ast::ExprCall> {
    struct W<'e> {
        found: Option<&'e ast::ExprCall>,
    }
    impl<'e> Visitor<'e> for W<'e> {
        fn visit_expr(&mut self, e: &'e Expr) {
            if self.found.is_some() {
                return;
            }
            if let Expr::Call(c) = e
                && let Expr::Attribute(a) = &*c.func
                && a.attr.as_str() == "over"
            {
                self.found = Some(c);
                return;
            }
            if !matches!(e, Expr::Lambda(_)) {
                visitor::walk_expr(self, e);
            }
        }
    }
    let mut w = W { found: None };
    for a in call
        .arguments
        .args
        .iter()
        .chain(call.arguments.keywords.iter().map(|k| &k.value))
    {
        w.visit_expr(a);
    }
    w.found
}

// ------------------------------------------------------------------- expensive lineage

/// What makes one step of a frame chain expensive enough that recomputing the plan
/// behind the frame costs real work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cost {
    /// A row of the table that shuffles, joins or runs Python ([`Transform::expensive`]).
    Row(&'static Transform),
    /// `spark.sql(..)` whose text joins, aggregates, sorts or windows
    /// ([`crate::SqlText::is_expensive`]).
    Sql,
    /// A reader in a [`COSTLY_FORMATS`] format (`read.csv(..)`, `format("jdbc")`).
    CostlyRead,
    /// A Python UDF in the arguments.
    Udf,
    /// A window in the arguments (`F.rank().over(w)`, the [`WINDOW`] row).
    Window,
}

/// What the call `e` (`recv.<m>(..)`, `c` its call node, `recv` the receiver's type)
/// adds to the plan's cost, if anything.
pub fn call_cost(
    model: &SemanticModel,
    recv: Ty,
    m: &str,
    c: &ast::ExprCall,
    e: &Expr,
) -> Option<Cost> {
    if matches!(recv, Ty::DataFrame | Ty::GroupedData)
        && let Some(r) = row(recv, m).filter(|r| r.expensive())
    {
        return Some(Cost::Row(r));
    }
    if recv.is_session() && m == "sql" && model.sql_query(c).is_some_and(|q| q.is_expensive()) {
        return Some(Cost::Sql);
    }
    if recv == Ty::DataFrameReader
        && (COSTLY_FORMATS.contains(&m)
            || (m == "format"
                && c.arguments
                    .args
                    .first()
                    .and_then(|a| model.const_str(a))
                    .is_some_and(costly_format)))
    {
        return Some(Cost::CostlyRead);
    }
    if UdfRefs::of_call(model, e).any() {
        return Some(Cost::Udf);
    }
    window_of(c).map(|_| Cost::Window)
}

impl<'a> SemanticModel<'a> {
    /// Whether the plan behind the frame `e` has an expensive step ([`call_cost`]):
    /// along its method chain (attributes and subscripts included) and through every
    /// binding of the names it is built from, on the shared name budget
    /// ([`Hops::DEFAULT`]).
    pub fn upstream_expensive(&self, e: &Expr) -> bool {
        self.upstream_expensive_hops(e, Hops::DEFAULT)
    }

    fn upstream_expensive_hops(&self, e: &Expr, h: Hops) -> bool {
        let mut cur = e;
        loop {
            match cur {
                Expr::Call(c) if matches!(&*c.func, Expr::Attribute(_)) => {
                    let Expr::Attribute(a) = &*c.func else {
                        unreachable!()
                    };
                    let recv = &*a.value;
                    let rt = self.ty_of(recv).ty;
                    if call_cost(self, rt, a.attr.as_str(), c, cur).is_some() {
                        return true;
                    }
                    cur = recv;
                }
                Expr::Attribute(a) => cur = &a.value,
                Expr::Subscript(s) => cur = &s.value,
                Expr::Name(_) => {
                    let Some((reached, h)) = self.hop(cur, h) else {
                        return false;
                    };
                    return reached
                        .iter()
                        .filter_map(|r| r.value)
                        .any(|v| self.upstream_expensive_hops(v, h));
                }
                _ => return false,
            }
        }
    }
}

/// For a `checkpoint()` / `localCheckpoint()` call: whether it materialises the frame
/// now. `eager=False` (keyword or first argument, a literal) only marks the frame it
/// returns. `None` for any other call.
pub fn checkpoint_runs_now(sc: &SparkCall) -> Option<bool> {
    let r = of_call(sc)?;
    let Some(Cache::Checkpoint { .. }) = r.cache else {
        return None;
    };
    Some(
        !sc.arg(0, "eager")
            .is_some_and(|a| matches!(a, Expr::BooleanLiteral(b) if !b.value)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One letter per attribute: S shuffle (h/r/1 = hash/range/single), C combine
    /// (j/u/s), P python, K cache (m/c/l), E effect (v/p/u), N narrow (p/f/x/s/m),
    /// R rows (r/l/a/d), cols (k/s/j/u/p/n), commutes (a/0).
    fn code(r: &Transform) -> String {
        let mut s = String::new();
        if let Some(sh) = r.shuffle {
            s.push('S');
            s.push(match sh.part {
                Part::Hash => 'h',
                Part::Range => 'r',
                Part::Single => '1',
            });
        }
        if let Some(c) = r.combine {
            s.push('C');
            s.push(match c {
                Combine::Join => 'j',
                Combine::Union => 'u',
                Combine::SetOp => 's',
            });
        }
        if r.python {
            s.push('P');
        }
        if let Some(k) = r.cache {
            s.push('K');
            s.push(match k {
                Cache::Memory => 'm',
                Cache::Checkpoint { local: false } => 'c',
                Cache::Checkpoint { local: true } => 'l',
            });
        }
        if let Some(e) = r.effect {
            s.push('E');
            s.push(match e {
                Effect::View => 'v',
                Effect::Print => 'p',
                Effect::Unpersist => 'u',
            });
        }
        if let Some(n) = r.narrow {
            s.push('N');
            s.push(match n {
                Narrow::Project => 'p',
                Narrow::Filter => 'f',
                Narrow::Fill => 'x',
                Narrow::SortWithin => 's',
                Narrow::Mark => 'm',
            });
        }
        match r.rows {
            Rows::Other => {}
            Rows::Reduce => s.push_str("Rr"),
            Rows::Limit => s.push_str("Rl"),
            Rows::Aggregate => s.push_str("Ra"),
            Rows::Describe => s.push_str("Rd"),
        }
        s.push(match r.cols {
            Cols::Keep => 'k',
            Cols::Select => 's',
            Cols::Join => 'j',
            Cols::UnionByName => 'u',
            Cols::Named => 'p',
            Cols::Change => 'n',
        });
        match r.commutes {
            Commutes::Never => {}
            Commutes::Always => s.push('a'),
            Commutes::NoArgs => s.push('0'),
        }
        s
    }

    /// (receiver, method) → attribute code: the whole contract.
    #[test]
    fn table() {
        let cases: &[(Ty, &str, &str)] = &[
            (DF, "join", "ShCjj"),
            (DF, "crossJoin", "Cjn"),
            (DF, "lateralJoin", "Cjn"),
            (DF, "union", "Cuk"),
            (DF, "unionAll", "Cuk"),
            (DF, "unionByName", "Cuu"),
            (DF, "intersect", "ShCsRrk"),
            (DF, "intersectAll", "ShCsRrk"),
            (DF, "subtract", "ShCsRrk"),
            (DF, "exceptAll", "ShCsRrk"),
            (DF, "groupBy", "Shp"),
            (DF, "groupby", "Shp"),
            (DF, "rollup", "Shp"),
            (DF, "cube", "Shp"),
            (DF, "agg", "S1Rap"),
            (DF, "distinct", "ShRrka"),
            (DF, "dropDuplicates", "ShRrk0"),
            (DF, "drop_duplicates", "ShRrk0"),
            (DF, "dropDuplicatesWithinWatermark", "Rrk"),
            (DF, "describe", "Rdn"),
            (DF, "summary", "Rdn"),
            (GD, "agg", "Shn"),
            (GD, "avg", "Shn"),
            (GD, "count", "Shn"),
            (GD, "max", "Shn"),
            (GD, "mean", "Shn"),
            (GD, "min", "Shn"),
            (GD, "sum", "Shn"),
            (GD, "pivot", "Shn"),
            (GD, "apply", "ShPn"),
            (GD, "applyInPandas", "ShPn"),
            (GD, "applyInArrow", "ShPn"),
            (GD, "applyInPandasWithState", "ShPn"),
            (GD, "transformWithState", "ShPn"),
            (GD, "transformWithStateInPandas", "ShPn"),
            (DF, "orderBy", "Srka"),
            (DF, "sort", "Srka"),
            (DF, "sortWithinPartitions", "Nska"),
            (DF, "repartition", "Shka"),
            (DF, "repartitionByRange", "Srka"),
            (DF, "coalesce", "ka"),
            (DF, "hint", "Nmka"),
            (DF, "mapInPandas", "Pn"),
            (DF, "mapInArrow", "Pn"),
            (DF, "cache", "KmNmka"),
            (DF, "persist", "KmNmka"),
            (DF, "checkpoint", "Kck"),
            (DF, "localCheckpoint", "Klk"),
            (DF, "unpersist", "Euk"),
            (DF, "createOrReplaceTempView", "Evn"),
            (DF, "createTempView", "Evn"),
            (DF, "createGlobalTempView", "Evn"),
            (DF, "createOrReplaceGlobalTempView", "Evn"),
            (DF, "registerTempTable", "Evn"),
            (DF, "printSchema", "Epn"),
            (DF, "explain", "Epn"),
            (DF, "select", "Nps"),
            (DF, "selectExpr", "Npp"),
            (DF, "withColumn", "Npn"),
            (DF, "withColumns", "Npn"),
            (DF, "withColumnRenamed", "Npn"),
            (DF, "withColumnsRenamed", "Npn"),
            (DF, "withMetadata", "Npn"),
            (DF, "toDF", "Npn"),
            (DF, "drop", "Npna"),
            (DF, "alias", "Npka"),
            (DF, "filter", "NfRrk"),
            (DF, "where", "NfRrk"),
            (DF, "dropna", "NfRrk"),
            (DF, "fillna", "Nxk"),
            (DF, "replace", "Nxk"),
            (DF, "limit", "Rlk"),
            (DF, "sample", "Rrk"),
            (DF, "sampleBy", "Rrk"),
            (DF, "withWatermark", "k"),
            (Ty::Column, "over", "Shn"),
        ];
        for (ty, m, want) in cases {
            let r = row(*ty, m).unwrap_or_else(|| panic!("no row for {ty:?}.{m}"));
            assert_eq!(code(r), *want, "{ty:?}.{m}");
        }
        assert_eq!(cases.len(), ROWS.len(), "every row has a case");
        for (ty, m) in [
            (DF, "count"),
            (DF, "collect"),
            (GD, "cogroup"),
            (Ty::Rdd, "map"),
        ] {
            assert!(row(ty, m).is_none(), "{ty:?}.{m}");
        }
        assert_eq!(code(&WINDOW), "Shn");
        for (i, a) in ROWS.iter().enumerate() {
            assert!(
                ROWS[..i]
                    .iter()
                    .all(|b| (b.recv, b.method) != (a.recv, a.method)),
                "duplicate row {:?}.{}",
                a.recv,
                a.method
            );
        }
    }

    #[test]
    fn derived_questions() {
        let names = |f: fn(&Transform) -> bool| -> Vec<&str> {
            ROWS.iter().filter(|r| f(r)).map(|r| r.method).collect()
        };
        assert_eq!(
            names(|r| r.recv == DF && r.expensive()),
            [
                "join",
                "crossJoin",
                "lateralJoin",
                "intersect",
                "intersectAll",
                "subtract",
                "exceptAll",
                "groupBy",
                "groupby",
                "rollup",
                "cube",
                "agg",
                "distinct",
                "dropDuplicates",
                "drop_duplicates",
                "orderBy",
                "sort",
                "repartition",
                "repartitionByRange",
                "mapInPandas",
                "mapInArrow"
            ]
        );
        assert!(
            ROWS.iter()
                .filter(|r| r.recv == GD)
                .all(Transform::expensive)
        );
        assert_eq!(
            names(Transform::cheap),
            [
                "sortWithinPartitions",
                "select",
                "selectExpr",
                "withColumn",
                "withColumns",
                "withColumnRenamed",
                "withColumnsRenamed",
                "withMetadata",
                "toDF",
                "drop",
                "alias"
            ]
        );
        assert_eq!(
            names(Transform::keeps_partitions),
            [
                "hint",
                "cache",
                "persist",
                "select",
                "selectExpr",
                "withColumn",
                "withColumns",
                "withColumnRenamed",
                "withColumnsRenamed",
                "withMetadata",
                "toDF",
                "drop",
                "alias",
                "filter",
                "where",
                "dropna",
                "fillna",
                "replace"
            ]
        );
        assert_eq!(
            names(|r| r.hash_partitioned() && r.recv == DF),
            [
                "join",
                "intersect",
                "intersectAll",
                "subtract",
                "exceptAll",
                "groupBy",
                "groupby",
                "rollup",
                "cube",
                "distinct",
                "dropDuplicates",
                "drop_duplicates",
                "repartition"
            ]
        );
        assert_eq!(
            names(Transform::side_effect),
            [
                "cache",
                "persist",
                "checkpoint",
                "localCheckpoint",
                "unpersist",
                "createOrReplaceTempView",
                "createTempView",
                "createGlobalTempView",
                "createOrReplaceGlobalTempView",
                "registerTempTable",
                "printSchema",
                "explain"
            ]
        );
        assert_eq!(
            names(Transform::reshapes_only),
            ["orderBy", "sort", "repartition", "repartitionByRange"]
        );
        assert_eq!(
            names(Transform::per_key),
            [
                "join",
                "crossJoin",
                "lateralJoin",
                "groupBy",
                "groupby",
                "rollup",
                "cube",
                "over"
            ]
        );
        assert_eq!(
            names(Transform::prunes_columns),
            [
                "groupBy",
                "groupby",
                "rollup",
                "cube",
                "agg",
                "select",
                "selectExpr"
            ]
        );
        assert!(costly_format("CSV") && costly_format("jdbc") && !costly_format("delta"));
    }

    #[test]
    fn key_args_and_checkpoint_eagerness() {
        use crate::{NoSummaries, SemanticOptions, build_model};
        use ruff_text_size::TextSize;
        let src = "\
from pyspark.sql import SparkSession
spark = SparkSession.builder.getOrCreate()
df = spark.table('t')
df.groupBy('a', 'b')
df.repartition(8, 'k')
df.join(df, on='id')
df.dropDuplicates()
df.checkpoint()
df.checkpoint(eager=False)
df.localCheckpoint(False)
df.cache()
N = 2 * 4
df.repartition(N, 'k')
df.repartition(n, 'k')
";
        let module = ruff_python_parser::parse_module(src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &module,
            TextSize::of(src),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let calls: Vec<&Expr> = module
            .body
            .iter()
            .skip(3)
            .filter_map(|s| s.as_expr_stmt().map(|e| &*e.value))
            .collect();
        let keys = |e: &Expr| -> Option<usize> {
            let sc = model.spark_call(e)?;
            of_call(&sc)?
                .shuffle?
                .key_args(&model, sc.call)
                .map(|v| v.len())
        };
        assert_eq!(keys(calls[0]), Some(2));
        assert_eq!(keys(calls[1]), Some(1));
        assert_eq!(keys(calls[2]), Some(1));
        assert_eq!(keys(calls[3]), Some(0));
        let eager = |e: &Expr| checkpoint_runs_now(&model.spark_call(e).unwrap());
        assert_eq!(eager(calls[4]), Some(true));
        assert_eq!(eager(calls[5]), Some(false));
        assert_eq!(eager(calls[6]), Some(false));
        assert_eq!(eager(calls[7]), None);
        // a partition count held in a constant is no key; an unknown name may be one
        assert_eq!(keys(calls[8]), Some(1));
        assert_eq!(keys(calls[9]), Some(2));
    }

    /// Window shapes → the window keys fact (`window_keys`) and the window row's
    /// key arguments of `.over(..)`.
    #[test]
    fn window_shapes() {
        use crate::{NoSummaries, SemanticOptions, build_model};
        use ruff_text_size::{Ranged, TextSize};
        let src = "\
from pyspark.sql import SparkSession, Window, WindowSpec
from pyspark.sql import functions as F
spark = SparkSession.builder.getOrCreate()
df = spark.table('t')
def mk():
    return Window.partitionBy('m').orderBy('t')
def top(win: WindowSpec):
    return win
w1 = Window.partitionBy('k')
w2 = Window.partitionBy('a', F.col('b')).orderBy('t')
w3 = Window.orderBy('t')
w4 = w3.partitionBy('k2').rowsBetween(-1, 0)
w5 = Window.partitionBy('a').partitionBy('b')
w6 = Window.partitionBy('a') if c else Window.partitionBy('a')
if c:
    w7 = w1
else:
    w7 = w1.orderBy('t')
if c:
    w8 = Window.partitionBy('x')
else:
    w8 = Window.orderBy('t')
w9 = Window.partitionBy()
w10 = Window.partitionBy(*keys)
w11 = mk()
w12 = top(w1)
w13 = Window.partitionBy([])
w1
w2
w3
w4
w5
w6
w7
w8
w9
w10
w11
w12
w13
df.withColumn('r', F.rank().over(w2))
df.withColumn('r', F.rank().over())
df.withColumn('r', F.rank().over(window=w1))
df.withColumn('r', F.rank().over(w3))
";
        let module = ruff_python_parser::parse_module(src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &module,
            TextSize::of(src),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let text = |e: &Expr| src[e.range()].to_string();
        let shown = |k: WindowKeys| match k {
            WindowKeys::Unknown => "?".to_string(),
            WindowKeys::Global => "global".to_string(),
            WindowKeys::Keys(a) => a.iter().map(text).collect::<Vec<_>>().join(", "),
        };
        let exprs: Vec<&Expr> = module
            .body
            .iter()
            .filter_map(|s| s.as_expr_stmt().map(|e| &*e.value))
            .collect();
        let cases = [
            ("w1", "'k'"),
            ("w2", "'a', F.col('b')"),
            ("w3", "global"),
            ("w4", "'k2'"),
            // Spark replaces the keys: the last `partitionBy` wins.
            ("w5", "'b'"),
            // Two calls with the same text are still two calls.
            ("w6", "?"),
            // `orderBy` keeps the keys: the same call on both paths.
            ("w7", "'k'"),
            ("w8", "?"),
            ("w9", "global"),
            ("w10", "*keys"),
            ("w11", "'m'"),
            ("w12", "?"),
            ("w13", "global"),
        ];
        for (i, (name, want)) in cases.iter().enumerate() {
            assert_eq!(text(exprs[i]), *name);
            assert_eq!(shown(model.window_keys(exprs[i])), *want, "{name}");
        }
        let over_keys = |e: &Expr| -> Vec<String> {
            let Expr::Call(c) = e else { panic!("call") };
            let over = window_of(c).expect("over");
            let row = row(Ty::Column, "over").expect("window row");
            assert_eq!(row, &WINDOW);
            let sh = row.shuffle.expect("shuffle");
            sh.key_args(&model, over)
                .expect("window keys are key args")
                .into_iter()
                .map(text)
                .collect()
        };
        let rest = &exprs[cases.len()..];
        assert_eq!(over_keys(rest[0]), ["'a'", "F.col('b')"]);
        assert!(over_keys(rest[1]).is_empty());
        assert_eq!(over_keys(rest[2]), ["'k'"]);
        assert!(over_keys(rest[3]).is_empty());
    }
}
