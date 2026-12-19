//! "What does this transformation do to the plan?" — the ONE table of lazy DataFrame
//! and RDD steps, the transformation counterpart of [`crate::call_run`].
//!
//! A row says, for one (receiver, method) pair, whether the step shuffles (and which
//! arguments are its keys), combines its DataFrame argument into the result, runs
//! opaque Python, caches or checkpoints, has an effect even when its result is
//! discarded (a temp view, printed output), is a narrow per-partition step, which rows
//! it keeps (the oracle's [`crate::Step`] classification), which columns it keeps,
//! whether a filter on other columns commutes with it (the results are the same on
//! either side) and whether the step stops the optimizer pushing a filter through it
//! ([`Transform::stops_pushdown`]: every cache and checkpoint). Rules, the oracle and the
//! project-level analysis ask the row; they never keep their own method lists. A new transformation is
//! one row here plus a [`tests`] case.
//!
//! Argument-dependent answers stay next to their row: the shuffle keys
//! ([`Shuffle::key_args`]; a window's are the oracle's window keys fact,
//! [`SemanticModel::window_keys`]), a checkpoint's `eager=` ([`checkpoint_runs_now`]) and
//! the join type / `allowMissingColumns=` that decide whether the columns are kept
//! ([`Cols`]).
//!
//! "Is this step a cache?" is one answer read from the rows' `cache` field:
//! [`SemanticModel::cache_site`] (call, receiver, [`CacheKind`]: memory cache/persist
//! or checkpoint {local, eager}) and [`SemanticModel::cache_bindings`] (the bindings
//! holding one). Readers filter by kind and receiver type; they keep no method lists.
//! Next to them, [`SemanticModel::cache_clears`] lists the calls that drop every
//! cached frame of the session (`clearCache()`, `spark.sql("CLEAR CACHE")`).
//!
//! "Is the plan behind this frame expensive?" is one answer: [`call_cost`] says what
//! one step of a chain adds (an expensive row, expensive SQL, a costly read, a Python
//! UDF or a window in its arguments) and [`SemanticModel::upstream_expensive`] asks it
//! along the chain and through every binding a name holds. The project-level
//! analysis asks [`call_cost`] for each step it records.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr};

use crate::chain::{Budget, Unknown, Walk};
use crate::facts::PartitionKeys;
use crate::infer::call_arg;
use crate::model::SemanticModel;
use crate::reader;
use crate::spark_call::SparkCall;
use crate::types::Ty;
use crate::udf_refs::UdfRefs;
use crate::values::Hops;
use ruff_text_size::{Ranged, TextRange};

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
    /// Computed per row by Python, not an argument expression: the key of each
    /// `(key, value)` pair (`rdd.reduceByKey(f)`, RDD `join`, `partitionBy(n)`) or a key
    /// function's result (`rdd.groupBy(f)`, `sortBy(f)`).
    Computed,
    /// The `partitionBy` of the window specification (`F.x().over(w)`): the oracle's
    /// window keys fact of the `window` argument.
    Window,
    /// No keys: a keyless aggregate, an RDD `repartition(n)` (round robin).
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
    /// `None` for [`Keys::Grouping`] / [`Keys::Computed`] / [`Keys::None`]: the keys are
    /// elsewhere, not expressions, or there are none.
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
            Keys::Grouping | Keys::Computed | Keys::None => return None,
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
    /// `rdd.zip(other)`: pairs the items at the same position (no shuffle).
    Zip,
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
    /// The second item of each `(key, value)` pair: `rdd.values()`.
    Values,
}

/// Which columns, in which order, the result has. Private to the row table: callers
/// ask [`Transform::keeps_columns`] (and the other questions below), which also read
/// the call's arguments where the row alone cannot tell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Cols {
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

/// Which arguments name the columns a column-changing step adds, drops or renames
/// (their values aside). Private to the row table: callers ask
/// [`Transform::derived_shape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NameArgs {
    /// No argument names a column the step changes (or the row does not say).
    None,
    /// The leading arguments, by position or by these keywords (`withColumn`'s
    /// `colName`, `withColumnRenamed`'s `existing` and `new`).
    Lead(&'static [&'static str]),
    /// Every argument, all positional (`drop(*cols)`, `toDF(*cols)`).
    All,
}

/// Whether a filter on columns the step does not create commutes with it: the
/// results are the same with the filter on either side. Whether Spark's optimizer
/// moves the filter through by itself is a separate answer
/// ([`Transform::stops_pushdown`]).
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
    cols: Cols,
    names: NameArgs,
    pub commutes: Commutes,
    /// The result has the receiver's partition count: every narrow step, and the
    /// per-partition steps that are not [`Narrow`] (`sample`, `mapInPandas`,
    /// `checkpoint`, `withWatermark`, ..).
    pub keeps_count: bool,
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

    /// The result has the receiver's number of partitions (rows may move or go, but no
    /// partition is merged or split): what a partition count set below it reaches.
    pub fn keeps_partition_count(&self) -> bool {
        self.keeps_count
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
    /// `agg`, `groupBy`, a grouped aggregate): a `*` upstream is pruned there.
    pub fn prunes_columns(&self) -> bool {
        matches!(self.cols, Cols::Select | Cols::Named)
    }

    /// Combines two frames by position: a union or a set operation that keeps the
    /// receiver's columns (`union`, `unionAll`, `intersect`, `intersectAll`,
    /// `subtract`, `exceptAll`; not `unionByName`).
    pub fn combines_by_position(&self) -> bool {
        matches!(self.combine, Some(Combine::Union | Combine::SetOp)) && self.cols == Cols::Keep
    }

    /// The by-name method that replaces this positional combine: `unionByName` for a
    /// union; `None` for a set operation (Spark has no by-name variant).
    pub fn by_name_method(&self) -> Option<&'static str> {
        (self.combine == Some(Combine::Union) && self.cols == Cols::Keep).then_some("unionByName")
    }

    /// A projection-only step (or a per-partition sort) that does no work worth a
    /// shuffle of its own.
    pub fn cheap(&self) -> bool {
        matches!(self.narrow, Some(Narrow::Project | Narrow::SortWithin))
    }

    /// The result has exactly the receiver's columns, in the same order: a rows-only
    /// step, a `left_semi` / `left_anti` join (`how=` or the third argument, a
    /// constant), a `unionByName` without `allowMissingColumns=True`. The ONE answer
    /// to "does this step keep the frame's columns?": a new column-keeping case is an
    /// edit here.
    ///
    /// `call` is the call of the method; `None` when the method is called with its
    /// frame arguments only (a function given to `reduce`: `DataFrame.join` is then an
    /// inner join, `DataFrame.unionByName` keeps the receiver's columns).
    pub fn keeps_columns(&self, model: &SemanticModel, call: Option<&ast::ExprCall>) -> bool {
        match self.cols {
            Cols::Keep => true,
            Cols::Join => {
                let how = call.and_then(|call| {
                    call.arguments
                        .find_keyword("how")
                        .map(|k| &k.value)
                        .or_else(|| call.arguments.args.get(2))
                });
                how.and_then(|h| model.const_str(h)).is_some_and(|h| {
                    matches!(
                        h.to_ascii_lowercase().replace('_', "").as_str(),
                        "semi" | "leftsemi" | "anti" | "leftanti"
                    )
                })
            }
            Cols::UnionByName => call
                .and_then(|call| call_arg(call, 1, "allowMissingColumns"))
                .is_none_or(|a| matches!(a, Expr::BooleanLiteral(b) if !b.value)),
            Cols::Select | Cols::Named | Cols::Change => false,
        }
    }

    /// The shape of the step's result relative to its receiver, when the row says which
    /// arguments name the columns it changes and every such name is a constant string
    /// (`withColumn("fold", F.lit(i))`: the name, not the value): a hash of the method
    /// and the names, the same for every call that changes the same columns the same
    /// way. `None` for any other step, a name that is not a constant, or arguments
    /// that cannot be read one by one (`*names`, `**kwargs`).
    pub fn derived_shape(&self, model: &SemanticModel, call: &ast::ExprCall) -> Option<u64> {
        use std::hash::{Hash, Hasher};
        let args = &call.arguments;
        if args.args.iter().any(Expr::is_starred_expr)
            || args.keywords.iter().any(|k| k.arg.is_none())
        {
            return None;
        }
        let names: Vec<&str> = match self.names {
            NameArgs::None => return None,
            NameArgs::Lead(kws) => kws
                .iter()
                .enumerate()
                .map(|(i, kw)| call_arg(call, i, kw).and_then(|a| model.const_str(a)))
                .collect::<Option<_>>()?,
            NameArgs::All if !args.keywords.is_empty() => return None,
            NameArgs::All => args
                .args
                .iter()
                .map(|a| model.const_str(a))
                .collect::<Option<_>>()?,
        };
        let mut h = std::hash::DefaultHasher::new();
        self.method.hash(&mut h);
        names.hash(&mut h);
        Some(h.finish())
    }

    /// The step stops Spark's optimizer pushing a filter through it: every cache site
    /// (`cache`, `persist`, `checkpoint`, `localCheckpoint`) stores the rows it is
    /// given, so a filter written after it runs over all of them on each read.
    pub fn stops_pushdown(&self) -> bool {
        self.cache.is_some()
    }

    /// Whether a filter on other columns commutes with this call (same results
    /// either side; see [`Transform::stops_pushdown`] for whether Spark moves it).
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
        names: NameArgs::None,
        commutes: Commutes::Never,
        keeps_count: false,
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
    /// A narrow step (keeps the partition count too).
    const fn narrow(mut self, n: Narrow) -> Self {
        self.narrow = Some(n);
        self.keeps_count = true;
        self
    }
    /// Keeps the receiver's partition count without being [`Narrow`].
    const fn keeps_count(mut self) -> Self {
        self.keeps_count = true;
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
    /// These arguments name the columns the step changes.
    const fn names(mut self, n: NameArgs) -> Self {
        self.names = n;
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
const RDD: Ty = Ty::Rdd;

use Commutes::{Always, NoArgs};
const HASH: Part = Part::Hash;
const RANGE: Part = Part::Range;
const SINGLE: Part = Part::Single;

/// Every DataFrame / GroupedData / RDD transformation the rules, the oracle and the
/// project analysis distinguish: (receiver, method) → what it does to the plan.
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
    t(GD, "agg").shuffle(HASH, Keys::Grouping).cols(Cols::Named),
    t(GD, "avg").shuffle(HASH, Keys::Grouping).cols(Cols::Named),
    t(GD, "count")
        .shuffle(HASH, Keys::Grouping)
        .cols(Cols::Named),
    t(GD, "max").shuffle(HASH, Keys::Grouping).cols(Cols::Named),
    t(GD, "mean")
        .shuffle(HASH, Keys::Grouping)
        .cols(Cols::Named),
    t(GD, "min").shuffle(HASH, Keys::Grouping).cols(Cols::Named),
    t(GD, "sum").shuffle(HASH, Keys::Grouping).cols(Cols::Named),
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
    t(DF, "mapInPandas").python().keeps_count(),
    t(DF, "mapInArrow").python().keeps_count(),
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
        .keep()
        .keeps_count()
        .commutes(Always),
    t(DF, "localCheckpoint")
        .cache(Cache::Checkpoint { local: true })
        .keep()
        .keeps_count()
        .commutes(Always),
    t(DF, "unpersist")
        .effect(Effect::Unpersist)
        .keep()
        .keeps_count(),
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
    t(DF, "withColumn")
        .narrow(Narrow::Project)
        .names(NameArgs::Lead(&["colName"])),
    t(DF, "withColumns").narrow(Narrow::Project),
    t(DF, "withColumnRenamed")
        .narrow(Narrow::Project)
        .names(NameArgs::Lead(&["existing", "new"])),
    t(DF, "withColumnsRenamed").narrow(Narrow::Project),
    t(DF, "withMetadata").narrow(Narrow::Project),
    t(DF, "toDF").narrow(Narrow::Project).names(NameArgs::All),
    t(DF, "drop")
        .narrow(Narrow::Project)
        .names(NameArgs::All)
        .commutes(Always),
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
    t(DF, "sample").rows(Rows::Reduce).keep().keeps_count(),
    t(DF, "sampleBy").rows(Rows::Reduce).keep().keeps_count(),
    t(DF, "withWatermark").keep().keeps_count(),
    // ---- column steps
    WINDOW,
    // ---- RDD steps. Their functions run in Python workers; a pair RDD's key is
    // computed per row ([`Keys::Computed`]).
    t(RDD, "map").narrow(Narrow::Project).python(),
    t(RDD, "mapValues").narrow(Narrow::Project).python(),
    t(RDD, "keyBy").narrow(Narrow::Project).python(),
    t(RDD, "keys").narrow(Narrow::Project),
    t(RDD, "values").narrow(Narrow::Project).rows(Rows::Values),
    t(RDD, "flatMap").python().keeps_count(),
    t(RDD, "flatMapValues").python().keeps_count(),
    t(RDD, "mapPartitions").python().keeps_count(),
    t(RDD, "mapPartitionsWithIndex").python().keeps_count(),
    t(RDD, "filter")
        .narrow(Narrow::Filter)
        .python()
        .rows(Rows::Reduce)
        .keep(),
    t(RDD, "distinct")
        .shuffle(HASH, Keys::AllColumns)
        .rows(Rows::Reduce)
        .keep(),
    t(RDD, "sample").rows(Rows::Reduce).keep().keeps_count(),
    t(RDD, "sampleByKey")
        .rows(Rows::Reduce)
        .keep()
        .keeps_count(),
    t(RDD, "subtract")
        .shuffle(HASH, Keys::AllColumns)
        .combine(Combine::SetOp)
        .rows(Rows::Reduce)
        .keep(),
    t(RDD, "subtractByKey")
        .shuffle(HASH, Keys::Computed)
        .combine(Combine::SetOp)
        .rows(Rows::Reduce)
        .keep(),
    t(RDD, "intersection")
        .shuffle(HASH, Keys::AllColumns)
        .combine(Combine::SetOp)
        .rows(Rows::Reduce)
        .keep(),
    t(RDD, "groupByKey").shuffle(HASH, Keys::Computed),
    t(RDD, "reduceByKey").shuffle(HASH, Keys::Computed).python(),
    t(RDD, "foldByKey").shuffle(HASH, Keys::Computed).python(),
    t(RDD, "aggregateByKey")
        .shuffle(HASH, Keys::Computed)
        .python(),
    t(RDD, "combineByKey")
        .shuffle(HASH, Keys::Computed)
        .python(),
    t(RDD, "groupBy").shuffle(HASH, Keys::Computed).python(),
    t(RDD, "cogroup")
        .shuffle(HASH, Keys::Computed)
        .combine(Combine::Join),
    t(RDD, "groupWith")
        .shuffle(HASH, Keys::Computed)
        .combine(Combine::Join),
    t(RDD, "union").combine(Combine::Union).keep(),
    t(RDD, "join")
        .shuffle(HASH, Keys::Computed)
        .combine(Combine::Join),
    t(RDD, "leftOuterJoin")
        .shuffle(HASH, Keys::Computed)
        .combine(Combine::Join),
    t(RDD, "rightOuterJoin")
        .shuffle(HASH, Keys::Computed)
        .combine(Combine::Join),
    t(RDD, "fullOuterJoin")
        .shuffle(HASH, Keys::Computed)
        .combine(Combine::Join),
    t(RDD, "cartesian").combine(Combine::Join),
    t(RDD, "zip").combine(Combine::Zip),
    t(RDD, "sortBy")
        .shuffle(RANGE, Keys::Computed)
        .python()
        .keep(),
    t(RDD, "sortByKey").shuffle(RANGE, Keys::Computed).keep(),
    t(RDD, "repartition").shuffle(HASH, Keys::None).keep(),
    t(RDD, "partitionBy").shuffle(HASH, Keys::Computed).keep(),
    t(RDD, "repartitionAndSortWithinPartitions")
        .shuffle(HASH, Keys::Computed)
        .keep(),
    t(RDD, "coalesce").keep(),
    t(RDD, "cache")
        .cache(Cache::Memory)
        .narrow(Narrow::Mark)
        .keep(),
    t(RDD, "persist")
        .cache(Cache::Memory)
        .narrow(Narrow::Mark)
        .keep(),
    t(RDD, "unpersist")
        .effect(Effect::Unpersist)
        .keep()
        .keeps_count(),
    t(RDD, "setName").narrow(Narrow::Mark).keep(),
    t(RDD, "withResources").narrow(Narrow::Mark).keep(),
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

// ------------------------------------------------------------------- frame use

/// What reading `df.<attr>` (an attribute or a method of a DataFrame) does with the
/// frame's rows: [`frame_use`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrameUse {
    /// Reads only what the analysed plan or the cache manager knows (`schema`,
    /// `columns`, `dtypes`, `isStreaming`, `storageLevel`, `is_cached`): no job, no
    /// rows.
    Metadata,
    /// A side effect of the table's [`Effect`] rows: a temp view registration
    /// (`createOrReplaceTempView`, `registerTempTable`, ..: the frame is read later by
    /// SQL), printing the schema or plan (`printSchema`, `explain`: no job), or
    /// `unpersist()`.
    Effect(Effect),
    /// `cache()` / `persist()`: marks the frame for caching, lazily (no job).
    Mark,
    /// Anything else: an action, a transformation whose result is used, an unknown
    /// attribute.
    Consumes,
}

impl FrameUse {
    /// No job reads the frame's rows here and the frame is not handed on (metadata,
    /// printing the schema or plan, cache marks, `unpersist`). A temp view is handed on.
    pub fn reads_no_rows(self) -> bool {
        !matches!(self, FrameUse::Consumes | FrameUse::Effect(Effect::View))
    }

    /// Only the frame's schema / plan / cache status is asked for (metadata or printing
    /// it): a frame used this way is only probed.
    pub fn metadata_only(self) -> bool {
        matches!(self, FrameUse::Metadata | FrameUse::Effect(Effect::Print))
    }
}

/// DataFrame attributes answered from the analysed plan or the cache manager.
const FRAME_METADATA: &[&str] = &[
    "schema",
    "columns",
    "dtypes",
    "isStreaming",
    "storageLevel",
    "is_cached",
];

/// What `df.<attr>` does with a DataFrame's rows (`attr` = an attribute or a method
/// name; a method is judged by its row in the table).
pub fn frame_use(attr: &str) -> FrameUse {
    if FRAME_METADATA.contains(&attr) {
        return FrameUse::Metadata;
    }
    match frame_row(attr) {
        Some(r) if r.cache == Some(Cache::Memory) => FrameUse::Mark,
        Some(Transform {
            effect: Some(e), ..
        }) => FrameUse::Effect(*e),
        _ => FrameUse::Consumes,
    }
}

// ------------------------------------------------------------------- window keys

/// The partition keys of a window specification, from the oracle's window keys fact
/// ([`PartitionKeys`]). The one interface to that fact: rules ask
/// [`WindowKeys::global`] / [`WindowKeys::partitioned`] or read the keys.
#[derive(Debug, Clone, Copy)]
pub enum WindowKeys<'a> {
    /// Not a WindowSpec, or not known on every path (a parameter, partitioned on
    /// some paths only).
    Unknown,
    /// Built from the `Window` class without `partitionBy` keys: one partition.
    Global,
    /// Partitioned on every path, but the keys are not readable here (different
    /// `partitionBy` calls on different paths, a helper in another file).
    Keyed,
    /// The arguments of the `partitionBy(..)` that keyed it (the last one).
    Keys(&'a [Expr]),
}

impl WindowKeys<'_> {
    /// A single-partition window on every path.
    pub fn global(&self) -> bool {
        matches!(self, WindowKeys::Global)
    }

    /// Partitioned by at least one key on every path.
    pub fn partitioned(&self) -> bool {
        matches!(self, WindowKeys::Keyed | WindowKeys::Keys(_))
    }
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
            PartitionKeys::Keyed => WindowKeys::Keyed,
            PartitionKeys::Call(r) => match self.partition_calls.get(&r) {
                Some(c) => WindowKeys::Keys(&c.arguments.args),
                None => WindowKeys::Keyed,
            },
        }
    }
}

// ------------------------------------------------------------------- one group

/// Keys that put every row in ONE group (a grouping, a window's `partitionBy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OneGroup {
    /// No keys: `groupBy()` / `groupBy([])` / `groupBy(())`.
    NoKeys,
    /// Only `F.lit(<literal>)` keys (optionally aliased): every row gets the same key.
    Constant,
}

impl SemanticModel<'_> {
    /// `Some` when the keys of a grouping or `partitionBy` call (`args`) make one
    /// group. Starred or keyword arguments may carry columns, so they count as
    /// columns; plain strings are column NAMES; one list or tuple argument holds the
    /// keys.
    pub fn one_group(&self, args: &ast::Arguments) -> Option<OneGroup> {
        if !args.keywords.is_empty() {
            return None;
        }
        let keys: &[Expr] = match args.args.as_ref() {
            [Expr::List(l)] => &l.elts,
            [Expr::Tuple(t)] => &t.elts,
            all => all,
        };
        if keys.is_empty() {
            return Some(OneGroup::NoKeys);
        }
        keys.iter()
            .all(|k| self.is_constant_key(k))
            .then_some(OneGroup::Constant)
    }

    /// `F.lit(<literal>)`, also wrapped in `.alias(..)` / `.name(..)`: the same key on
    /// every row.
    pub fn is_constant_key(&self, e: &Expr) -> bool {
        let Expr::Call(c) = e else { return false };
        if let Expr::Attribute(a) = &*c.func
            && matches!(a.attr.as_str(), "alias" | "name")
        {
            return self.is_constant_key(&a.value);
        }
        self.is_spark_function(&c.func, "lit")
            && c.arguments.keywords.is_empty()
            && matches!(
                c.arguments.args.as_ref(),
                [Expr::StringLiteral(_) | Expr::NumberLiteral(_) | Expr::BooleanLiteral(_)]
            )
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
    /// A reader step naming a costly format ([`reader::step_format`],
    /// [`reader::Format::costly`]): `read.csv(..)`, `format("jdbc")`,
    /// `format(source="json")`, `load(p, format="csv")`.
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
        && reader::step_format(model, recv, m, c).is_some_and(|f| reader::costly_format(&f))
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
        let walk = Walk {
            budget: Budget::Hops(Hops::DEFAULT),
            if_arms: false,
            unknown: Unknown::Skip,
        };
        self.chain(e, walk, &mut |s| match s {
            Expr::Call(c) => match &*c.func {
                Expr::Attribute(a) => Some(&*a.value),
                _ => None,
            },
            Expr::Attribute(a) => Some(&*a.value),
            Expr::Subscript(x) => Some(&*x.value),
            _ => None,
        })
        .any_step(&mut |s| {
            let Expr::Call(c) = s else { return false };
            let Expr::Attribute(a) = &*c.func else {
                return false;
            };
            let rt = self.ty_of(&a.value).ty;
            call_cost(self, rt, a.attr.as_str(), c, s).is_some()
        })
    }
}

/// For a `checkpoint()` / `localCheckpoint()` call: whether it materialises the frame
/// now. `eager=False` (keyword or first argument, a literal) only marks the frame it
/// returns. `None` for any other call.
pub fn checkpoint_runs_now(sc: &SparkCall) -> Option<bool> {
    match cache_kind(sc)? {
        CacheKind::Checkpoint { eager, .. } => Some(eager),
        CacheKind::Memory => None,
    }
}

// ------------------------------------------------------------------ cache sites

/// What a cache site keeps and when ([`cache_kind`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CacheKind {
    /// `cache()` / `persist()`: executor memory / disk, lazily.
    Memory,
    /// `checkpoint()` (`local: false`, reliable storage) / `localCheckpoint()`
    /// (`local: true`); `eager` unless `eager=False` (keyword or first argument, a
    /// literal).
    Checkpoint { local: bool, eager: bool },
}

/// A step that caches or checkpoints its receiver ([`SemanticModel::cache_site`]).
/// `unpersist()` releases a cache and is no site.
#[derive(Debug, Clone)]
pub struct CacheSite<'e> {
    /// The call (`df.cache()`); its receiver is the cached frame.
    pub call: SparkCall<'e>,
    pub kind: CacheKind,
}

impl<'e> CacheSite<'e> {
    /// The cached frame (`df` in `df.cache()`).
    pub fn receiver(&self) -> &'e Expr {
        self.call.receiver
    }

    /// A DataFrame `cache()` / `persist()` (not an RDD's, not a checkpoint).
    pub fn frame_memory(&self) -> bool {
        self.call.is_dataframe() && self.kind == CacheKind::Memory
    }
}

/// A binding whose value is a cache site ([`SemanticModel::cache_bindings`]):
/// `x = df.cache()`, `x: T = ..`, `(x := ..)`, or a bare `df.cache()` statement
/// (a [`crate::BindingKind::CacheMarker`] of `df`).
#[derive(Debug, Clone)]
pub struct CacheBinding<'e> {
    pub id: crate::BindingId,
    pub site: CacheSite<'e>,
}

/// The cache kind of a typed Spark call, read from its row's `cache` field.
pub fn cache_kind(sc: &SparkCall) -> Option<CacheKind> {
    Some(match of_call(sc)?.cache? {
        Cache::Memory => CacheKind::Memory,
        Cache::Checkpoint { local } => CacheKind::Checkpoint {
            local,
            eager: !sc
                .arg(0, "eager")
                .is_some_and(|a| matches!(a, Expr::BooleanLiteral(b) if !b.value)),
        },
    })
}

/// Some row of this method name caches or checkpoints (checked before the receiver
/// is typed).
fn cache_method(method: &str) -> bool {
    ROWS.iter().any(|r| r.method == method && r.cache.is_some())
}

/// Some row of this method name releases a cache (`unpersist`; checked before the
/// receiver is typed).
pub(crate) fn releases_cache(method: &str) -> bool {
    ROWS.iter()
        .any(|r| r.method == method && r.effect == Some(Effect::Unpersist))
}

impl<'a> SemanticModel<'a> {
    /// `e` as a step that caches or checkpoints its receiver: `df.cache()`,
    /// `df.persist(..)`, `df.checkpoint(..)`, `df.localCheckpoint(..)`, RDD
    /// `cache()` / `persist(..)`. The one answer to "is this a cache step"; readers
    /// filter by [`CacheSite::kind`] and receiver type.
    pub fn cache_site<'e>(&self, e: &'e Expr) -> Option<CacheSite<'e>> {
        let call = self.spark_call_where(e, cache_method)?;
        let kind = cache_kind(&call)?;
        Some(CacheSite { call, kind })
    }

    /// Every binding whose value is a cache site, in binding order: assignments,
    /// annotated assignments, walruses and bare cache statements
    /// ([`crate::BindingKind::CacheMarker`]).
    pub fn cache_bindings(&self) -> Vec<CacheBinding<'a>> {
        use crate::BindingKind as K;
        self.bindings()
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                matches!(
                    b.kind,
                    K::Assign | K::AnnAssign | K::Walrus | K::CacheMarker
                )
            })
            .filter_map(|(i, b)| {
                Some(CacheBinding {
                    id: i as crate::BindingId,
                    site: self.cache_site(b.value?)?,
                })
            })
            .collect()
    }

    /// Every call in the module that drops every cached frame of the session, in
    /// source order (computed once when the model is built).
    pub fn cache_clears(&self) -> &[CacheClear] {
        &self.cache_clears
    }
}

/// How a [`CacheClear`] clears the session's caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheClearKind {
    /// `spark.catalog.clearCache()` (or a session's / `SQLContext`'s `clearCache()`).
    Call,
    /// `spark.sql("CLEAR CACHE")` (statement verb `CLEAR`).
    Sql,
}

/// A session-wide cache clear site ([`SemanticModel::cache_clears`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheClear {
    /// The call's range.
    pub range: TextRange,
    pub kind: CacheClearKind,
}

/// `e` as a session-wide cache clear.
fn cache_clear(model: &SemanticModel, e: &Expr) -> Option<CacheClear> {
    let kind = if model
        .spark_call_named(e, &["clearCache"])
        .is_some_and(|sc| matches!(sc.class(), Ty::Catalog | Ty::SparkSession | Ty::SqlContext))
    {
        CacheClearKind::Call
    } else if model
        .spark_sql(e)
        .is_some_and(|q| q.statement().verb == "CLEAR")
    {
        CacheClearKind::Sql
    } else {
        return None;
    };
    Some(CacheClear {
        range: e.range(),
        kind,
    })
}

/// Every session-wide cache clear in `module`, in source order (the build fills
/// [`SemanticModel::cache_clears`] with it).
pub(crate) fn cache_clears(model: &SemanticModel, module: &ast::ModModule) -> Vec<CacheClear> {
    struct V<'m, 'a> {
        model: &'m SemanticModel<'a>,
        out: Vec<CacheClear>,
    }
    impl<'b> Visitor<'b> for V<'_, '_> {
        fn visit_expr(&mut self, e: &'b Expr) {
            if let Some(c) = cache_clear(self.model, e) {
                self.out.push(c);
            }
            visitor::walk_expr(self, e);
        }
    }
    let mut v = V {
        model,
        out: Vec::new(),
    };
    for s in &module.body {
        v.visit_stmt(s);
    }
    v.out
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
                Combine::Zip => 'z',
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
            Rows::Values => s.push_str("Rv"),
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

    /// `df.<attr>` → what the use does with the frame's rows.
    #[test]
    fn frame_uses() {
        use FrameUse::*;
        let cases: &[(&str, FrameUse, bool, bool)] = &[
            // (attr, use, reads_no_rows, metadata_only)
            ("schema", Metadata, true, true),
            ("columns", Metadata, true, true),
            ("dtypes", Metadata, true, true),
            ("isStreaming", Metadata, true, true),
            ("storageLevel", Metadata, true, true),
            ("is_cached", Metadata, true, true),
            ("printSchema", Effect(super::Effect::Print), true, true),
            ("explain", Effect(super::Effect::Print), true, true),
            ("unpersist", Effect(super::Effect::Unpersist), true, false),
            ("cache", Mark, true, false),
            ("persist", Mark, true, false),
            (
                "createOrReplaceTempView",
                Effect(super::Effect::View),
                false,
                false,
            ),
            ("createTempView", Effect(super::Effect::View), false, false),
            (
                "createGlobalTempView",
                Effect(super::Effect::View),
                false,
                false,
            ),
            (
                "createOrReplaceGlobalTempView",
                Effect(super::Effect::View),
                false,
                false,
            ),
            (
                "registerTempTable",
                Effect(super::Effect::View),
                false,
                false,
            ),
            // Checkpoints run a job (eager by default).
            ("checkpoint", Consumes, false, false),
            ("localCheckpoint", Consumes, false, false),
            ("count", Consumes, false, false),
            ("collect", Consumes, false, false),
            ("select", Consumes, false, false),
            ("write", Consumes, false, false),
            ("rdd", Consumes, false, false),
            ("toPandas", Consumes, false, false),
            ("no_such_attr", Consumes, false, false),
        ];
        for &(attr, want, no_rows, meta) in cases {
            let got = frame_use(attr);
            assert_eq!(got, want, "{attr}");
            assert_eq!(got.reads_no_rows(), no_rows, "{attr} reads_no_rows");
            assert_eq!(got.metadata_only(), meta, "{attr} metadata_only");
        }
        // Every Effect row of the DataFrame table is answered as that effect.
        for r in ROWS.iter().filter(|r| r.recv == DF) {
            if let Some(e) = r.effect {
                assert_eq!(frame_use(r.method), Effect(e), "{}", r.method);
            }
        }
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
            (GD, "agg", "Shp"),
            (GD, "avg", "Shp"),
            (GD, "count", "Shp"),
            (GD, "max", "Shp"),
            (GD, "mean", "Shp"),
            (GD, "min", "Shp"),
            (GD, "sum", "Shp"),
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
            (DF, "checkpoint", "Kcka"),
            (DF, "localCheckpoint", "Klka"),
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
            (RDD, "map", "PNpn"),
            (RDD, "mapValues", "PNpn"),
            (RDD, "keyBy", "PNpn"),
            (RDD, "keys", "Npn"),
            (RDD, "values", "NpRvn"),
            (RDD, "flatMap", "Pn"),
            (RDD, "flatMapValues", "Pn"),
            (RDD, "mapPartitions", "Pn"),
            (RDD, "mapPartitionsWithIndex", "Pn"),
            (RDD, "filter", "PNfRrk"),
            (RDD, "distinct", "ShRrk"),
            (RDD, "sample", "Rrk"),
            (RDD, "sampleByKey", "Rrk"),
            (RDD, "subtract", "ShCsRrk"),
            (RDD, "subtractByKey", "ShCsRrk"),
            (RDD, "intersection", "ShCsRrk"),
            (RDD, "groupByKey", "Shn"),
            (RDD, "reduceByKey", "ShPn"),
            (RDD, "foldByKey", "ShPn"),
            (RDD, "aggregateByKey", "ShPn"),
            (RDD, "combineByKey", "ShPn"),
            (RDD, "groupBy", "ShPn"),
            (RDD, "cogroup", "ShCjn"),
            (RDD, "groupWith", "ShCjn"),
            (RDD, "union", "Cuk"),
            (RDD, "join", "ShCjn"),
            (RDD, "leftOuterJoin", "ShCjn"),
            (RDD, "rightOuterJoin", "ShCjn"),
            (RDD, "fullOuterJoin", "ShCjn"),
            (RDD, "cartesian", "Cjn"),
            (RDD, "zip", "Czn"),
            (RDD, "sortBy", "SrPk"),
            (RDD, "sortByKey", "Srk"),
            (RDD, "repartition", "Shk"),
            (RDD, "partitionBy", "Shk"),
            (RDD, "repartitionAndSortWithinPartitions", "Shk"),
            (RDD, "coalesce", "k"),
            (RDD, "cache", "KmNmk"),
            (RDD, "persist", "KmNmk"),
            (RDD, "unpersist", "Euk"),
            (RDD, "setName", "Nmk"),
            (RDD, "withResources", "Nmk"),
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
            (RDD, "collect"),
            (RDD, "checkpoint"),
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

    /// RDD rows: which steps shuffle (by a computed key or all columns) and which
    /// combine another RDD.
    #[test]
    fn rdd_rows() {
        let names = |f: fn(&Transform) -> bool| -> Vec<&str> {
            ROWS.iter()
                .filter(|r| r.recv == RDD && f(r))
                .map(|r| r.method)
                .collect()
        };
        assert_eq!(
            names(|r| r.shuffle.is_some_and(|s| s.keys == Keys::Computed)),
            [
                "subtractByKey",
                "groupByKey",
                "reduceByKey",
                "foldByKey",
                "aggregateByKey",
                "combineByKey",
                "groupBy",
                "cogroup",
                "groupWith",
                "join",
                "leftOuterJoin",
                "rightOuterJoin",
                "fullOuterJoin",
                "sortBy",
                "sortByKey",
                "partitionBy",
                "repartitionAndSortWithinPartitions"
            ]
        );
        assert_eq!(
            names(|r| r.combine.is_some()),
            [
                "subtract",
                "subtractByKey",
                "intersection",
                "cogroup",
                "groupWith",
                "union",
                "join",
                "leftOuterJoin",
                "rightOuterJoin",
                "fullOuterJoin",
                "cartesian",
                "zip"
            ]
        );
        assert_eq!(
            names(|r| r.rows == Rows::Reduce),
            [
                "filter",
                "distinct",
                "sample",
                "sampleByKey",
                "subtract",
                "subtractByKey",
                "intersection"
            ]
        );
    }

    #[test]
    fn derived_questions() {
        // The DataFrame / GroupedData / Column rows (RDD rows: `rdd_rows`).
        let names = |f: fn(&Transform) -> bool| -> Vec<&str> {
            ROWS.iter()
                .filter(|r| r.recv != RDD && f(r))
                .map(|r| r.method)
                .collect()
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
            names(Transform::keeps_partition_count),
            [
                "sortWithinPartitions",
                "hint",
                "mapInPandas",
                "mapInArrow",
                "cache",
                "persist",
                "checkpoint",
                "localCheckpoint",
                "unpersist",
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
                "replace",
                "sample",
                "sampleBy",
                "withWatermark"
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
                "agg",
                "avg",
                "count",
                "max",
                "mean",
                "min",
                "sum",
                "select",
                "selectExpr"
            ]
        );
        assert!(
            reader::costly_format("CSV")
                && reader::costly_format("jdbc")
                && !reader::costly_format("delta")
        );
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

    /// `cache_site` kinds and `cache_bindings` (which binding kinds hold one).
    #[test]
    fn cache_sites() {
        use crate::{BindingKind, NoSummaries, SemanticOptions, build_model};
        use ruff_text_size::TextSize;
        let src = "\
from pyspark.sql import SparkSession
spark = SparkSession.builder.getOrCreate()
df = spark.table('t')
rdd = spark.sparkContext.textFile('/p')
df.cache()
df.persist()
df.checkpoint()
df.checkpoint(eager=False)
df.localCheckpoint()
df.localCheckpoint(False)
rdd.cache()
df.unpersist()
df.filter('a')
[1].count(1)
a = df.cache()
b: object = df.persist()
(c := df.localCheckpoint())
for d in [df.cache()]:
    pass
df.cache()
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
            .skip(4)
            .take(10)
            .filter_map(|s| s.as_expr_stmt().map(|e| &*e.value))
            .collect();
        let site = |e: &Expr| {
            model
                .cache_site(e)
                .map(|s| (s.kind, s.frame_memory(), s.call.method.to_string()))
        };
        let ck = |local, eager| CacheKind::Checkpoint { local, eager };
        let want = [
            Some((CacheKind::Memory, true, "cache")),
            Some((CacheKind::Memory, true, "persist")),
            Some((ck(false, true), false, "checkpoint")),
            Some((ck(false, false), false, "checkpoint")),
            Some((ck(true, true), false, "localCheckpoint")),
            Some((ck(true, false), false, "localCheckpoint")),
            Some((CacheKind::Memory, false, "cache")),
            None,
            None,
            None,
        ];
        for (e, w) in calls.iter().zip(want) {
            assert_eq!(site(e), w.map(|(k, f, m)| (k, f, m.to_string())), "{e:?}");
        }
        let held: Vec<(String, BindingKind)> = model
            .cache_bindings()
            .iter()
            .map(|cb| {
                let b = model.binding(cb.id);
                (b.name.clone(), b.kind)
            })
            .collect();
        let names: Vec<(&str, BindingKind)> = held.iter().map(|(n, k)| (n.as_str(), *k)).collect();
        assert_eq!(
            names,
            [
                ("df", BindingKind::CacheMarker),
                ("df", BindingKind::CacheMarker),
                ("a", BindingKind::Assign),
                ("b", BindingKind::AnnAssign),
                ("c", BindingKind::Walrus),
                ("df", BindingKind::CacheMarker),
            ]
        );
    }

    /// `cache_clears`: which calls clear every cached frame of the session.
    #[test]
    fn cache_clear_sites() {
        use crate::{NoSummaries, SemanticOptions, build_model};
        use ruff_text_size::TextSize;
        let src = "\
from pyspark.sql import SparkSession, SQLContext
spark = SparkSession.builder.getOrCreate()
sqlc = SQLContext(spark.sparkContext)
df = spark.table('t')
spark.catalog.clearCache()
spark.sql('CLEAR CACHE')
spark.sql(\"clear cache\")
sqlc.clearCache()
def f(s: SparkSession):
    s.catalog.clearCache()
x = [spark.sql('CLEAR CACHE')]
spark.sql('CACHE TABLE t')
spark.sql('UNCACHE TABLE t')
spark.sql('SELECT 1')
df.unpersist()
spark.catalog.uncacheTable('t')
other.clearCache()
[1].clearCache()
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
        let got: Vec<(&str, CacheClearKind)> = model
            .cache_clears()
            .iter()
            .map(|c| (&src[c.range], c.kind))
            .collect();
        assert_eq!(
            got,
            [
                ("spark.catalog.clearCache()", CacheClearKind::Call),
                ("spark.sql('CLEAR CACHE')", CacheClearKind::Sql),
                ("spark.sql(\"clear cache\")", CacheClearKind::Sql),
                ("sqlc.clearCache()", CacheClearKind::Call),
                ("s.catalog.clearCache()", CacheClearKind::Call),
                ("spark.sql('CLEAR CACHE')", CacheClearKind::Sql),
            ]
        );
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
w14 = Window.partitionBy(F.lit(1)).orderBy('t')
w15 = w1.partitionBy([F.lit('x').alias('g')])
w16 = Window.partitionBy(F.lit(1), 'k')
w17 = Window.partitionBy(())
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
w14
w15
w16
w17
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
            WindowKeys::Keyed => "keyed".to_string(),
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
            // Two calls with the same text are still two calls: keyed, keys unread.
            ("w6", "keyed"),
            // `orderBy` keeps the keys: the same call on both paths.
            ("w7", "'k'"),
            ("w8", "?"),
            ("w9", "global"),
            ("w10", "*keys"),
            ("w11", "'m'"),
            ("w12", "?"),
            ("w13", "global"),
            // Constant keys make one partition; one real key among them does not.
            ("w14", "global"),
            ("w15", "global"),
            ("w16", "F.lit(1), 'k'"),
            ("w17", "global"),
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
