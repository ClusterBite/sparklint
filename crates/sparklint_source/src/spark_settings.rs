//! The Spark settings catalogue: what each config key is, in one place.
//!
//! One [`Row`] per key or key family: its display name (the usual casing, for
//! messages), who owns it ([`Owner`]: a SQL session setting, a launch-time core
//! setting, a Databricks session setting, a Delta table default ...), older spellings
//! Spark still reads ([`Row::aliases`]) and, for keys some check reads, a
//! [`Meaning`] tag. Checks ask the catalogue instead of matching key text: a new key,
//! alias or rename is one row. Keys are matched in any ASCII casing here, once
//! ([`lookup`], [`owner`]); [`spellings`] gives the exact spellings of a meaning for
//! readers of a recorded Spark properties map (Spark itself keeps keys case-sensitive).
//!
//! Each row also says what kind of value the setting takes ([`Kind`]: a switch, a
//! size, a duration, a number, one of a few words, free text or a list). A written
//! value is parsed ONCE by its row's kind ([`Kind::parse`], Spark's own converters in
//! [`crate::spark_conf`]) into a [`Value`]: a value that does not parse is one Spark
//! rejects, and the kind also decides how a value is shown ([`Value::shown`]), so a
//! setting's value and its default are always shown in the same unit
//! ([`default_shown`]). Spark's default is stated per row ([`Row::default`]): two keys
//! of one meaning can default differently (Delta's two compaction target sizes). A
//! threshold a check compares values with is a [`Limit`] of a kind, shown the same way.

/// Who owns a setting, which decides when a write of it takes effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Owner {
    /// A SQL session setting (`spark.sql.*`, `spark.connect.*`): changeable on a
    /// running session.
    Session,
    /// Read only when the application starts (Spark core settings, static SQL
    /// settings, cluster settings): a write on a running session has no effect.
    Launch,
    /// A Databricks session setting (`spark.databricks.*`), changeable at runtime.
    Databricks,
    /// A Delta table-property default for tables the session creates
    /// (`spark.databricks.delta.properties.defaults.*`).
    DeltaDefault,
    /// A pandas-on-Spark option stored in the session config.
    PandasOnSpark,
    /// A Delta table property (`delta.*`), set per table (`TBLPROPERTIES`, writer V2
    /// `tableProperty`, Delta builder `property`), not a session setting.
    DeltaTable,
}

/// What a key means, for the checks that read it. Several keys can share one
/// meaning (a Databricks key and its Spark counterpart, a session switch and its
/// table default); [`Row::owner`] tells them apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Meaning {
    /// Adaptive query execution on/off.
    AqeEnabled,
    /// AQE post-shuffle partition coalescing on/off.
    AqeCoalesce,
    /// AQE skew-join splitting on/off.
    AqeSkewJoin,
    /// Size limit for planning a join as a broadcast join.
    BroadcastThreshold,
    /// Size limit for AQE's runtime conversion to a broadcast join.
    AqeBroadcastThreshold,
    /// Broadcast wait timeout.
    BroadcastTimeout,
    ParquetFilterPushdown,
    OrcFilterPushdown,
    CsvFilterPushdown,
    JsonFilterPushdown,
    AvroFilterPushdown,
    /// Delta optimized writes (session switch or table default).
    OptimizeWrite,
    /// Delta auto compaction (session switch or table default).
    AutoCompact,
    /// The Databricks disk cache.
    DiskCache,
    ArrowMaxRecordsPerBatch,
    /// Plain Python UDFs exchange Arrow batches (off by default before Spark 4.2).
    PythonUdfArrow,
    /// Scan partition size.
    MaxPartitionBytes,
    /// AQE advisory post-shuffle partition size.
    AdvisoryPartitionSize,
    /// Estimated cost of opening a file, in bytes.
    FileOpenCost,
    /// AQE minimum number of coalesced partitions.
    MinPartitionNum,
    /// Spark 2.x adaptive minimum post-shuffle partition count (removed in Spark 3.0,
    /// ignored since).
    LegacyMinPostShufflePartitions,
    WholeStageCodegen,
    ParquetVectorizedReader,
    OrcVectorizedReader,
    DynamicFilePruning,
    DynamicPartitionPruning,
    /// Reuse of identical exchanges / broadcasts within a query (Spark's dynamic
    /// partition pruning reuses the join's broadcast, so it needs this by default).
    ExchangeReuse,
    DriverMaxResultSize,
    ShuffleCompress,
    ShuffleSpillCompress,
    BroadcastCompress,
    ColumnarCacheCompressed,
    DeletionVectors,
    /// How many leading columns Delta collects file statistics for (table property or
    /// its session default).
    DataSkippingNumIndexedCols,
    /// The columns Delta collects file statistics for (table property).
    DataSkippingStatsColumns,
    OptimizerExcludedRules,
    AqeOptimizerExcludedRules,
    TargetFileSize,
    /// The target file size Delta's OPTIMIZE / auto compaction write (`longConf` bytes).
    CompactionFileSize,
    StateStoreProvider,
    MaxRecordsPerFile,
    OpsOnDiffFrames,
    ShufflePartitions,
    /// Streaming file sources may infer their schema (off by default: a streaming
    /// file source without a schema fails to start).
    StreamingSchemaInference,
    /// The session's default checkpoint root for streaming queries.
    StreamingCheckpointLocation,
    /// `static` (default) or `dynamic` partition overwrite: which partitions an
    /// overwrite of a partitioned target replaces.
    PartitionOverwriteMode,
    /// Parquet reads merge the schemas of all their files (off by default; the
    /// `mergeSchema` reader option overrides it per read).
    ParquetMergeSchema,
    /// ORC reads merge the schemas of all their files (Spark 3.0+, off by default; the
    /// `mergeSchema` reader option overrides it per read).
    OrcMergeSchema,
}

/// One catalogue row: a key, or a key family (every key starting with
/// [`Row::name`]).
#[derive(Debug, Clone, Copy)]
pub struct Row {
    /// The key (or family prefix) with its usual casing.
    pub name: &'static str,
    /// `name` is a prefix: the row covers every key starting with it.
    pub family: bool,
    pub owner: Owner,
    /// Other spellings Spark reads for the same setting (older names), usual casing.
    pub aliases: &'static [&'static str],
    pub meaning: Option<Meaning>,
    /// Spark's default value, as Spark's own config text (`"10MB"`, `"300s"`, `"200"`),
    /// for the keys whose default a check states or falls back to.
    pub default: Option<&'static str>,
    /// The kind of value the setting takes (how Spark reads and checks it).
    pub kind: Kind,
    /// The per-call reader / writer option(s) that override this session setting for
    /// one read or write (`checkpointLocation` over
    /// `spark.sql.streaming.checkpointLocation`), usual casing; empty = none.
    pub options: &'static [&'static str],
    /// Values a platform accepts beyond Spark's own converter (Databricks takes
    /// `auto` for `spark.sql.shuffle.partitions`), any casing; empty = none.
    pub extra_values: &'static [&'static str],
}

/// The kind of value a setting takes: which of Spark's config converters reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// `booleanConf`: `true` / `false` in any casing ([`crate::spark_conf::boolean`]).
    Bool,
    /// `bytesConf(BYTE)`: `"10m"`, `"1g"`, `"-1"` ([`crate::spark_conf::bytes`]).
    Bytes,
    /// `timeConf(SECONDS)`: `"300"`, `"5min"`, `"1h"`, read as whole seconds
    /// ([`crate::spark_conf::time_as`]).
    Seconds,
    /// `intConf` (Java `Int`, [`crate::spark_conf::int`]).
    Int,
    /// `longConf` (Java `Long`, [`crate::spark_conf::long`]).
    Long,
    /// A `longConf` holding a size in bytes, written without a unit suffix
    /// (`"134217728"`; `"128mb"` is rejected): read like [`Kind::Long`], shown like
    /// [`Kind::Bytes`].
    ByteCount,
    /// A string with a fixed set of values, matched in any casing (Spark's
    /// `checkValues` after `toUpperCase`); the allowed values in their usual casing.
    Enum(&'static [&'static str]),
    /// Free text (a path, a class name): every value is accepted as written, quotes
    /// included.
    Text,
    /// A comma-separated list of names (`Utils.stringToSeq`: items trimmed, empty
    /// items dropped); quotes around an item are dropped too.
    List,
}

/// A setting's value as its [`Kind`] reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Value {
    Bool(bool),
    /// A size in bytes (negative = Spark's "off" / "no limit" sentinels).
    Bytes(i64),
    /// A duration in whole seconds.
    Seconds(i64),
    /// An `Int` or `Long` setting.
    Int(i64),
    /// One of the [`Kind::Enum`] values, in its usual casing.
    Enum(&'static str),
    Text(String),
    List(Vec<String>),
}

impl Kind {
    /// The value `text` means for a setting of this kind; `None` when Spark rejects
    /// it (the converter throws, or the value is not one of the allowed ones).
    pub fn parse(self, text: &str) -> Option<Value> {
        use crate::spark_conf as conv;
        Some(match self {
            Kind::Bool => Value::Bool(conv::boolean(text)?),
            Kind::Bytes => Value::Bytes(conv::bytes(text)?),
            Kind::Seconds => Value::Seconds(conv::time_as(text, conv::TimeUnit::Seconds)?),
            Kind::Int => Value::Int(i64::from(conv::int(text)?)),
            Kind::Long => Value::Int(conv::long(text)?),
            Kind::ByteCount => Value::Bytes(conv::long(text)?),
            Kind::Enum(allowed) => Value::Enum(
                allowed
                    .iter()
                    .copied()
                    .find(|a| a.eq_ignore_ascii_case(text))?,
            ),
            Kind::Text => Value::Text(text.to_string()),
            Kind::List => Value::List(
                text.split(',')
                    .map(|r| r.trim().trim_matches(|c| c == '\'' || c == '"').trim())
                    .filter(|r| !r.is_empty())
                    .map(str::to_string)
                    .collect(),
            ),
        })
    }
}

impl Value {
    /// The value as messages show it, one way per kind: sizes in the largest exact unit
    /// (`1 GB`, `128 MB`), durations in the largest whole unit (`1 h`, `5 min`, `301
    /// s`), switches as `true` / `false`, numbers in full, text and enum values as
    /// written, lists joined with `, `.
    pub fn shown(&self) -> String {
        match self {
            Value::Bool(b) => b.to_string(),
            Value::Bytes(n) => human_bytes(*n),
            Value::Seconds(s) => human_seconds(*s),
            Value::Int(n) => n.to_string(),
            Value::Enum(e) => e.to_string(),
            Value::Text(t) => t.clone(),
            Value::List(items) => items.join(", "),
        }
    }

    /// A switch that is off.
    pub fn is_false(&self) -> bool {
        *self == Value::Bool(false)
    }

    /// A switch that is on.
    pub fn is_true(&self) -> bool {
        *self == Value::Bool(true)
    }

    /// The number of a size (bytes), duration (seconds) or count.
    pub fn number(&self) -> Option<i64> {
        match self {
            Value::Bytes(n) | Value::Seconds(n) | Value::Int(n) => Some(*n),
            _ => None,
        }
    }

    /// The text of a free-text value.
    pub fn text(&self) -> Option<&str> {
        match self {
            Value::Text(t) => Some(t),
            _ => None,
        }
    }

    /// The items of a list value (empty for any other kind).
    pub fn items(&self) -> &[String] {
        match self {
            Value::List(items) => items,
            _ => &[],
        }
    }
}

/// `1073741824` → `1 GB`, `10485760` → `10 MB`, `1610612736` → `1.5 GB`. The largest
/// unit that shows the value EXACTLY (whole or one decimal) wins, so a value just past a
/// threshold never prints as the threshold itself (`1025m` → `1025 MB`, not `1.0 GB`).
pub fn human_bytes(n: i64) -> String {
    const UNITS: &[(&str, i128)] = &[
        ("TB", 1 << 40),
        ("GB", 1 << 30),
        ("MB", 1 << 20),
        ("KB", 1 << 10),
    ];
    let n = i128::from(n);
    for (u, m) in UNITS {
        if n >= *m && (n * 10) % m == 0 {
            let (whole, tenths) = (n / m, (n * 10 / m) % 10);
            return if tenths == 0 {
                format!("{whole} {u}")
            } else {
                format!("{whole}.{tenths} {u}")
            };
        }
    }
    format!("{n} bytes")
}

/// `3600` → `1 h`, `600` → `10 min`, `301` → `301 s`: the largest whole unit.
fn human_seconds(s: i64) -> String {
    if s >= 3600 && s % 3600 == 0 {
        format!("{} h", s / 3600)
    } else if s >= 60 && s % 60 == 0 {
        format!("{} min", s / 60)
    } else {
        format!("{s} s")
    }
}

/// A threshold a check compares a setting's value with: a number in the unit of a
/// [`Kind`] (bytes for a size, seconds for a duration), shown the way that kind shows a
/// value ([`Value::shown`]), so a message that states it agrees with the comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limit {
    pub kind: Kind,
    /// The threshold, in the kind's unit.
    pub n: i64,
}

impl Limit {
    /// A size limit of `n` bytes.
    pub const fn bytes(n: i64) -> Limit {
        Limit {
            kind: Kind::Bytes,
            n,
        }
    }

    /// The limit as a [`Value`] of its kind.
    pub fn value(self) -> Value {
        match self.kind {
            Kind::Bytes | Kind::ByteCount => Value::Bytes(self.n),
            Kind::Seconds => Value::Seconds(self.n),
            _ => Value::Int(self.n),
        }
    }

    /// The limit as messages show it (`16 MB`).
    pub fn shown(self) -> String {
        self.value().shown()
    }
}

/// The values of `spark.sql.sources.partitionOverwriteMode`.
const OVERWRITE_MODES: &[&str] = &["static", "dynamic"];

impl Row {
    /// Spark's default of this key read as its kind ([`Row::default`], [`Kind::parse`]).
    pub fn default_value(&self) -> Option<Value> {
        self.kind.parse(self.default?)
    }

    /// This row with Spark's default value `d` ([`Row::default`]).
    const fn with_default(mut self, d: &'static str) -> Row {
        self.default = Some(d);
        self
    }

    /// This row also takes the platform values `v` ([`Row::extra_values`]).
    const fn with_extra_values(mut self, v: &'static [&'static str]) -> Row {
        self.extra_values = v;
        self
    }

    /// This row overridden per call by the reader / writer option(s) `o`
    /// ([`Row::options`]).
    const fn with_options(mut self, o: &'static [&'static str]) -> Row {
        self.options = o;
        self
    }
}

const fn key(name: &'static str, owner: Owner, meaning: Meaning, kind: Kind) -> Row {
    Row {
        name,
        family: false,
        owner,
        aliases: &[],
        meaning: Some(meaning),
        default: None,
        kind,
        options: &[],
        extra_values: &[],
    }
}

const fn aliased(
    name: &'static str,
    owner: Owner,
    meaning: Meaning,
    kind: Kind,
    aliases: &'static [&'static str],
) -> Row {
    Row {
        name,
        family: false,
        owner,
        aliases,
        meaning: Some(meaning),
        default: None,
        kind,
        options: &[],
        extra_values: &[],
    }
}

/// A launch-time key nothing reads beyond its owner.
const fn launch(name: &'static str) -> Row {
    Row {
        name,
        family: false,
        owner: Owner::Launch,
        aliases: &[],
        meaning: None,
        default: None,
        kind: Kind::Text,
        options: &[],
        extra_values: &[],
    }
}

/// A launch-time key family.
const fn launch_family(prefix: &'static str) -> Row {
    Row {
        name: prefix,
        family: true,
        owner: Owner::Launch,
        aliases: &[],
        meaning: None,
        default: None,
        kind: Kind::Text,
        options: &[],
        extra_values: &[],
    }
}

use Kind as K;
use Meaning as M;
use Owner as O;

/// The catalogue. Keys a check reads first (in the order readers try them), then the
/// launch-time keys and families.
pub const ROWS: &[Row] = &[
    key(
        "spark.sql.adaptive.enabled",
        O::Session,
        M::AqeEnabled,
        K::Bool,
    ),
    // Databricks' own AQE switch turns AQE off the same way.
    key(
        "spark.databricks.optimizer.adaptive.enabled",
        O::Databricks,
        M::AqeEnabled,
        K::Bool,
    ),
    key(
        "spark.sql.adaptive.coalescePartitions.enabled",
        O::Session,
        M::AqeCoalesce,
        K::Bool,
    ),
    key(
        "spark.sql.adaptive.skewJoin.enabled",
        O::Session,
        M::AqeSkewJoin,
        K::Bool,
    ),
    key(
        "spark.sql.autoBroadcastJoinThreshold",
        O::Session,
        M::BroadcastThreshold,
        K::Bytes,
    )
    .with_default("10MB"),
    key(
        "spark.sql.adaptive.autoBroadcastJoinThreshold",
        O::Session,
        M::AqeBroadcastThreshold,
        K::Bytes,
    ),
    key(
        "spark.databricks.adaptive.autoBroadcastJoinThreshold",
        O::Databricks,
        M::AqeBroadcastThreshold,
        K::Bytes,
    ),
    key(
        "spark.sql.broadcastTimeout",
        O::Session,
        M::BroadcastTimeout,
        K::Seconds,
    )
    .with_default("300s"),
    key(
        "spark.sql.parquet.filterPushdown",
        O::Session,
        M::ParquetFilterPushdown,
        K::Bool,
    ),
    key(
        "spark.sql.orc.filterPushdown",
        O::Session,
        M::OrcFilterPushdown,
        K::Bool,
    ),
    key(
        "spark.sql.csv.filterPushdown.enabled",
        O::Session,
        M::CsvFilterPushdown,
        K::Bool,
    ),
    key(
        "spark.sql.json.filterPushdown.enabled",
        O::Session,
        M::JsonFilterPushdown,
        K::Bool,
    ),
    key(
        "spark.sql.avro.filterPushdown.enabled",
        O::Session,
        M::AvroFilterPushdown,
        K::Bool,
    ),
    key(
        "spark.databricks.delta.optimizeWrite.enabled",
        O::Databricks,
        M::OptimizeWrite,
        K::Bool,
    ),
    key(
        "spark.databricks.delta.autoCompact.enabled",
        O::Databricks,
        M::AutoCompact,
        K::Bool,
    ),
    key(
        "spark.databricks.delta.properties.defaults.autoOptimize.optimizeWrite",
        O::DeltaDefault,
        M::OptimizeWrite,
        K::Bool,
    ),
    key(
        "spark.databricks.delta.properties.defaults.autoOptimize.autoCompact",
        O::DeltaDefault,
        M::AutoCompact,
        K::Bool,
    ),
    key(
        "spark.databricks.io.cache.enabled",
        O::Databricks,
        M::DiskCache,
        K::Bool,
    ),
    key(
        "spark.sql.execution.arrow.maxRecordsPerBatch",
        O::Session,
        M::ArrowMaxRecordsPerBatch,
        K::Int,
    )
    .with_default("10000"),
    key(
        "spark.sql.files.maxPartitionBytes",
        O::Session,
        M::MaxPartitionBytes,
        K::Bytes,
    )
    .with_default("128MB"),
    aliased(
        "spark.sql.adaptive.advisoryPartitionSizeInBytes",
        O::Session,
        M::AdvisoryPartitionSize,
        K::Bytes,
        // Spark 3.0 name (still read as a fallback).
        &["spark.sql.adaptive.shuffle.targetPostShuffleInputSize"],
    )
    .with_default("64MB"),
    key(
        "spark.sql.files.openCostInBytes",
        O::Session,
        M::FileOpenCost,
        K::Bytes,
    )
    .with_default("4MB"),
    key(
        "spark.sql.adaptive.coalescePartitions.minPartitionNum",
        O::Session,
        M::MinPartitionNum,
        K::Int,
    ),
    // Spark 2.x name: removed in 3.0 (not a fallback of minPartitionNum), so it has its
    // own meaning.
    key(
        "spark.sql.adaptive.minNumPostShufflePartitions",
        O::Session,
        M::LegacyMinPostShufflePartitions,
        K::Text,
    ),
    key(
        "spark.sql.codegen.wholeStage",
        O::Session,
        M::WholeStageCodegen,
        K::Bool,
    ),
    key(
        "spark.sql.parquet.enableVectorizedReader",
        O::Session,
        M::ParquetVectorizedReader,
        K::Bool,
    ),
    key(
        "spark.sql.orc.enableVectorizedReader",
        O::Session,
        M::OrcVectorizedReader,
        K::Bool,
    ),
    key(
        "spark.databricks.optimizer.dynamicFilePruning",
        O::Databricks,
        M::DynamicFilePruning,
        K::Bool,
    ),
    key(
        "spark.sql.optimizer.dynamicPartitionPruning.enabled",
        O::Session,
        M::DynamicPartitionPruning,
        K::Bool,
    ),
    key(
        "spark.sql.exchange.reuse",
        O::Session,
        M::ExchangeReuse,
        K::Bool,
    ),
    key(
        "spark.driver.maxResultSize",
        O::Launch,
        M::DriverMaxResultSize,
        K::Bytes,
    )
    .with_default("1g"),
    key(
        "spark.shuffle.compress",
        O::Launch,
        M::ShuffleCompress,
        K::Bool,
    ),
    key(
        "spark.shuffle.spill.compress",
        O::Launch,
        M::ShuffleSpillCompress,
        K::Bool,
    ),
    key(
        "spark.broadcast.compress",
        O::Launch,
        M::BroadcastCompress,
        K::Bool,
    ),
    key(
        "spark.sql.inMemoryColumnarStorage.compressed",
        O::Session,
        M::ColumnarCacheCompressed,
        K::Bool,
    ),
    key(
        "spark.databricks.delta.properties.defaults.enableDeletionVectors",
        O::DeltaDefault,
        M::DeletionVectors,
        K::Bool,
    ),
    key(
        "spark.databricks.delta.properties.defaults.dataSkippingNumIndexedCols",
        O::DeltaDefault,
        M::DataSkippingNumIndexedCols,
        K::Int,
    ),
    key(
        "spark.databricks.delta.properties.defaults.dataSkippingStatsColumns",
        O::DeltaDefault,
        M::DataSkippingStatsColumns,
        K::Text,
    ),
    key(
        "spark.sql.optimizer.excludedRules",
        O::Session,
        M::OptimizerExcludedRules,
        K::List,
    ),
    key(
        "spark.sql.adaptive.optimizer.excludedRules",
        O::Session,
        M::AqeOptimizerExcludedRules,
        K::List,
    ),
    key(
        "spark.databricks.delta.properties.defaults.targetFileSize",
        O::DeltaDefault,
        M::TargetFileSize,
        K::Bytes,
    ),
    // Delta's DeltaSQLConf: plain `longConf` byte counts (`"8mb"` is rejected), each key
    // with its own default (OPTIMIZE 1 GB, auto compaction 128 MB).
    key(
        "spark.databricks.delta.optimize.maxFileSize",
        O::Databricks,
        M::CompactionFileSize,
        K::ByteCount,
    )
    .with_default("1073741824"),
    key(
        "spark.databricks.delta.autoCompact.maxFileSize",
        O::Databricks,
        M::CompactionFileSize,
        K::ByteCount,
    )
    .with_default("134217728"),
    key(
        "spark.sql.streaming.stateStore.providerClass",
        O::Session,
        M::StateStoreProvider,
        K::Text,
    ),
    key(
        "spark.sql.files.maxRecordsPerFile",
        O::Session,
        M::MaxRecordsPerFile,
        K::Long,
    )
    .with_options(&["maxRecordsPerFile"]),
    key(
        "pandas_on_Spark.compute.ops_on_diff_frames",
        O::PandasOnSpark,
        M::OpsOnDiffFrames,
        K::Bool,
    ),
    key(
        "spark.sql.shuffle.partitions",
        O::Session,
        M::ShufflePartitions,
        K::Int,
    )
    .with_default("200")
    // Databricks auto-optimized shuffle.
    .with_extra_values(&["auto"]),
    key(
        "spark.sql.execution.pythonUDF.arrow.enabled",
        O::Session,
        M::PythonUdfArrow,
        K::Bool,
    ),
    key(
        "spark.sql.streaming.schemaInference",
        O::Session,
        M::StreamingSchemaInference,
        K::Bool,
    )
    .with_default("false"),
    key(
        "spark.sql.streaming.checkpointLocation",
        O::Session,
        M::StreamingCheckpointLocation,
        K::Text,
    )
    .with_options(&["checkpointLocation"]),
    key(
        "spark.sql.sources.partitionOverwriteMode",
        O::Session,
        M::PartitionOverwriteMode,
        K::Enum(OVERWRITE_MODES),
    )
    .with_default("static")
    .with_options(&["partitionOverwriteMode"]),
    key(
        "spark.sql.parquet.mergeSchema",
        O::Session,
        M::ParquetMergeSchema,
        K::Bool,
    )
    .with_default("false")
    .with_options(&["mergeSchema"]),
    key(
        "spark.sql.orc.mergeSchema",
        O::Session,
        M::OrcMergeSchema,
        K::Bool,
    )
    .with_default("false")
    .with_options(&["mergeSchema"]),
    // Delta table properties some check reads (never session settings).
    key(
        "delta.dataSkippingNumIndexedCols",
        O::DeltaTable,
        M::DataSkippingNumIndexedCols,
        K::Int,
    ),
    key(
        "delta.dataSkippingStatsColumns",
        O::DeltaTable,
        M::DataSkippingStatsColumns,
        K::Text,
    ),
    key(
        "delta.autoOptimize.optimizeWrite",
        O::DeltaTable,
        M::OptimizeWrite,
        K::Bool,
    ),
    key(
        "delta.autoOptimize.autoCompact",
        O::DeltaTable,
        M::AutoCompact,
        K::Bool,
    ),
    key(
        "delta.enableDeletionVectors",
        O::DeltaTable,
        M::DeletionVectors,
        K::Bool,
    ),
    key(
        "delta.targetFileSize",
        O::DeltaTable,
        M::TargetFileSize,
        K::Bytes,
    ),
    // Launch-time keys. Spark's SQL config registers only `spark.sql.*` /
    // `spark.connect.*` keys, so a core key set on a running session is rejected
    // (registered keys) or stored where nothing reads it; the static SQL settings
    // below are fixed when the session starts.
    launch("spark.serializer"),
    launch("spark.master"),
    launch("spark.scheduler.mode"),
    launch("spark.sql.extensions"),
    launch("spark.sql.catalogImplementation"),
    // Explicitly accepted on a running session, but nothing reads the new value.
    launch("spark.default.parallelism"),
    launch("spark.local.dir"),
    launch("spark.sql.warehouse.dir"),
    launch("spark.cores.max"),
    // Spark core's own config families (shuffle, UI, `spark.eventLog.*`, Python workers, RPC,
    // scheduling, ...). `spark.storage.` is left out: Azure Synapse reads
    // `spark.storage.synapse.*` from the running session.
    launch_family("spark.executor."),
    launch_family("spark.executorEnv."),
    launch_family("spark.driver."),
    launch_family("spark.dynamicAllocation."),
    launch_family("spark.jars"),
    launch_family("spark.submit."),
    launch_family("spark.memory."),
    launch_family("spark.databricks.cluster."),
    launch_family("spark.yarn."),
    launch_family("spark.kubernetes."),
    launch_family("spark.task."),
    launch_family("spark.shuffle."),
    launch_family("spark.ui."),
    launch_family("spark.eventLog."),
    launch_family("spark.python."),
    launch_family("spark.kryo"),
    launch_family("spark.io."),
    launch_family("spark.rdd."),
    launch_family("spark.broadcast."),
    launch_family("spark.reducer."),
    launch_family("spark.cleaner."),
    launch_family("spark.locality."),
    launch_family("spark.network."),
    launch_family("spark.rpc."),
    launch_family("spark.speculation"),
    launch_family("spark.excludeOnFailure."),
    launch_family("spark.files."),
    launch_family("spark.checkpoint."),
];

/// A key found in the catalogue: its row and the spelling it matched (usual casing).
#[derive(Debug, Clone, Copy)]
pub struct Known {
    pub row: &'static Row,
    /// The row's name or the alias that matched, with its usual casing.
    pub name: &'static str,
}

impl Known {
    pub fn meaning(&self) -> Option<Meaning> {
        self.row.meaning
    }

    pub fn owner(&self) -> Owner {
        self.row.owner
    }

    /// Spark's default value of the key ([`Row::default`]).
    pub fn default(&self) -> Option<&'static str> {
        self.row.default
    }

    /// Spark's default of this key read as its kind ([`Row::default_value`]).
    pub fn default_value(&self) -> Option<Value> {
        self.row.default_value()
    }

    /// The kind of value the key takes ([`Row::kind`]).
    pub fn kind(&self) -> Kind {
        self.row.kind
    }

    /// `text` read as this key's kind ([`Kind::parse`]; `None` = Spark rejects it).
    pub fn parse(&self, text: &str) -> Option<Value> {
        self.row.kind.parse(text)
    }

    /// Spark (or the platform owning the key) can't read `text` as this key's value:
    /// the kind parse fails and no platform takes the value either
    /// ([`Row::extra_values`]). Every owner counts (Databricks keys, launch-time keys,
    /// Delta defaults included): the value fails when it is read, so it sets nothing.
    pub fn unreadable(&self, text: &str) -> bool {
        self.parse(text).is_none()
            && !self
                .row
                .extra_values
                .iter()
                .any(|v| v.eq_ignore_ascii_case(text))
    }
}

/// The one key normalisation for matching: ASCII lower case.
pub fn fold(key: &str) -> String {
    key.to_ascii_lowercase()
}

fn starts_with_ignore_case(key: &str, prefix: &str) -> bool {
    key.len() >= prefix.len()
        && key.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

/// The single-key row (not a family) whose name or alias is `key`, in any casing.
pub fn lookup(key: &str) -> Option<Known> {
    ROWS.iter().filter(|r| !r.family).find_map(|row| {
        std::iter::once(row.name)
            .chain(row.aliases.iter().copied())
            .find(|n| n.eq_ignore_ascii_case(key))
            .map(|name| Known { row, name })
    })
}

/// Who owns `key` (any casing, surrounding whitespace ignored): its own row, else the
/// first family it belongs to; `None` for a key the catalogue does not know.
pub fn owner(key: &str) -> Option<Owner> {
    let key = key.trim();
    lookup(key).map(|k| k.owner()).or_else(|| {
        ROWS.iter()
            .find(|r| r.family && starts_with_ignore_case(key, r.name))
            .map(|r| r.owner)
    })
}

/// `key` is read only when the application starts ([`Owner::Launch`]).
pub fn launch_time(key: &str) -> bool {
    owner(key) == Some(Owner::Launch)
}

/// Spark's default value of the setting `meaning` (its first catalogue row that states
/// one, [`Row::default`]).
pub fn default_of(meaning: Meaning) -> Option<&'static str> {
    ROWS.iter()
        .filter(|r| !r.family && r.meaning == Some(meaning))
        .find_map(|r| r.default)
}

/// Spark's default of the setting `meaning` read as its row's kind ([`default_of`],
/// [`Kind::parse`]).
pub fn default_value(meaning: Meaning) -> Option<Value> {
    ROWS.iter()
        .filter(|r| !r.family && r.meaning == Some(meaning))
        .find_map(|r| r.kind.parse(r.default?))
}

/// Spark's default of the setting `meaning` as messages show it ([`Value::shown`]: the
/// same unit as the setting's own value).
pub fn default_shown(meaning: Meaning) -> Option<String> {
    default_value(meaning).map(|v| v.shown())
}

/// The setting `meaning`'s session row (the first non-family row): its kind and the
/// per-call options that override it ([`Row::options`]).
pub fn row_of(meaning: Meaning) -> Option<&'static Row> {
    ROWS.iter()
        .find(|r| !r.family && r.meaning == Some(meaning))
}

/// The display name of the setting `meaning` (its first catalogue row's name).
pub fn name_of(meaning: Meaning) -> Option<&'static str> {
    spellings(meaning).next()
}

/// Every exact spelling of `meaning` (row names, then their aliases), in catalogue
/// order: for looking a setting up in a recorded Spark properties map.
pub fn spellings(meaning: Meaning) -> impl Iterator<Item = &'static str> {
    ROWS.iter()
        .filter(move |r| !r.family && r.meaning == Some(meaning))
        .flat_map(|r| std::iter::once(r.name).chain(r.aliases.iter().copied()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A value no parser of the key takes is unreadable, whoever owns the key; a
    /// platform value Spark does not know (Databricks' `auto` shuffle partitions) and
    /// free text are not.
    #[test]
    fn unreadable_values() {
        for (key, text, refused) in [
            ("spark.sql.adaptive.enabled", "nope", true),
            ("spark.sql.adaptive.enabled", "FALSE", false),
            (
                "spark.sql.adaptive.shuffle.targetPostShuffleInputSize",
                "big",
                true,
            ),
            ("spark.sql.shuffle.partitions", "auto", false),
            ("spark.sql.shuffle.partitions", "many", true),
            ("spark.sql.sources.partitionOverwriteMode", "both", true),
            ("spark.sql.streaming.checkpointLocation", "'/x'", false),
            ("spark.sql.adaptive.minNumPostShufflePartitions", "x", false),
            ("spark.databricks.optimizer.adaptive.enabled", "nope", true),
            ("spark.driver.maxResultSize", "lots", true),
            ("spark.driver.maxResultSize", "4g", false),
            (
                "spark.databricks.delta.properties.defaults.autoOptimize.optimizeWrite",
                "nope",
                true,
            ),
        ] {
            let k = lookup(key).unwrap();
            assert_eq!(k.unreadable(text), refused, "{key} = {text}");
        }
    }

    /// Per-call reader / writer options sit only on session rows and are looked up by
    /// the setting's meaning.
    #[test]
    fn per_call_options() {
        for r in ROWS.iter().filter(|r| !r.options.is_empty()) {
            assert_eq!(r.owner, Owner::Session, "{}", r.name);
            assert!(!r.family && r.meaning.is_some(), "{}", r.name);
        }
        let options = |m| row_of(m).map(|r| r.options);
        assert_eq!(
            options(Meaning::StreamingCheckpointLocation),
            Some(&["checkpointLocation"][..])
        );
        assert_eq!(
            options(Meaning::PartitionOverwriteMode),
            Some(&["partitionOverwriteMode"][..])
        );
        assert_eq!(
            options(Meaning::MaxRecordsPerFile),
            Some(&["maxRecordsPerFile"][..])
        );
        for m in [Meaning::ParquetMergeSchema, Meaning::OrcMergeSchema] {
            assert_eq!(options(m), Some(&["mergeSchema"][..]), "{m:?}");
        }
        assert_eq!(options(Meaning::StreamingSchemaInference), Some(&[][..]));
    }

    #[test]
    fn rows_are_well_formed() {
        let mut seen: Vec<String> = Vec::new();
        for r in ROWS {
            for n in std::iter::once(r.name).chain(r.aliases.iter().copied()) {
                assert_eq!(n.trim(), n, "{n}");
                let f = fold(n);
                assert!(!seen.contains(&f), "{n} listed twice");
                seen.push(f);
            }
            if r.family {
                assert!(r.aliases.is_empty() && r.meaning.is_none(), "{}", r.name);
            }
            // A key inside a launch-time family is launch-time itself.
            if !r.family
                && ROWS.iter().any(|f| {
                    f.family && f.owner == Owner::Launch && starts_with_ignore_case(r.name, f.name)
                })
            {
                assert_eq!(r.owner, Owner::Launch, "{}", r.name);
            }
            // Owners follow the key's namespace.
            if !r.family && r.owner != Owner::Launch {
                let want = if r
                    .name
                    .starts_with("spark.databricks.delta.properties.defaults.")
                {
                    Owner::DeltaDefault
                } else if r.name.starts_with("spark.databricks.") {
                    Owner::Databricks
                } else if r.name.starts_with("spark.sql.") {
                    Owner::Session
                } else if r.name.starts_with("delta.") {
                    Owner::DeltaTable
                } else {
                    Owner::PandasOnSpark
                };
                assert_eq!(r.owner, want, "{}", r.name);
            }
        }
    }

    #[test]
    fn lookup_any_casing_and_aliases() {
        let k = lookup("SPARK.SQL.ADAPTIVE.ENABLED").unwrap();
        assert_eq!(k.name, "spark.sql.adaptive.enabled");
        assert_eq!(k.meaning(), Some(Meaning::AqeEnabled));
        assert_eq!(k.owner(), Owner::Session);
        let k = lookup("spark.sql.adaptive.shuffle.targetpostshuffleinputsize").unwrap();
        assert_eq!(
            k.name,
            "spark.sql.adaptive.shuffle.targetPostShuffleInputSize"
        );
        assert_eq!(k.meaning(), Some(Meaning::AdvisoryPartitionSize));
        assert!(lookup("spark.sql.adaptive").is_none());
        // Families are no single keys.
        assert!(lookup("spark.executor.").is_none());
    }

    #[test]
    fn owners_and_launch_time() {
        for (key, want) in [
            ("spark.executor.memory", Some(Owner::Launch)),
            ("SPARK.EXECUTORENV.PYSPARK_PYTHON", Some(Owner::Launch)),
            (" spark.driver.maxResultSize ", Some(Owner::Launch)),
            ("spark.jars.packages", Some(Owner::Launch)),
            ("spark.kryoserializer.buffer.max", Some(Owner::Launch)),
            ("spark.speculation", Some(Owner::Launch)),
            ("spark.sql.catalogimplementation", Some(Owner::Launch)),
            ("spark.default.parallelism", Some(Owner::Launch)),
            ("spark.databricks.cluster.profile", Some(Owner::Launch)),
            ("spark.sql.shuffle.partitions", Some(Owner::Session)),
            ("spark.databricks.io.cache.enabled", Some(Owner::Databricks)),
            (
                "spark.databricks.delta.properties.defaults.targetFileSize",
                Some(Owner::DeltaDefault),
            ),
            ("DELTA.dataSkippingStatsColumns", Some(Owner::DeltaTable)),
            ("spark.storage.synapse.x", None),
            ("spark.sql.anything", None),
            ("spark.app.name", None),
        ] {
            assert_eq!(owner(key), want, "{key}");
            assert_eq!(launch_time(key), want == Some(Owner::Launch), "{key}");
        }
    }

    #[test]
    fn defaults_are_spark_values() {
        use crate::spark_conf::{TimeUnit, bytes, time_as};
        for r in ROWS {
            let Some(d) = r.default else { continue };
            assert!(!r.family, "{}", r.name);
            assert!(r.kind.parse(d).is_some(), "{}: {d}", r.name);
        }
        assert_eq!(
            default_value(Meaning::PartitionOverwriteMode),
            Some(Value::Enum("static"))
        );
        assert_eq!(
            default_of(Meaning::BroadcastThreshold).and_then(bytes),
            Some(10 << 20)
        );
        assert_eq!(
            default_of(Meaning::BroadcastTimeout).and_then(|d| time_as(d, TimeUnit::Seconds)),
            Some(300)
        );
        assert_eq!(default_of(Meaning::ShufflePartitions), Some("200"));
        assert_eq!(default_of(Meaning::AqeEnabled), None);
        assert_eq!(
            lookup("spark.sql.files.maxpartitionbytes").and_then(|k| k.default()),
            Some("128MB")
        );
        assert_eq!(
            name_of(Meaning::ShufflePartitions),
            Some("spark.sql.shuffle.partitions")
        );
    }

    #[test]
    fn spellings_in_catalogue_order() {
        assert_eq!(
            spellings(Meaning::AqeEnabled).collect::<Vec<_>>(),
            [
                "spark.sql.adaptive.enabled",
                "spark.databricks.optimizer.adaptive.enabled"
            ]
        );
        assert_eq!(
            spellings(Meaning::MinPartitionNum).collect::<Vec<_>>(),
            ["spark.sql.adaptive.coalescePartitions.minPartitionNum"]
        );
        assert_eq!(
            spellings(Meaning::LegacyMinPostShufflePartitions).collect::<Vec<_>>(),
            ["spark.sql.adaptive.minNumPostShufflePartitions"]
        );
    }

    /// One table per kind: what parses (and to which value), what Spark rejects, and
    /// how the value is shown.
    #[test]
    fn kinds_parse_reject_and_show() {
        use Value as V;
        let cases: &[(Kind, &str, Option<Value>, &str)] = &[
            (Kind::Bool, "false", Some(V::Bool(false)), "false"),
            (Kind::Bool, " TRUE ", Some(V::Bool(true)), "true"),
            (Kind::Bool, "'false'", None, ""),
            (Kind::Bool, "0", None, ""),
            (Kind::Bytes, "32g", Some(V::Bytes(32 << 30)), "32 GB"),
            (Kind::Bytes, "1g", Some(V::Bytes(1 << 30)), "1 GB"),
            (Kind::Bytes, "10485760", Some(V::Bytes(10 << 20)), "10 MB"),
            (Kind::Bytes, "1025m", Some(V::Bytes(1025 << 20)), "1025 MB"),
            (Kind::Bytes, "-1", Some(V::Bytes(-1)), "-1 bytes"),
            (Kind::Bytes, "1.5g", None, ""),
            (Kind::Bytes, "'16m'", None, ""),
            (Kind::Bytes, "auto", None, ""),
            (Kind::Seconds, "3600", Some(V::Seconds(3600)), "1 h"),
            (Kind::Seconds, "300s", Some(V::Seconds(300)), "5 min"),
            (Kind::Seconds, "10min", Some(V::Seconds(600)), "10 min"),
            (Kind::Seconds, "301", Some(V::Seconds(301)), "301 s"),
            (Kind::Seconds, "1500ms", Some(V::Seconds(1)), "1 s"),
            (Kind::Seconds, "-1", Some(V::Seconds(-1)), "-1 s"),
            (Kind::Seconds, "10sec", None, ""),
            (Kind::Seconds, "1.5h", None, ""),
            (Kind::Int, " 400 ", Some(V::Int(400)), "400"),
            (Kind::Int, "-1", Some(V::Int(-1)), "-1"),
            (Kind::Int, "2147483648", None, ""),
            (Kind::Int, "10k", None, ""),
            (
                Kind::Long,
                "2147483648",
                Some(V::Int(2_147_483_648)),
                "2147483648",
            ),
            (Kind::Long, "1e6", None, ""),
            (Kind::ByteCount, "1048576", Some(V::Bytes(1 << 20)), "1 MB"),
            (
                Kind::ByteCount,
                "16777215",
                Some(V::Bytes((16 << 20) - 1)),
                "16777215 bytes",
            ),
            (Kind::ByteCount, "8mb", None, ""),
            (Kind::ByteCount, "-1", Some(V::Bytes(-1)), "-1 bytes"),
            (
                Kind::Enum(OVERWRITE_MODES),
                "DYNAMIC",
                Some(V::Enum("dynamic")),
                "dynamic",
            ),
            (Kind::Enum(OVERWRITE_MODES), "'dynamic'", None, ""),
            (Kind::Enum(OVERWRITE_MODES), "auto", None, ""),
            (
                Kind::Text,
                "'/chk'",
                Some(V::Text("'/chk'".into())),
                "'/chk'",
            ),
            (
                Kind::List,
                "a.B, 'c.D', ,",
                Some(V::List(vec!["a.B".into(), "c.D".into()])),
                "a.B, c.D",
            ),
            (Kind::List, " ", Some(V::List(vec![])), ""),
        ];
        for (kind, text, want, shown) in cases {
            let got = kind.parse(text);
            assert_eq!(&got, want, "{kind:?} {text:?}");
            if let Some(v) = got {
                assert_eq!(v.shown(), *shown, "{kind:?} {text:?}");
            }
        }
    }

    /// A setting's value and its default are shown in the same unit.
    #[test]
    fn defaults_shown_like_values() {
        for (m, want) in [
            (Meaning::BroadcastTimeout, "5 min"),
            (Meaning::DriverMaxResultSize, "1 GB"),
            (Meaning::MaxPartitionBytes, "128 MB"),
            (Meaning::FileOpenCost, "4 MB"),
            (Meaning::ArrowMaxRecordsPerBatch, "10000"),
            (Meaning::ShufflePartitions, "200"),
            (Meaning::StreamingSchemaInference, "false"),
        ] {
            assert_eq!(default_shown(m).as_deref(), Some(want), "{m:?}");
        }
        assert_eq!(default_shown(Meaning::AqeEnabled), None);
        // Two keys of one meaning with their own defaults: each row states its own.
        for (key, want) in [
            ("spark.databricks.delta.optimize.maxFileSize", "1 GB"),
            ("spark.databricks.delta.autoCompact.maxFileSize", "128 MB"),
        ] {
            let shown = lookup(key)
                .and_then(|k| k.default_value())
                .map(|v| v.shown());
            assert_eq!(shown.as_deref(), Some(want), "{key}");
        }
    }

    /// A limit compares in its kind's unit and is shown like a value of that kind.
    #[test]
    fn limits_shown_like_values() {
        for (l, want) in [
            (Limit::bytes(16 << 20), "16 MB"),
            (Limit::bytes(8 << 30), "8 GB"),
            (Limit::bytes(3 << 29), "1.5 GB"),
            (
                Limit {
                    kind: Kind::Seconds,
                    n: 300,
                },
                "5 min",
            ),
            (
                Limit {
                    kind: Kind::Int,
                    n: 500,
                },
                "500",
            ),
        ] {
            assert_eq!(l.shown(), want, "{l:?}");
        }
    }

    #[test]
    fn human_bytes_is_exact() {
        let cases: &[(i64, &str)] = &[
            (1 << 30, "1 GB"),
            (3 << 29, "1.5 GB"),
            (1025 << 20, "1025 MB"),
            (2049 << 20, "2049 MB"),
            (8191 << 10, "8191 KB"),
            (10 << 20, "10 MB"),
            (4096, "4 KB"),
            ((1 << 30) + 1, "1073741825 bytes"),
            (512, "512 bytes"),
            (4 << 50, "4096 TB"),
            (i64::MAX, "9223372036854775807 bytes"),
        ];
        for (n, want) in cases {
            assert_eq!(human_bytes(*n), *want, "{n}");
        }
    }
}
