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
//! Values are read by [`crate::spark_conf`].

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
    StateStoreProvider,
    MaxRecordsPerFile,
    OpsOnDiffFrames,
    ShufflePartitions,
    /// Streaming file sources may infer their schema (off by default: a streaming
    /// file source without a schema fails to start).
    StreamingSchemaInference,
    /// The session's default checkpoint root for streaming queries.
    StreamingCheckpointLocation,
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
}

impl Row {
    /// This row with Spark's default value `d` ([`Row::default`]).
    const fn with_default(mut self, d: &'static str) -> Row {
        self.default = Some(d);
        self
    }
}

const fn key(name: &'static str, owner: Owner, meaning: Meaning) -> Row {
    Row {
        name,
        family: false,
        owner,
        aliases: &[],
        meaning: Some(meaning),
        default: None,
    }
}

const fn aliased(
    name: &'static str,
    owner: Owner,
    meaning: Meaning,
    aliases: &'static [&'static str],
) -> Row {
    Row {
        name,
        family: false,
        owner,
        aliases,
        meaning: Some(meaning),
        default: None,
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
    }
}

use Meaning as M;
use Owner as O;

/// The catalogue. Keys a check reads first (in the order readers try them), then the
/// launch-time keys and families.
pub const ROWS: &[Row] = &[
    key("spark.sql.adaptive.enabled", O::Session, M::AqeEnabled),
    // Databricks' own AQE switch turns AQE off the same way.
    key(
        "spark.databricks.optimizer.adaptive.enabled",
        O::Databricks,
        M::AqeEnabled,
    ),
    key(
        "spark.sql.adaptive.coalescePartitions.enabled",
        O::Session,
        M::AqeCoalesce,
    ),
    key(
        "spark.sql.adaptive.skewJoin.enabled",
        O::Session,
        M::AqeSkewJoin,
    ),
    key(
        "spark.sql.autoBroadcastJoinThreshold",
        O::Session,
        M::BroadcastThreshold,
    )
    .with_default("10MB"),
    key(
        "spark.sql.adaptive.autoBroadcastJoinThreshold",
        O::Session,
        M::AqeBroadcastThreshold,
    ),
    key(
        "spark.databricks.adaptive.autoBroadcastJoinThreshold",
        O::Databricks,
        M::AqeBroadcastThreshold,
    ),
    key(
        "spark.sql.broadcastTimeout",
        O::Session,
        M::BroadcastTimeout,
    )
    .with_default("300s"),
    key(
        "spark.sql.parquet.filterPushdown",
        O::Session,
        M::ParquetFilterPushdown,
    ),
    key(
        "spark.sql.orc.filterPushdown",
        O::Session,
        M::OrcFilterPushdown,
    ),
    key(
        "spark.sql.csv.filterPushdown.enabled",
        O::Session,
        M::CsvFilterPushdown,
    ),
    key(
        "spark.sql.json.filterPushdown.enabled",
        O::Session,
        M::JsonFilterPushdown,
    ),
    key(
        "spark.sql.avro.filterPushdown.enabled",
        O::Session,
        M::AvroFilterPushdown,
    ),
    key(
        "spark.databricks.delta.optimizeWrite.enabled",
        O::Databricks,
        M::OptimizeWrite,
    ),
    key(
        "spark.databricks.delta.autoCompact.enabled",
        O::Databricks,
        M::AutoCompact,
    ),
    key(
        "spark.databricks.delta.properties.defaults.autoOptimize.optimizeWrite",
        O::DeltaDefault,
        M::OptimizeWrite,
    ),
    key(
        "spark.databricks.delta.properties.defaults.autoOptimize.autoCompact",
        O::DeltaDefault,
        M::AutoCompact,
    ),
    key(
        "spark.databricks.io.cache.enabled",
        O::Databricks,
        M::DiskCache,
    ),
    key(
        "spark.sql.execution.arrow.maxRecordsPerBatch",
        O::Session,
        M::ArrowMaxRecordsPerBatch,
    )
    .with_default("10000"),
    key(
        "spark.sql.files.maxPartitionBytes",
        O::Session,
        M::MaxPartitionBytes,
    )
    .with_default("128MB"),
    aliased(
        "spark.sql.adaptive.advisoryPartitionSizeInBytes",
        O::Session,
        M::AdvisoryPartitionSize,
        // Spark 3.0 name (still read as a fallback).
        &["spark.sql.adaptive.shuffle.targetPostShuffleInputSize"],
    )
    .with_default("64MB"),
    key(
        "spark.sql.files.openCostInBytes",
        O::Session,
        M::FileOpenCost,
    )
    .with_default("4MB"),
    key(
        "spark.sql.adaptive.coalescePartitions.minPartitionNum",
        O::Session,
        M::MinPartitionNum,
    ),
    // Spark 2.x name: removed in 3.0 (not a fallback of minPartitionNum), so it has its
    // own meaning.
    key(
        "spark.sql.adaptive.minNumPostShufflePartitions",
        O::Session,
        M::LegacyMinPostShufflePartitions,
    ),
    key(
        "spark.sql.codegen.wholeStage",
        O::Session,
        M::WholeStageCodegen,
    ),
    key(
        "spark.sql.parquet.enableVectorizedReader",
        O::Session,
        M::ParquetVectorizedReader,
    ),
    key(
        "spark.sql.orc.enableVectorizedReader",
        O::Session,
        M::OrcVectorizedReader,
    ),
    key(
        "spark.databricks.optimizer.dynamicFilePruning",
        O::Databricks,
        M::DynamicFilePruning,
    ),
    key(
        "spark.sql.optimizer.dynamicPartitionPruning.enabled",
        O::Session,
        M::DynamicPartitionPruning,
    ),
    key("spark.sql.exchange.reuse", O::Session, M::ExchangeReuse),
    key(
        "spark.driver.maxResultSize",
        O::Launch,
        M::DriverMaxResultSize,
    )
    .with_default("1g"),
    key("spark.shuffle.compress", O::Launch, M::ShuffleCompress),
    key(
        "spark.shuffle.spill.compress",
        O::Launch,
        M::ShuffleSpillCompress,
    ),
    key("spark.broadcast.compress", O::Launch, M::BroadcastCompress),
    key(
        "spark.sql.inMemoryColumnarStorage.compressed",
        O::Session,
        M::ColumnarCacheCompressed,
    ),
    key(
        "spark.databricks.delta.properties.defaults.enableDeletionVectors",
        O::DeltaDefault,
        M::DeletionVectors,
    ),
    key(
        "spark.databricks.delta.properties.defaults.dataSkippingNumIndexedCols",
        O::DeltaDefault,
        M::DataSkippingNumIndexedCols,
    ),
    key(
        "spark.sql.optimizer.excludedRules",
        O::Session,
        M::OptimizerExcludedRules,
    ),
    key(
        "spark.sql.adaptive.optimizer.excludedRules",
        O::Session,
        M::AqeOptimizerExcludedRules,
    ),
    key(
        "spark.databricks.delta.properties.defaults.targetFileSize",
        O::DeltaDefault,
        M::TargetFileSize,
    ),
    key(
        "spark.sql.streaming.stateStore.providerClass",
        O::Session,
        M::StateStoreProvider,
    ),
    key(
        "spark.sql.files.maxRecordsPerFile",
        O::Session,
        M::MaxRecordsPerFile,
    ),
    key(
        "pandas_on_Spark.compute.ops_on_diff_frames",
        O::PandasOnSpark,
        M::OpsOnDiffFrames,
    ),
    key(
        "spark.sql.shuffle.partitions",
        O::Session,
        M::ShufflePartitions,
    )
    .with_default("200"),
    key(
        "spark.sql.streaming.schemaInference",
        O::Session,
        M::StreamingSchemaInference,
    )
    .with_default("false"),
    key(
        "spark.sql.streaming.checkpointLocation",
        O::Session,
        M::StreamingCheckpointLocation,
    ),
    // Delta table properties some check reads (never session settings).
    key(
        "delta.dataSkippingNumIndexedCols",
        O::DeltaTable,
        M::DataSkippingNumIndexedCols,
    ),
    key(
        "delta.dataSkippingStatsColumns",
        O::DeltaTable,
        M::DataSkippingStatsColumns,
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
        use crate::spark_conf::{TimeUnit, boolean, bytes, int, time_as};
        for r in ROWS {
            let Some(d) = r.default else { continue };
            assert!(!r.family, "{}", r.name);
            assert!(
                bytes(d).is_some()
                    || time_as(d, TimeUnit::Seconds).is_some()
                    || int(d).is_some()
                    || boolean(d).is_some(),
                "{}: {d}",
                r.name
            );
        }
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
}
