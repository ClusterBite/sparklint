//! IOD002 jdbc-read-unpartitioned, CFG003 static-conf-at-runtime,
//! STM001 stream-missing-checkpoint, STM002 trigger-once-deprecated,
//! STM010 kafka-stream-uncapped-batch, STM011 heap-state-store-explicit.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr};
use ruff_text_size::{Ranged, TextRange, TextSize};
use sparklint_semantic::{SqlText, Ty};

use super::Rule;
use super::conf::{Conf, Finding, Setting, Via};
use super::helpers::method_range;
use super::io_settings::IoSettings;
use super::msg::Msg;
use crate::checker::Checker;
use crate::diagnostic::{Edit, Fix, Severity};
use crate::{finding, msg};

/// IOD002, CFG003, STM001/002/010/011 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[
    Rule::new("IOD002")
        .call(jdbc_read_unpartitioned)
        .msgs(&[IOD002, IOD002_QUERY]),
    Rule::new("CFG003").call(static_conf_at_runtime).msgs(&[
        CFG003_RUNTIME,
        CFG003_BUILDER,
        CFG003_SPARK_CONF,
    ]),
    Rule::new("STM001")
        .call(stream_missing_checkpoint)
        .msgs(&[STM001]),
    Rule::new("STM002")
        .call(trigger_once_deprecated)
        .msgs(&[STM002]),
    Rule::new("STM010")
        .call(kafka_stream_uncapped_batch)
        .msgs(&[STM010_EARLIEST, STM010_TIMESTAMP, STM010_LATEST]),
    Rule::new("STM011")
        .conf(&Conf::new(
            &["spark.sql.streaming.stateStore.providerClass"],
            heap_state_store_explicit,
        ))
        .msgs(&[STM011]),
];

const STM011: Msg = Msg::new(
    "STM011",
    "heap-state-store",
    "Streaming state store set to HDFSBackedStateStoreProvider: all state lives in the executor JVM heap, so as the number of keys grows micro-batches slow down in garbage collection and executors run out of memory. A query's provider cannot change for an existing checkpoint, so this choice is locked in.",
)
.help("Use the RocksDB provider (org.apache.spark.sql.execution.streaming.state.RocksDBStateStoreProvider; the Databricks default from DBR 17.3), or remove the line. Keep the heap store only for queries with small, bounded state.");
const IOD002_TEXT: &str = "JDBC read without partitionColumn/lowerBound/upperBound/numPartitions (or predicates) runs on a single connection and task.";
const IOD002: Msg = Msg::new("IOD002", "unpartitioned", IOD002_TEXT)
    .help("Add column/lowerBound/upperBound/numPartitions (or predicates=[...]) so the read is split across executors.");
const IOD002_QUERY: Msg = Msg::new("IOD002", "unpartitioned-query", IOD002_TEXT)
    .help("Spark does not allow partitionColumn with the `query` option: pass the query as `dbtable` (\"(<query>) t\") and add partitionColumn/lowerBound/upperBound/numPartitions (or use predicates=[...]) so the read is split across executors.");
pub(crate) const CFG008_JDBC: Msg = Msg::new(
    "CFG008",
    "jdbc-pushdown-disabled",
    "JDBC read with pushDownPredicate=false: filters are not sent to the database, so the whole table is copied over the network and filtered in Spark.",
)
.help("Drop the option (the default pushes filters down), or put the filter into the `query`/`dbtable` subquery yourself.");
const CFG003_HELP: &str = "Set it in the cluster / job compute Spark config instead.";
const CFG003_RUNTIME: Msg = Msg::new(
    "CFG003",
    "runtime",
    "{key} cannot be changed at runtime — this has no effect (and raises CANNOT_MODIFY_CONFIG on Spark Connect/serverless).",
)
.help(CFG003_HELP);
const CFG003_BUILDER: Msg = Msg::new(
    "CFG003",
    "notebook-builder",
    "{key} is a static setting: SparkSession.builder.config() on the already-running notebook session ignores it.",
)
.help(CFG003_HELP);
const CFG003_SPARK_CONF: Msg = Msg::new(
    "CFG003",
    "notebook-spark-conf",
    "{key} is a static setting: a SparkConf built in a notebook cannot change the already-running session, which ignores it.",
)
.help(CFG003_HELP);
const STM001: Msg = Msg::new(
    "STM001",
    "no-checkpoint",
    "writeStream.{method}() without checkpointLocation — no exactly-once, progress is lost on restart.",
)
.help(".option(\"checkpointLocation\", f\"{{CHECKPOINT_ROOT}}/<query>\") — one location per query.");
const STM010_HELP: &str = "Add .option(\"maxOffsetsPerTrigger\", <records per batch>); trigger(availableNow=True) honours it and drains a backlog in several batches. Low-volume topics can ignore this.";
const STM010_EARLIEST: Msg = Msg::new(
    "STM010",
    "earliest",
    "Kafka stream from the earliest offsets without maxOffsetsPerTrigger: the first micro-batch reads the whole retained topic at once (long batch, executor OOM risk, cluster sized for the spike).",
)
.help(STM010_HELP);
const STM010_TIMESTAMP: Msg = Msg::new(
    "STM010",
    "timestamp",
    "Kafka stream from a start timestamp without maxOffsetsPerTrigger: the first micro-batch reads everything since that time at once (long batch, executor OOM risk, cluster sized for the spike).",
)
.help(STM010_HELP);
const STM010_LATEST: Msg = Msg::new(
    "STM010",
    "latest",
    "Kafka stream without maxOffsetsPerTrigger: after downtime or a lagging restart, one micro-batch reads the whole backlog at once.",
)
.help(STM010_HELP);
const STM002: Msg = Msg::new(
    "STM002",
    "trigger-once",
    "trigger(once=True) is deprecated — use trigger(availableNow=True) (respects rate limits, processes the backlog in batches).",
);

// ------------------------------------------------------------------ STM011

/// True for a provider class value that names Spark's JVM-heap state store.
fn is_heap_provider(v: &str) -> bool {
    let v = v.trim();
    let last = v.rsplit('.').next().unwrap_or(v);
    last.eq_ignore_ascii_case("HDFSBackedStateStoreProvider")
}

fn heap_state_store_explicit(s: &Setting) -> Option<Finding> {
    is_heap_provider(s.value).then(|| finding!(STM011).info())
}

// ------------------------------------------------------------------ IOD002

pub fn jdbc_read_unpartitioned(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    let Some(sc) = ch.model.spark_call(expr) else {
        return;
    };
    if sc.class() != Ty::DataFrameReader {
        return;
    }
    if !matches!(sc.method, "jdbc" | "load") {
        return;
    }
    let Some(io) = IoSettings::of(ch, &sc) else {
        return;
    };
    if io.format() != Some("jdbc") || !io.complete() {
        return;
    }
    if io.has("partitioncolumn") || io.has("predicates") {
        return;
    }
    // A subquery that filters or limits its rows reads a deliberate (likely
    // small) extract: info.
    let small = ["dbtable", "query"].iter().any(|k| {
        io.text(k)
            .is_some_and(|t| SqlText::new(&t).restricts_rows())
    });
    // Spark rejects `partitionColumn` together with the `query` option.
    let m = if io.has("query") && !io.has("dbtable") {
        &IOD002_QUERY
    } else {
        &IOD002
    };
    let mut d = msg!(m, method_range(expr));
    if small {
        d = d.with_severity(Severity::Info);
    }
    ch.report(d);
}

// ------------------------------------------------------------------ CFG008 (JDBC half)

/// CFG008 for JDBC reads: `pushDownPredicate` set false on a `format("jdbc")`
/// reader chain, or in the `properties` dict of `spark.read.jdbc(...)`.
pub(crate) fn jdbc_pushdown_disabled(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    let Some(sc) = ch.model.spark_call_named(expr, &["load", "jdbc"]) else {
        return;
    };
    if sc.class() != Ty::DataFrameReader {
        return;
    }
    let Some(io) = IoSettings::of(ch, &sc) else {
        return;
    };
    let disabled = io.format() == Some("jdbc")
        && io
            .text("pushdownpredicate")
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("false"));
    if disabled {
        ch.report(msg!(CFG008_JDBC, method_range(expr)));
    }
}

// ------------------------------------------------------------------ CFG003

const STATIC_PREFIXES: &[&str] = &[
    "spark.executor.",
    "spark.driver.",
    "spark.dynamicallocation.",
    "spark.jars",
    "spark.submit.",
    "spark.memory.",
    "spark.databricks.cluster.",
    "spark.yarn.",
    "spark.kubernetes.",
];

const STATIC_KEYS: &[&str] = &[
    "spark.serializer",
    "spark.master",
    "spark.task.cpus",
    "spark.sql.extensions",
    "spark.sql.catalogimplementation",
    "spark.default.parallelism",
    "spark.local.dir",
    "spark.sql.warehouse.dir",
    "spark.cores.max",
];

fn is_static_conf(key: &str) -> bool {
    let k = key.trim().to_ascii_lowercase();
    STATIC_KEYS.contains(&k.as_str()) || STATIC_PREFIXES.iter().any(|p| k.starts_with(p))
}

/// What a notebook file says about its Spark session already running.
#[derive(Debug, Clone, Copy, Default)]
pub struct SessionEvidence {
    /// `spark` / `sc` / `sqlContext` / `dbutils` / `displayHTML` used without the file
    /// ever defining them: the platform provides them, with a live session.
    implicit_session: bool,
    /// First use of the undefined `display` global. IPython has a builtin `display`
    /// too, so it only counts before the session is built AND with
    /// [`Self::databricks_paths`].
    first_display: Option<TextSize>,
    /// A string literal naming a Databricks-only storage location (`dbfs:/`, `/dbfs/`,
    /// `/Volumes/`, `/Workspace/`): the notebook was written for Databricks.
    databricks_paths: bool,
    /// End of the first `….getOrCreate()` call.
    first_get_or_create: Option<TextSize>,
}

fn session_evidence(ch: &Checker) -> SessionEvidence {
    struct V<'c, 'a> {
        ch: &'c Checker<'a>,
        ev: SessionEvidence,
    }
    impl<'b> Visitor<'b> for V<'_, '_> {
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
                    match n.id.as_str() {
                        "spark" | "sc" | "sqlContext" | "dbutils" | "displayHTML" => {
                            self.ev.implicit_session = true;
                        }
                        "display" => {
                            self.ev.first_display.get_or_insert(n.start());
                        }
                        _ => {}
                    }
                }
                Expr::StringLiteral(s) if is_databricks_path(s.value.to_str()) => {
                    self.ev.databricks_paths = true;
                }
                Expr::Call(c) => {
                    if let Expr::Attribute(a) = &*c.func
                        && a.attr.as_str() == "getOrCreate"
                    {
                        let end = self
                            .ev
                            .first_get_or_create
                            .map_or(c.end(), |p| p.min(c.end()));
                        self.ev.first_get_or_create = Some(end);
                    }
                }
                _ => {}
            }
            visitor::walk_expr(self, e);
        }
    }
    let mut v = V {
        ch,
        ev: SessionEvidence::default(),
    };
    v.visit_body(&ch.module.body);
    v.ev
}

/// Storage paths that only exist on Databricks compute.
fn is_databricks_path(s: &str) -> bool {
    const PREFIXES: &[&str] = &["dbfs:/", "/dbfs/", "/Volumes/", "/Workspace/"];
    let s = s.trim_start();
    PREFIXES.iter().any(|p| s.starts_with(p))
}

/// Whether the session already runs when the builder / `SparkConf` code at `at`
/// executes, so a static setting made there is ignored. True in a Databricks notebook
/// (and when the user forces notebook mode on a module); in any other notebook (plain
/// Jupyter, where `SparkSession.builder` normally *creates* the session) only with
/// evidence in the file: the platform globals used without a definition, an
/// earlier `getOrCreate()`, or an earlier `display(..)` in a notebook that also names
/// Databricks storage paths (IPython's own `display` alone proves nothing).
fn session_already_running(ch: &mut Checker, at: TextRange) -> bool {
    if ch.source.is_databricks() || !ch.source.is_notebook() {
        return true;
    }
    let ev = match ch.state.session_evidence {
        Some(ev) => ev,
        None => {
            let ev = session_evidence(ch);
            ch.state.session_evidence = Some(ev);
            ev
        }
    };
    ev.implicit_session
        || (ev.databricks_paths && ev.first_display.is_some_and(|d| d < at.start()))
        || ev.first_get_or_create.is_some_and(|g| g <= at.start())
}

pub fn static_conf_at_runtime(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    for w in super::conf::writes(ch, c, expr) {
        if !is_static_conf(&w.key) {
            continue;
        }
        let key = &w.name;
        if !w.via.is_runtime() && !(ch.is_notebook() && session_already_running(ch, w.at)) {
            continue;
        }
        let d = match w.via {
            v if v.is_runtime() => msg!(CFG003_RUNTIME, w.at, key),
            Via::Builder if ch.is_notebook() => {
                msg!(CFG003_BUILDER, w.at, key).with_severity(Severity::Warning)
            }
            Via::SparkConf if ch.is_notebook() => {
                msg!(CFG003_SPARK_CONF, w.at, key).with_severity(Severity::Warning)
            }
            _ => continue,
        };
        ch.report(d);
    }
}

// ------------------------------------------------------------------ STM001

pub fn stream_missing_checkpoint(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    let Some(sc) = ch.model.spark_call_named(expr, &["start", "toTable"]) else {
        return;
    };
    if sc.class() != Ty::DataStreamWriter {
        return;
    }
    let m = sc.method;
    if super::conf::file_sets(ch, "spark.sql.streaming.checkpointlocation") {
        return; // a session-level default is configured in this file
    }
    let Some(io) = IoSettings::of(ch, &sc) else {
        return;
    };
    if !io.complete() || io.has("checkpointlocation") {
        return;
    }
    if matches!(io.format(), Some("console" | "memory" | "noop")) {
        return; // debug sinks (ACT010)
    }
    ch.report(msg!(STM001, method_range(expr), method = m));
}

// ------------------------------------------------------------------ STM010

/// Options that cap how much a Kafka micro-batch reads.
const KAFKA_CAPS: &[&str] = &["maxoffsetspertrigger", "maxbytespertrigger"];

/// Where a new Kafka query starts reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KafkaStart {
    /// `startingOffsets` "earliest" or a per-partition JSON offsets map.
    Earliest,
    /// `startingTimestamp` / `startingOffsetsByTimestamp` (they win over `startingOffsets`).
    Timestamp,
    /// The default `latest` (or an unknown value).
    Latest,
}

fn kafka_start(starting_offsets: Option<&str>, by_timestamp: bool) -> KafkaStart {
    if by_timestamp {
        return KafkaStart::Timestamp;
    }
    let v = starting_offsets.map(|v| v.trim().to_ascii_lowercase());
    if v.is_some_and(|v| v == "earliest" || v.starts_with('{')) {
        KafkaStart::Earliest
    } else {
        KafkaStart::Latest
    }
}

pub fn kafka_stream_uncapped_batch(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    let Some(sc) = ch.model.spark_call_named(expr, &["load"]) else {
        return;
    };
    if sc.class() != Ty::DataStreamReader || !sc.is_certain() {
        return;
    }
    let Some(io) = IoSettings::of(ch, &sc) else {
        return;
    };
    if io.format() != Some("kafka") || !io.complete() {
        return;
    }
    if KAFKA_CAPS.iter().any(|k| io.has(k)) {
        return;
    }
    let start = kafka_start(
        io.text("startingoffsets").as_deref(),
        io.has("startingtimestamp") || io.has("startingoffsetsbytimestamp"),
    );
    let backlog = start != KafkaStart::Latest;
    let m = match start {
        KafkaStart::Earliest => &STM010_EARLIEST,
        KafkaStart::Timestamp => &STM010_TIMESTAMP,
        KafkaStart::Latest => &STM010_LATEST,
    };
    let mut d = msg!(m, method_range(expr));
    if !backlog {
        d = d.with_severity(Severity::Info);
    }
    ch.report(d);
}

// ------------------------------------------------------------------ STM002

pub fn trigger_once_deprecated(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    let Some(sc) = ch.model.spark_call_named(expr, &["trigger"]) else {
        return;
    };
    if sc.class() != Ty::DataStreamWriter {
        return;
    }
    // pyspark accepts only `once=True` (anything else raises), so read the flag as a
    // constant: `ONCE = True` ... `trigger(once=ONCE)` is the same call.
    let Some(kw) = c.arguments.keywords.iter().find(|k| {
        k.arg.as_ref().is_some_and(|a| a.as_str() == "once")
            && ch.model.constant(&k.value).and_then(|v| v.as_bool()) == Some(true)
    }) else {
        return;
    };
    let mut d = msg!(STM002, kw.range);
    // Only one trigger may be set: with another trigger keyword the call already raises
    // ("Multiple triggers not allowed"), and swapping the keyword would not fix that.
    // pyspark counts only arguments that are not None (`processingTime=None` is unset).
    let other_trigger = c.arguments.keywords.iter().any(|k| {
        k.arg
            .as_ref()
            .is_some_and(|a| matches!(a.as_str(), "processingTime" | "continuous" | "availableNow"))
            && ch.model.given(&k.value).is_some()
    }) || c
        .arguments
        .args
        .iter()
        .any(|a| a.is_starred_expr() || ch.model.given(a).is_some());
    if ch.settings.spark_version >= (3, 3) && !other_trigger {
        d = d.with_fix(Fix::safe(
            "Replace with `availableNow=True`",
            vec![Edit::replace(kw.range, "availableNow=True")],
        ));
    }
    ch.report(d);
}

#[cfg(test)]
mod tests {
    use super::{KafkaStart, is_heap_provider, kafka_start};

    #[test]
    fn kafka_start_table() {
        for (offsets, by_ts, want) in [
            (None, false, KafkaStart::Latest),
            (Some("latest"), false, KafkaStart::Latest),
            (Some(" Earliest "), false, KafkaStart::Earliest),
            (Some("{\"t\": {\"0\": 5}}"), false, KafkaStart::Earliest),
            (None, true, KafkaStart::Timestamp),
            (Some("latest"), true, KafkaStart::Timestamp),
            (Some("earliest"), true, KafkaStart::Timestamp),
        ] {
            assert_eq!(kafka_start(offsets, by_ts), want, "{offsets:?} {by_ts}");
        }
    }

    #[test]
    fn heap_provider_names() {
        for v in [
            "org.apache.spark.sql.execution.streaming.state.HDFSBackedStateStoreProvider",
            " HDFSBackedStateStoreProvider ",
            "org.apache.spark.sql.execution.streaming.state.hdfsbackedstatestoreprovider",
        ] {
            assert!(is_heap_provider(v), "{v}");
        }
        for v in [
            "org.apache.spark.sql.execution.streaming.state.RocksDBStateStoreProvider",
            "com.databricks.sql.streaming.state.RocksDBStateStoreProvider",
            "com.example.HDFSBackedStateStoreProviderWrapper",
            "",
        ] {
            assert!(!is_heap_provider(v), "{v}");
        }
    }
}
