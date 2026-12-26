//! IOD002 jdbc-read-unpartitioned, CFG003 static-conf-at-runtime,
//! STM001 stream-missing-checkpoint, STM002 trigger-once-deprecated,
//! STM010 kafka-stream-uncapped-batch, STM011 heap-state-store-explicit.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr};
use sparklint_semantic::reader::SinkKind;
use sparklint_semantic::{SqlText, Ty};

use super::Rule;
use super::conf::{Conf, Finding, Setting, Via};
use super::helpers::method_range;
use super::io_settings::{AddressKind, Effective, IoSettings};
use super::msg::Msg;
use super::settings::timeline;
use crate::checker::Checker;
use crate::diagnostic::Severity;
use crate::rewrites;
use crate::{finding, msg};
use sparklint_source::spark_settings::{Kind, Meaning};

/// IOD002, CFG003, STM001/002/010/011 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[
    Rule::new("IOD002")
        .call(jdbc_read_unpartitioned)
        .msgs(&[IOD002, IOD002_QUERY]),
    Rule::new("CFG003").call(static_conf_at_runtime).msgs(&[
        CFG003_RUNTIME,
        CFG003_BUILDER,
        CFG003_SPARK_CONF,
        CFG003_AFTER_STOP,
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
            &[Meaning::StateStoreProvider],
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
const CFG003_AFTER_STOP: Msg = Msg::new(
    "CFG003",
    "after-stop",
    "{key} is read when the driver JVM starts, and stop() does not end that JVM: the new session in this notebook ignores it.",
)
.help("Set it for the first session of the notebook and restart the kernel, or set it in the cluster / job / spark-submit config.");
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
    "Kafka stream without maxOffsetsPerTrigger: when the query resumes from its checkpoint after downtime, or one micro-batch runs slow, the next one reads everything that arrived since at once.",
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
    is_heap_provider(s.value.text()?).then(|| finding!(STM011).info())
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
    if io.address().kind != AddressKind::JdbcTable || !io.complete() {
        return;
    }
    // `predicates` splits a read only as the `jdbc()` argument (argument-only in the
    // chain's params table): `.option("predicates", ..)` or a `predicates` key
    // elsewhere does nothing, which `in_effect` already answers.
    if io.in_effect("partitioncolumn") || io.in_effect("predicates") {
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
    // The option has no session twin: read as a Spark switch (the catalogue's kind).
    let disabled = io.address().kind == AddressKind::JdbcTable
        && io
            .text("pushdownpredicate")
            .and_then(|v| Kind::Bool.parse(&v))
            .is_some_and(|v| v.is_false());
    if disabled {
        ch.report(msg!(CFG008_JDBC, method_range(expr)));
    }
}

// ------------------------------------------------------------------ CFG003

/// The config writes of this call that take no effect (the settings timeline's
/// `Entry::effect`: settings catalogue owner + how it is written + session already
/// running, the one decision shared with the config-value rules).
pub fn static_conf_at_runtime(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    // A file that names its master or brings its own Spark starts a session of its own
    // where none runs yet (Jupyter, Colab, spark-submit): only on a platform with a session of its own is the
    // setting ignored.
    let running = if super::platform::starts_own_session(ch) {
        Severity::Info
    } else {
        Severity::Warning
    };
    let diags: Vec<_> = timeline(ch)
        .at_call(method_range(expr))
        .filter(|e| !e.effect)
        .map(|e| {
            let w = &e.write;
            let key = &w.name;
            match w.via {
                _ if e.after_stop => {
                    msg!(CFG003_AFTER_STOP, w.at, key).with_severity(Severity::Warning)
                }
                Via::RuntimeConf | Via::Sql => msg!(CFG003_RUNTIME, w.at, key),
                Via::Builder => msg!(CFG003_BUILDER, w.at, key).with_severity(running),
                Via::SparkConf => msg!(CFG003_SPARK_CONF, w.at, key).with_severity(running),
            }
        })
        .collect();
    for d in diags {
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
    let Some(io) = IoSettings::of(ch, &sc) else {
        return;
    };
    // The query's own `checkpointLocation`, else a session-level default in force
    // when it starts; a chain not fully visible may set it unseen.
    if io.effective(ch, Meaning::StreamingCheckpointLocation) != Effective::Default {
        return;
    }
    if io.sink_kind() != SinkKind::Stored {
        return; // debug (ACT010) and benchmark sinks store nothing to recover
    }
    if ch.model.unreplayable_stream(sc.receiver) {
        return; // the rows are gone after a restart, checkpoint or not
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

/// Every streaming query this file starts is known to have no checkpoint (`start()` /
/// `toTable()` with neither the option nor a session default), so a restart begins at
/// `startingOffsets` again. `false` when the file starts none (it hands the stream to
/// other code) or one may have a checkpoint.
fn restarts_at_start_offsets(ch: &Checker) -> bool {
    *ch.state.streams_uncheckpointed.get_or_init(|| {
        struct Starts<'c, 'a> {
            ch: &'c Checker<'a>,
            /// One answer per query start: known to have no checkpoint.
            uncheckpointed: Vec<bool>,
        }
        impl<'b> Visitor<'b> for Starts<'_, '_> {
            fn visit_expr(&mut self, e: &'b Expr) {
                if let Some(sc) = self.ch.model.spark_call_named(e, &["start", "toTable"])
                    && sc.class() == Ty::DataStreamWriter
                {
                    self.uncheckpointed
                        .push(IoSettings::of(self.ch, &sc).is_some_and(|io| {
                            io.effective(self.ch, Meaning::StreamingCheckpointLocation)
                                == Effective::Default
                        }));
                }
                visitor::walk_expr(self, e);
            }
        }
        let mut v = Starts {
            ch,
            uncheckpointed: Vec::new(),
        };
        v.visit_body(&ch.module.body);
        !v.uncheckpointed.is_empty() && v.uncheckpointed.iter().all(|x| *x)
    })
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
    // A query without a checkpoint starts at the latest offsets again on every restart:
    // it skips the backlog (STM001's finding when the sink stores rows).
    if !backlog && restarts_at_start_offsets(ch) {
        return;
    }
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
    if !other_trigger
        && let Some(fix) =
            rewrites::AVAILABLE_NOW.fix(ch, kw.range, "availableNow=True".into(), false)
    {
        d = d.with_fix(fix);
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
