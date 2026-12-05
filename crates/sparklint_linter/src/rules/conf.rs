//! Spark config: the one config-write matcher and the config-value rules engine.
//!
//! **Matcher.** [`writes`] is the one matcher for Spark config writes with a constant
//! key — `spark.conf.set(k, v)` / `unset(k)`, `SparkSession.builder.config(k, v)` (also
//! `config(map={...})`, a dict bound to a name), `SparkConf().set/setIfMissing/setAll`
//! and `spark.sql("SET k = v")` (through `sparklint_semantic::sql`) — and [`in_force`]
//! answers "which value of setting X is in force at this call". CFG003 (static confs at runtime), STM001
//! (session checkpoint default) and other analyses use them too; no rule matches
//! config keys in source text.
//!
//! **Config-value rules.** A rule that judges the value a config key is set to is one
//! [`Conf`] row on its `Rule` (`Rule::new("CFG0nn").conf(&Conf::new(MEANINGS, verdict))`):
//! the settings it watches, by their [`Meaning`] tag in the Spark settings catalogue
//! (`sparklint_source::spark_settings`: keys, aliases, display casing, owner),
//! optionally the table properties it watches in `spark.sql` `TBLPROPERTIES (..)`,
//! writer V2 `tableProperty(k, v)` and Delta builder `property(k, v)` chains
//! (`.table(PROPS, table_verdict)`), and verdict functions that turn a value into a
//! [`Finding`]. This module owns the rest: one [`writes`] per call for all enabled rows,
//! per-key dispatch, the display name of the key ([`Setting::key`]), whether a write
//! takes effect at all ([`takes_effect`]: a launch-time setting written on a running
//! session does nothing; CFG003 reports it and no verdict sees it), recording, the
//! "set back later" downgrade (a flagged write that a later EFFECTIVE write of the same
//! key in the file undoes — a value the verdict accepts, or `spark.conf.unset(k)` — is
//! a scoped workaround: it stays reported, at info; a repeat of the flagged value is no
//! restore), table properties and reporting. Rules with an extra
//! shape keep a separate hook on the same `Rule` (CFG008's JDBC-reader half,
//! `config_stream::jdbc_pushdown_disabled`; IOD019's writer option).
//!
//! Rows here: CFG001 aqe-disabled, CFG002 broadcast-disabled, CFG007
//! broadcast-threshold-too-high, CFG008 predicate-pushdown-disabled, CFG009
//! delta-file-compaction-disabled, CFG010 disk-cache-disabled, CFG011
//! arrow-batch-size-extreme, CFG012 file-partition-size-extreme, CFG013
//! aqe-min-partition-num-set, CFG014 engine-acceleration-disabled, CFG015
//! dynamic-pruning-disabled, CFG016 broadcast-timeout-raised, CFG017
//! driver-result-limit-removed, CFG018 io-compression-disabled, CFG019
//! deletion-vectors-disabled, CFG020 file-statistics-disabled, CFG021
//! optimizer-rules-excluded and CFG022 delta-target-file-size-small (STM011 and
//! IOD019 and PDS005 are rows in their own modules).

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr};
use ruff_text_size::{Ranged, TextRange};
use rustc_hash::FxHashMap;
use sparklint_semantic::chain::{self, Budget, Unknown, Walk};
use sparklint_semantic::{Hops, SqlText, Ty, call_arg};
use sparklint_source::spark_settings::{self as catalogue, Meaning, Meaning as M, Owner};

use super::Rule;
use super::helpers::*;
use super::msg::{Args, Msg, Show};
use crate::checker::{Checker, Node};
use crate::config::LinterSettings;
use crate::diagnostic::{Diagnostic, Severity};
use crate::finding;

/// The config-value rules (see [`Conf`]). CFG008's JDBC-reader half is a separate hook.
pub const RULES: &[Rule] = &[
    Rule::new("CFG001")
        .conf(&Conf::new(
            &[M::AqeEnabled, M::AqeCoalesce, M::AqeSkewJoin],
            aqe_disabled,
        ))
        .msgs(&[CFG001_AQE, CFG001_COALESCE, CFG001_SKEW]),
    Rule::new("CFG002")
        .conf(&Conf::new(BROADCAST_KEYS, broadcast_disabled))
        .msgs(&[CFG002]),
    Rule::new("CFG007")
        .conf(&Conf::new(BROADCAST_KEYS, broadcast_threshold_too_high))
        .msgs(&[CFG007_HARD_LIMIT, CFG007_RAISED]),
    Rule::new("CFG008")
        .conf(&Conf::new(
            &[
                M::ParquetFilterPushdown,
                M::OrcFilterPushdown,
                M::CsvFilterPushdown,
                M::JsonFilterPushdown,
                M::AvroFilterPushdown,
            ],
            predicate_pushdown_disabled,
        ))
        .call(super::config_stream::jdbc_pushdown_disabled)
        .msgs(&[CFG008, CFG008_PARSER, super::config_stream::CFG008_JDBC]),
    Rule::new("CFG009")
        .conf(
            &Conf::new(
                &[M::OptimizeWrite, M::AutoCompact],
                delta_file_compaction_disabled,
            )
            .table(
                &[
                    "delta.autoOptimize.optimizeWrite",
                    "delta.autoOptimize.autoCompact",
                ],
                compaction_properties_off,
            ),
        )
        .msgs(&[CFG009, CFG009_TABLE]),
    Rule::new("CFG010")
        .conf(&Conf::new(&[M::DiskCache], disk_cache_disabled))
        .msgs(&[CFG010]),
    Rule::new("CFG011")
        .conf(&Conf::new(
            &[M::ArrowMaxRecordsPerBatch],
            arrow_batch_size_extreme,
        ))
        .msgs(&[CFG011_UNLIMITED, CFG011_HIGH, CFG011_LOW]),
    Rule::new("CFG012")
        .conf(&Conf::new(
            &[
                M::MaxPartitionBytes,
                M::AdvisoryPartitionSize,
                M::FileOpenCost,
            ],
            file_partition_size_extreme,
        ))
        .msgs(&[CFG012_OPEN_COST, CFG012_HIGH, CFG012_LOW]),
    Rule::new("CFG013")
        .conf(&Conf::new(
            &[M::MinPartitionNum, M::LegacyMinPostShufflePartitions],
            aqe_min_partition_num_set,
        ))
        .msgs(&[CFG013, CFG013_LEGACY]),
    Rule::new("CFG014")
        .conf(&Conf::new(
            &[
                M::WholeStageCodegen,
                M::ParquetVectorizedReader,
                M::OrcVectorizedReader,
            ],
            engine_acceleration_disabled,
        ))
        .msgs(&[CFG014_CODEGEN, CFG014_PARQUET, CFG014_ORC]),
    Rule::new("CFG015")
        .conf(&Conf::new(
            &[
                M::DynamicFilePruning,
                M::DynamicPartitionPruning,
                M::ExchangeReuse,
            ],
            dynamic_pruning_disabled,
        ))
        .msgs(&[CFG015_FILE, CFG015_PARTITION, CFG015_REUSE]),
    Rule::new("CFG016")
        .conf(&Conf::new(&[M::BroadcastTimeout], broadcast_timeout_raised))
        .msgs(&[CFG016_NEVER, CFG016_RAISED]),
    Rule::new("CFG017")
        .conf(&Conf::new(
            &[M::DriverMaxResultSize],
            driver_result_limit_removed,
        ))
        .msgs(&[CFG017_UNLIMITED, CFG017_HUGE]),
    Rule::new("CFG018")
        .conf(&Conf::new(
            &[
                M::ShuffleCompress,
                M::ShuffleSpillCompress,
                M::BroadcastCompress,
                M::ColumnarCacheCompressed,
            ],
            io_compression_disabled,
        ))
        .msgs(&[CFG018_SHUFFLE, CFG018_SPILL, CFG018_BROADCAST, CFG018_CACHE]),
    Rule::new("CFG019")
        .conf(
            &Conf::new(&[M::DeletionVectors], deletion_vectors_disabled).table(
                &["delta.enableDeletionVectors"],
                deletion_vectors_property_off,
            ),
        )
        .msgs(&[CFG019, CFG019_TABLE]),
    Rule::new("CFG020")
        .conf(
            &Conf::new(&[M::DataSkippingNumIndexedCols], file_statistics_disabled).table(
                &[
                    "delta.dataSkippingNumIndexedCols",
                    "delta.dataSkippingStatsColumns",
                ],
                file_statistics_properties,
            ),
        )
        .msgs(&[CFG020_NONE, CFG020_ALL]),
    Rule::new("CFG021")
        .conf(&Conf::new(
            &[M::OptimizerExcludedRules, M::AqeOptimizerExcludedRules],
            optimizer_rules_excluded,
        ))
        .msgs(&[CFG021]),
    Rule::new("CFG022")
        .conf(
            &Conf::new(&[M::TargetFileSize], target_file_size_default_small)
                .table(&["delta.targetFileSize"], target_file_size_property_small),
        )
        .msgs(&[CFG022, CFG022_TABLE]),
];

// ------------------------------------------------------------------ rule rows

/// A session config value as a verdict sees it.
#[derive(Debug, Clone, Copy)]
pub struct Setting<'a> {
    /// The key as the catalogue spells it (usual casing, for messages).
    pub key: &'static str,
    /// What the key means (the catalogue's tag): verdicts branch on it, never on the
    /// key text.
    pub meaning: Meaning,
    /// Who owns the key (a session switch or a table default ...).
    pub owner: Owner,
    /// Normalised constant value text (`"false"`, `"-1"`, `"10m"`).
    pub value: &'a str,
    /// How the write reaches Spark (a launch-time key set on a running session is
    /// CFG003's case, not a value problem).
    pub via: Via,
    pub settings: &'a LinterSettings,
}

/// A table property of a `spark.sql` statement's `TBLPROPERTIES (..)`.
#[derive(Debug, Clone)]
pub struct Prop {
    /// The watched property, with the usual casing from the row.
    pub key: &'static str,
    /// What the property means (the settings catalogue's tag): verdicts branch on it,
    /// never on the key text.
    pub meaning: Option<Meaning>,
    pub value: String,
}

impl Prop {
    fn new(key: &'static str, value: String) -> Self {
        Prop {
            key,
            meaning: catalogue::lookup(key).and_then(|k| k.meaning()),
            value,
        }
    }
}

/// What a verdict reports: the message variant (rendered message and help) and the
/// severity (`None` = the rule's default) of one diagnostic; the module adds the code
/// and the range. Build it with [`finding!`](crate::finding!).
#[derive(Debug, Clone, PartialEq)]
pub struct Finding {
    pub message: String,
    pub help: Option<String>,
    /// The [`Msg::id`] it was built from.
    pub variant: &'static str,
    pub severity: Option<Severity>,
}

impl Finding {
    /// A finding of variant `m` with `args` filled in.
    pub fn of(m: &Msg, args: Args<'_>) -> Self {
        Self {
            message: m.text(args),
            help: m.help_text(args),
            variant: m.id,
            severity: None,
        }
    }

    pub fn with_severity(mut self, s: Severity) -> Self {
        self.severity = Some(s);
        self
    }

    pub fn info(self) -> Self {
        self.with_severity(Severity::Info)
    }

    fn diagnostic(self, code: &'static str, at: TextRange) -> Diagnostic {
        let mut d = Diagnostic::new(code, self.message, at);
        d.help = self.help;
        d.variant = Some(self.variant);
        match self.severity {
            Some(s) => d.with_severity(s),
            None => d,
        }
    }
}

/// Verdict on one session config write of a watched key (None = not flagged).
pub type Verdict = fn(&Setting<'_>) -> Option<Finding>;
/// Verdict on the watched table properties one statement sets (in statement order,
/// never empty): at most one finding per statement.
pub type TableVerdict = fn(&[Prop]) -> Option<Finding>;

/// One config-value rule: the settings it watches and its verdicts (see the module doc).
#[derive(Debug)]
pub struct Conf {
    /// The catalogue meanings it watches (every key with that tag).
    pub keys: &'static [Meaning],
    pub verdict: Verdict,
    /// Table properties with their usual casing (matched case-insensitively).
    pub table_keys: &'static [&'static str],
    pub table_verdict: Option<TableVerdict>,
}

impl Conf {
    pub const fn new(keys: &'static [Meaning], verdict: Verdict) -> Self {
        Self {
            keys,
            verdict,
            table_keys: &[],
            table_verdict: None,
        }
    }

    /// Also watch these table properties in `spark.sql` `TBLPROPERTIES (..)`.
    pub const fn table(mut self, keys: &'static [&'static str], verdict: TableVerdict) -> Self {
        self.table_keys = keys;
        self.table_verdict = Some(verdict);
        self
    }

    fn watches(&self, m: Meaning) -> bool {
        self.keys.contains(&m)
    }

    fn table_key(&self, key: &str) -> Option<&'static str> {
        self.table_keys
            .iter()
            .copied()
            .find(|k| k.eq_ignore_ascii_case(key))
    }
}

/// One config write of a watched key: reported at the end unless undone later.
#[derive(Debug)]
pub struct ConfWrite {
    pub code: &'static str,
    /// Lower-cased key.
    pub key: String,
    pub at: TextRange,
    /// The value written (see [`Write::value`]).
    pub value: Option<String>,
    /// The configuration object written to (see [`Write::target`]).
    pub target: Option<TextRange>,
    /// `Some` when the rule flags this write.
    pub diag: Option<Diagnostic>,
}

/// The call hook of every enabled [`Conf`] row: the config writes of this call are
/// matched once and recorded per watched key; `TBLPROPERTIES` of a session
/// `spark.sql` statement are judged and reported here.
pub(crate) fn on_call(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    for w in writes(ch, c, expr) {
        let Some(known) = catalogue::lookup(&w.key) else {
            continue;
        };
        let Some(meaning) = known.meaning() else {
            continue;
        };
        // A table property written as a session setting configures nothing.
        if known.owner() == Owner::DeltaTable {
            continue;
        }
        if !ch.hooks.conf.iter().any(|(_, r)| r.watches(meaning)) {
            continue;
        }
        // A write that does nothing is CFG003's; value verdicts never see it, and it
        // sets nothing back.
        if !takes_effect(ch, &w) {
            continue;
        }
        for i in 0..ch.hooks.conf.len() {
            let (code, row) = ch.hooks.conf[i];
            if !row.watches(meaning) {
                continue;
            }
            let diag = w.value.as_deref().and_then(|value| {
                let s = Setting {
                    key: known.name,
                    meaning,
                    owner: known.owner(),
                    value,
                    via: w.via,
                    settings: ch.settings,
                };
                (row.verdict)(&s).map(|f| f.diagnostic(code, w.at))
            });
            ch.state.conf_writes.push(ConfWrite {
                code,
                key: w.key.clone(),
                at: w.at,
                value: w.value.clone(),
                target: w.target,
                diag,
            });
        }
    }
    if !ch.hooks.conf.iter().any(|(_, r)| r.table_verdict.is_some()) {
        return;
    }
    // `ALTER TABLE .. SET TBLPROPERTIES ('delta.x' = 'false')`, `CREATE TABLE ..
    // TBLPROPERTIES (..)`; `df.writeTo(t).tableProperty(k, v)…` and Delta's
    // `DeltaTable.create(spark).property(k, v)…` (one finding per chain).
    let props = match session_sql(ch, c, expr) {
        Some(q) => q.properties("TBLPROPERTIES"),
        None => chain_properties(ch, expr),
    };
    if props.is_empty() {
        return;
    }
    for i in 0..ch.hooks.conf.len() {
        let (code, row) = ch.hooks.conf[i];
        let Some(verdict) = row.table_verdict else {
            continue;
        };
        let mine: Vec<Prop> = props
            .iter()
            .filter_map(|(k, v)| row.table_key(k).map(|key| Prop::new(key, v.clone())))
            .collect();
        if mine.is_empty() {
            continue;
        }
        if let Some(f) = verdict(&mine) {
            ch.report(f.diagnostic(code, method_range(expr)));
        }
    }
}

/// The finish hook of every enabled [`Conf`] row.
pub(crate) fn on_finish(ch: &mut Checker) {
    for i in 0..ch.hooks.conf.len() {
        let (code, _) = ch.hooks.conf[i];
        finish(ch, code);
    }
}

/// Report `code`'s flagged writes; a write undone later in the file is info: some
/// later write of the same key in the file ([`FileSettings`], strictly after it) takes
/// effect and is not one `code` flags (an accepted value, an unset, a value that is
/// not constant).
fn finish(ch: &mut Checker, code: &'static str) {
    let mut mine: Vec<ConfWrite> = Vec::new();
    ch.state.conf_writes.retain_mut(|w| {
        if w.code == code {
            mine.push(ConfWrite {
                code: w.code,
                key: std::mem::take(&mut w.key),
                at: w.at,
                value: w.value.take(),
                target: w.target,
                diag: w.diag.take(),
            });
            false
        } else {
            true
        }
    });
    mine.sort_by_key(|w| w.at.start());
    // A flagged write is known by its key, call and value: the verdict depends on
    // nothing else.
    let flagged: Vec<(String, TextRange, Option<String>)> = mine
        .iter()
        .filter(|w| w.diag.is_some())
        .map(|w| (w.key.clone(), w.at, w.value.clone()))
        .collect();
    for w in mine {
        let Some(mut d) = w.diag else {
            continue;
        };
        if let Some(note) = set_back_later(ch, &w.key, w.at, w.target, &flagged) {
            d.message.push_str(note);
            d = d.with_severity(Severity::Info);
        }
        ch.report(d);
    }
}

/// Some write of `key` after `at` takes effect and is not a flagged one: the note
/// to append. A launch-time setting (`spark.driver.*`, `spark.shuffle.*`, ..) only
/// applies when the session starts, so only a later write to the SAME builder or
/// `SparkConf` replaces it (then before launch: [`REPLACED_NOTE`]); a second builder
/// or another `SparkConf` configures a different (or an already running) session.
/// When either object is not known, the later write counts (the old reading).
fn set_back_later(
    ch: &mut Checker,
    key: &str,
    at: TextRange,
    target: Option<TextRange>,
    flagged: &[(String, TextRange, Option<String>)],
) -> Option<&'static str> {
    let launch = catalogue::launch_time(key);
    let later: Vec<Write> = file_settings(ch).later(key, at).cloned().collect();
    let undo: Vec<&Write> = later
        .iter()
        .filter(|l| {
            takes_effect(ch, l)
                && !quoted_sql_value(l)
                && !(launch && other_object(target, l.target))
                && !(l.value.is_some()
                    && flagged
                        .iter()
                        .any(|(k, a, v)| k == &l.key && *a == l.at && v == &l.value))
        })
        .collect();
    if undo.is_empty() {
        None
    } else if launch && target.is_some() && undo.iter().any(|l| l.target == target) {
        Some(REPLACED_NOTE)
    } else {
        Some(SET_BACK_NOTE)
    }
}

/// Two writes known to configure different builders / `SparkConf` objects.
fn other_object(a: Option<TextRange>, b: Option<TextRange>) -> bool {
    matches!((a, b), (Some(a), Some(b)) if a != b)
}

/// A SQL `SET k = 'v'` / `SET k = "v"`: Spark keeps the quotes in the value, so a
/// boolean, numeric, size or duration setting rejects it (the statement fails) and it
/// sets nothing back.
fn quoted_sql_value(w: &Write) -> bool {
    w.via == Via::Sql
        && w.value
            .as_deref()
            .is_some_and(|v| v.starts_with(['\'', '"']))
}

/// Appended to a config-value finding whose key a later write in the file sets back
/// (the finding is then info): the one message text not declared per rule.
pub const SET_BACK_NOTE: &str =
    " (Set back later in this file, so it is scoped to part of the job.)";

/// The launch-time variant of [`SET_BACK_NOTE`]: the same builder or `SparkConf` sets
/// the key again before the session starts, so this value is replaced.
pub const REPLACED_NOTE: &str = " (Set again later on the same configuration before the session starts, so this value is replaced.)";

/// The query of a `spark.sql(..)` call on a session.
fn session_sql(ch: &Checker, c: &ast::ExprCall, expr: &Expr) -> Option<SqlText> {
    let sc = ch.model.spark_call_named(expr, &["sql"])?;
    if !sc.class().is_session() {
        return None;
    }
    ch.model.sql_query(c)
}

/// The table-property call at `e`: `writeTo(t).tableProperty(k, v)` on a Spark
/// `DataFrameWriterV2`, or `property(k, v)` on a Delta `DeltaTableBuilder`. Returns
/// the receiver and the call.
fn property_call<'e>(ch: &Checker, e: &'e Expr) -> Option<(&'e Expr, &'e ast::ExprCall)> {
    let Expr::Call(c) = e else { return None };
    let Expr::Attribute(a) = &*c.func else {
        return None;
    };
    let is_prop = match a.attr.as_str() {
        "tableProperty" => ch
            .model
            .spark_call_named(e, &["tableProperty"])
            .is_some_and(|sc| sc.is(Ty::DataFrameWriterV2, "tableProperty")),
        "property" => ch.model.is_delta_table_builder(&a.value),
        _ => false,
    };
    is_prop.then_some((&*a.value, c))
}

/// Table properties set by the builder chain ending at `expr` (see
/// [`property_call`]), constant key and value only, innermost first. Empty unless
/// `expr` is the OUTERMOST property call of its written chain
/// ([`chain::outermost`]), so one chain is judged once. The chain is the written one
/// ([`Walk::SYNTAX`]): a builder continued through a name is a chain of its own.
fn chain_properties(ch: &Checker, expr: &Expr) -> Vec<(String, String)> {
    if property_call(ch, expr).is_none() {
        return Vec::new();
    }
    let enclosing = (0..).map_while(|i| match ch.ancestor(i) {
        Some(Node::Expr(e)) => Some(e),
        _ => None,
    });
    if !chain::outermost(expr, enclosing, |o| property_call(ch, o).is_some()) {
        return Vec::new();
    }
    // Every method call is a step; the property calls among them carry the pairs.
    let tree = ch
        .model
        .chain(expr, Walk::SYNTAX, &mut |s| match method_call(s) {
            Some((_, recv, _)) => Some(recv),
            None => None,
        });
    let mut out: Vec<(String, String)> = tree
        .steps
        .iter()
        .filter_map(|&s| property_call(ch, s))
        .filter_map(|(_, c)| {
            let key = call_arg(c, 0, "key")
                .or_else(|| call_arg(c, 0, "property"))
                .and_then(|k| ch.model.const_str(k))?;
            let value = call_arg(c, 1, "value").and_then(|v| ch.model.const_str(v))?;
            Some((key.to_string(), value.to_string()))
        })
        .collect();
    out.reverse();
    out
}

// ------------------------------------------------------------------ matcher

/// How a config write reaches Spark.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Via {
    /// `spark.conf.set(k, v)` / `spark.conf.unset(k)` on the running session.
    RuntimeConf,
    /// `spark.sql("SET k = v")` on the running session.
    Sql,
    /// `SparkSession.builder.config(k, v)` / `config(map={..})`.
    Builder,
    /// `SparkConf().set(k, v)` / `setIfMissing` / `setAll([(k, v), ..])`.
    SparkConf,
}

impl Via {
    /// Changes the configuration of a session that is already running.
    pub fn is_runtime(self) -> bool {
        matches!(self, Via::RuntimeConf | Via::Sql)
    }
}

/// Whether a config write takes effect: a launch-time setting (the settings
/// catalogue's [`Owner::Launch`]) written on a session that already runs — at runtime
/// (`spark.conf.set`, SQL `SET`), or by builder / `SparkConf` code in a notebook whose
/// session is already up ([`super::config_stream::session_already_running`]) — does
/// nothing. CFG003 reports exactly the writes this rejects; config-value verdicts only
/// see the others.
pub(crate) fn takes_effect(ch: &mut Checker, w: &Write) -> bool {
    if !catalogue::launch_time(&w.key) {
        return true;
    }
    if w.via.is_runtime() {
        return false;
    }
    !(ch.is_notebook() && super::config_stream::session_already_running(ch, w.at))
}

/// A config write with a constant key.
#[derive(Debug, Clone)]
pub(crate) struct Write {
    /// Lower-cased key.
    pub key: String,
    /// The key as written (trimmed), for messages.
    pub name: String,
    /// Normalised constant value text (`"false"`, `"-1"`, `"10m"`); `None` for an
    /// unset or a value that is not constant.
    pub value: Option<String>,
    /// `spark.conf.unset(k)`.
    pub unset: bool,
    pub via: Via,
    /// The range to report (the method call).
    pub at: TextRange,
    /// Builder / `SparkConf` writes: the object configured (the range of the chain's
    /// root, `SparkSession.builder` or the `SparkConf()` call, followed through names
    /// bound once); `None` for runtime writes or when no single root is known.
    pub target: Option<TextRange>,
}

const SPARKCONF_SETTERS: &[&str] = &[
    "set",
    "setAll",
    "setAppName",
    "setMaster",
    "setIfMissing",
    "setExecutorEnv",
    "setSparkHome",
];

/// How many names a `SparkConf` receiver is followed through.
const SPARKCONF_HOPS: Hops = Hops::DEFAULT;

/// A `SparkConf()` constructor call.
fn is_sparkconf_new(ch: &Checker, e: &Expr) -> bool {
    let Expr::Call(c) = e else { return false };
    ch.model
        .qualified_name(&c.func)
        .is_some_and(|q| matches!(q.as_str(), "pyspark.SparkConf" | "pyspark.conf.SparkConf"))
}

/// `SparkConf()` / `SparkConf().setAppName(..)` / a name bound once to one: the
/// chain through the setters (no if-arms, a name with several bindings or an unknown
/// value is no single answer) ends at the constructor.
fn is_sparkconf(ch: &Checker, e: &Expr) -> bool {
    let walk = Walk {
        budget: Budget::Hops(SPARKCONF_HOPS),
        if_arms: false,
        unknown: Unknown::EndAll,
    };
    let paths = ch
        .model
        .chain(e, walk, &mut |s| {
            if is_sparkconf_new(ch, s) {
                return None;
            }
            match method_call(s) {
                Some((_, recv, m)) if SPARKCONF_SETTERS.contains(&m) => Some(recv),
                _ => None,
            }
        })
        .paths();
    matches!(&paths[..], [p] if p.root.is_some_and(|r| is_sparkconf_new(ch, r)))
}

/// A config value's text as Spark reads it ([`SemanticModel::option_text`]), trimmed
/// (Spark's config converters trim).
fn value_text(ch: &Checker, e: &Expr) -> Option<String> {
    ch.model.option_text(e).map(|t| t.trim().to_string())
}

/// Constant key text as written (trimmed): `KEY`, `PREFIX + ".enabled"`, `f"{PREFIX}.x"`.
fn key_text(ch: &Checker, e: &Expr) -> Option<String> {
    ch.model.exact_text(e).map(|t| t.trim().to_string())
}

/// The dict literals `e` holds on every path that holds one (`config(map=SETTINGS)`,
/// `SETTINGS` bound in an if/else gives both dicts' writes).
fn dicts_of<'e>(ch: &Checker<'e>, e: &'e Expr) -> Vec<&'e ast::ExprDict> {
    ch.model.dicts_of(e, Hops::DEFAULT).0
}

/// The (key, value) items a `set(k, v)` call inside `for k, v in <items>:` writes,
/// when `k` and `v` are the two names of that loop's target and the items are
/// constant ([`SemanticModel::items_of`](sparklint_semantic::SemanticModel::items_of)
/// on every path: `D.items()` over dict literals, list / tuple / set literals of
/// 2-tuples). Items that are no pair and unknown spreads are skipped.
fn loop_pairs<'e>(ch: &Checker<'e>, k: &Expr, v: &Expr) -> Option<Vec<(&'e Expr, &'e Expr)>> {
    let (Expr::Name(kn), Expr::Name(vn)) = (k, v) else {
        return None;
    };
    let (bk, bv) = (ch.model.single_binding(kn)?, ch.model.single_binding(vn)?);
    if ch.model.binding(bk).stmt_range != ch.model.binding(bv).stmt_range {
        return None;
    }
    let (target, items) = ch.model.for_items(bk, Hops::DEFAULT)?;
    let Expr::Tuple(t) = target else {
        return None;
    };
    let [Expr::Name(t0), Expr::Name(t1)] = &t.elts[..] else {
        return None;
    };
    if t0.id != kn.id || t1.id != vn.id {
        return None;
    }
    Some(items.items.iter().filter_map(|it| it.pair()).collect())
}

/// The config writes with a constant key made by this call (several for
/// `config(map={...})` / `SparkConf().setAll([...])`). This is the one matcher for
/// Spark config writes: rules learn about config only through it and [`in_force`].
pub(crate) fn writes(ch: &Checker, c: &ast::ExprCall, expr: &Expr) -> Vec<Write> {
    let mut ws = matched_writes(ch, c, expr);
    if ws.iter().any(|w| !w.via.is_runtime()) {
        let target = configured_object(ch, expr);
        for w in ws.iter_mut().filter(|w| !w.via.is_runtime()) {
            w.target = target;
        }
    }
    ws
}

/// The builder / `SparkConf` a launch write configures: the root of the method chain
/// ending at `expr` (`SparkSession.builder`, a `SparkConf()` call), through names
/// bound once; `None` when there is no single root (a builder rebound in a loop).
fn configured_object(ch: &Checker, expr: &Expr) -> Option<TextRange> {
    let walk = Walk {
        budget: Budget::Hops(SPARKCONF_HOPS),
        if_arms: false,
        unknown: Unknown::EndAll,
    };
    let paths = ch
        .model
        .chain(expr, walk, &mut |s| method_call(s).map(|(_, recv, _)| recv))
        .paths();
    match &paths[..] {
        [p] => p.root.map(|r| r.range()),
        _ => None,
    }
}

fn matched_writes(ch: &Checker, c: &ast::ExprCall, expr: &Expr) -> Vec<Write> {
    let at = method_range(expr);
    let pair = |via: Via, k: Option<&Expr>, v: Option<&Expr>| -> Vec<Write> {
        // `for k, v in SETTINGS.items(): spark.conf.set(k, v)`: one write per item.
        if let (Some(k), Some(v)) = (k, v)
            && let Some(items) = loop_pairs(ch, k, v)
        {
            return items
                .into_iter()
                .filter_map(|(k, v)| {
                    let name = key_text(ch, k)?;
                    Some(Write {
                        key: catalogue::fold(&name),
                        name,
                        value: value_text(ch, v),
                        unset: false,
                        via,
                        at,
                        target: None,
                    })
                })
                .collect();
        }
        match (k.and_then(|k| key_text(ch, k)), v) {
            (Some(name), Some(v)) => vec![Write {
                key: catalogue::fold(&name),
                name,
                value: value_text(ch, v),
                unset: false,
                via,
                at,
                target: None,
            }],
            _ => Vec::new(),
        }
    };
    if let Some(sc) = ch
        .model
        .spark_call_named(expr, &["set", "unset", "config", "sql"])
    {
        return match (sc.class(), sc.method) {
            (Ty::RuntimeConfig, "set") => {
                pair(Via::RuntimeConf, sc.arg(0, "key"), sc.arg(1, "value"))
            }
            (Ty::RuntimeConfig, "unset") => sc
                .arg(0, "key")
                .and_then(|k| key_text(ch, k))
                .map(|name| {
                    vec![Write {
                        key: catalogue::fold(&name),
                        name,
                        value: None,
                        unset: true,
                        via: Via::RuntimeConf,
                        at,
                        target: None,
                    }]
                })
                .unwrap_or_default(),
            (Ty::SessionBuilder, "config") => {
                let mut maps = sc
                    .arg(0, "key")
                    .map(|k| dicts_of(ch, k))
                    .unwrap_or_default();
                if maps.is_empty() {
                    maps = sc
                        .arg(99, "map")
                        .map(|m| dicts_of(ch, m))
                        .unwrap_or_default();
                }
                if !maps.is_empty() {
                    maps.iter()
                        .flat_map(|d| &d.items)
                        .flat_map(|it| pair(Via::Builder, it.key.as_ref(), Some(&it.value)))
                        .collect()
                } else {
                    pair(Via::Builder, sc.arg(0, "key"), sc.arg(1, "value"))
                }
            }
            (t, "sql") if t.is_session() => ch
                .model
                .sql_query(c)
                .and_then(|q| q.set_pair())
                .and_then(|p| {
                    Some(vec![Write {
                        key: catalogue::fold(&p.key),
                        name: p.key,
                        value: Some(p.value?),
                        unset: false,
                        via: Via::Sql,
                        at,
                        target: None,
                    }])
                })
                .unwrap_or_default(),
            _ => Vec::new(),
        };
    }
    match method_call(expr) {
        Some((_, recv, "set" | "setIfMissing")) if is_sparkconf(ch, recv) => pair(
            Via::SparkConf,
            call_arg(c, 0, "key"),
            call_arg(c, 1, "value"),
        ),
        Some((_, recv, "setAll")) if is_sparkconf(ch, recv) => {
            let items = call_arg(c, 0, "pairs")
                .and_then(|p| ch.model.items_of(p, Hops::DEFAULT))
                .unwrap_or_default();
            items
                .items
                .iter()
                .filter_map(|it| it.pair())
                .flat_map(|(k, v)| pair(Via::SparkConf, Some(k), Some(v)))
                .collect()
        }
        _ => Vec::new(),
    }
}

/// Every config write of a file by lower-cased key, in source order: anything
/// [`writes`] sees (conf.set / unset, builder config, SparkConf, SQL `SET`). A key
/// mentioned only in a comment or an unrelated string is not in it. Built once per
/// file ([`file_settings`]); the question rules ask of it is [`in_force`].
#[derive(Debug, Default)]
pub(crate) struct FileSettings {
    by_key: FxHashMap<String, Vec<Write>>,
}

impl FileSettings {
    /// The writes of `key` (any casing), in source order.
    pub(crate) fn writes(&self, key: &str) -> &[Write] {
        self.by_key
            .get(&catalogue::fold(key))
            .map_or(&[], Vec::as_slice)
    }

    /// The constant values `key` is set to, in source order.
    #[allow(dead_code)] // not every build reads it
    pub(crate) fn values<'s>(&'s self, key: &str) -> impl Iterator<Item = &'s str> + 's {
        self.writes(key).iter().filter_map(|w| w.value.as_deref())
    }

    /// The writes of every spelling of `meaning` (catalogue rows and aliases), ordered
    /// by position in the file.
    fn writes_of(&self, meaning: Meaning) -> Vec<&Write> {
        let mut out: Vec<&Write> = catalogue::spellings(meaning)
            .flat_map(|k| self.writes(k))
            .collect();
        out.sort_by_key(|w| w.at.start());
        out
    }

    /// The writes of `key` (any casing) that start after `at`, in source order.
    fn later(&self, key: &str, at: TextRange) -> impl Iterator<Item = &Write> {
        self.writes(key)
            .iter()
            .filter(move |w| w.at.start() > at.start())
    }
}

/// The value of a setting in force at a call ([`in_force`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InForce {
    /// No write sets it (Spark's default applies).
    Default,
    /// Set; the value text when it is constant.
    Set(Option<String>),
}

impl InForce {
    /// The setting is explicitly set (to any value).
    pub(crate) fn is_set(&self) -> bool {
        matches!(self, InForce::Set(_))
    }

    /// The constant value in force, if set to one.
    pub(crate) fn value(&self) -> Option<&str> {
        match self {
            InForce::Set(v) => v.as_deref(),
            InForce::Default => None,
        }
    }
}

/// The value of the setting `meaning` (every catalogue spelling) in force at the call
/// at `at`: the last write before it in the file that takes effect ([`takes_effect`]);
/// `spark.conf.unset(k)` clears it back to Spark's default. Source order is the
/// order: a write placed after the call does not count (also when a function defined
/// earlier is called later).
pub(crate) fn in_force(ch: &mut Checker, meaning: Meaning, at: TextRange) -> InForce {
    let before: Vec<Write> = file_settings(ch)
        .writes_of(meaning)
        .into_iter()
        .filter(|w| w.at.start() < at.start())
        .cloned()
        .collect();
    let mut now = InForce::Default;
    for w in &before {
        if !takes_effect(ch, w) {
            continue;
        }
        now = if w.unset {
            InForce::Default
        } else {
            InForce::Set(w.value.clone())
        };
    }
    now
}

/// The per-file settings index ([`FileSettings`]), built on first use.
pub(crate) fn file_settings<'c>(ch: &'c Checker) -> &'c FileSettings {
    ch.state.conf_index.get_or_init(|| {
        struct V<'c, 'a> {
            ch: &'c Checker<'a>,
            index: FileSettings,
        }
        impl<'b> Visitor<'b> for V<'_, '_> {
            fn visit_expr(&mut self, e: &'b Expr) {
                if let Expr::Call(c) = e {
                    for w in writes(self.ch, c, e) {
                        self.index.by_key.entry(w.key.clone()).or_default().push(w);
                    }
                }
                visitor::walk_expr(self, e);
            }
        }
        let mut v = V {
            ch,
            index: FileSettings::default(),
        };
        for s in &ch.module.body {
            v.visit_stmt(s);
        }
        v.index
    })
}

/// Spark's `byteFromString` (bytes unit): `"10485760"`, `"10m"`, `"1gb"`, `"-1"`
/// ([`sparklint_source::spark_conf::bytes`]).
pub(crate) fn parse_bytes(s: &str) -> Option<i128> {
    sparklint_source::spark_conf::bytes(s).map(i128::from)
}

/// `1073741824` → `1 GB`, `10485760` → `10 MB`, `"1.5g"` → `1.5 GB`. The largest unit
/// that shows the value EXACTLY (whole or one decimal) wins, so a value just past a
/// threshold never prints as the threshold itself (`"1025m"` → `1025 MB`, not `1.0 GB`).
pub(crate) fn human_bytes(n: i128) -> String {
    const UNITS: &[(&str, i128)] = &[
        ("TB", 1 << 40),
        ("GB", 1 << 30),
        ("MB", 1 << 20),
        ("KB", 1 << 10),
    ];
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

fn is_false(v: &str) -> bool {
    sparklint_source::spark_conf::is_false(v)
}

// ------------------------------------------------------------------ CFG001

const CFG001_AQE: Msg = Msg::new(
    "CFG001",
    "aqe-disabled",
    "Adaptive Query Execution disabled ({key}=false): no partition coalescing, skew-join splitting or runtime broadcast conversion for the rest of the session.",
)
.help("Remove the line. If one query misbehaves under AQE, fix that query (a join hint, or a targeted AQE setting) instead of switching AQE off for everything.");
const CFG001_COALESCE: Msg = Msg::new(
    "CFG001",
    "coalescing-disabled",
    "AQE partition coalescing disabled: every shuffle keeps spark.sql.shuffle.partitions tasks, however little data it has (many tiny tasks and small output files).",
)
.help("Remove the line; to bound task size use spark.sql.adaptive.advisoryPartitionSizeInBytes instead.");
const CFG001_SKEW: Msg = Msg::new(
    "CFG001",
    "skew-join-disabled",
    "AQE skew-join handling disabled: a skewed join key leaves one straggler task holding the whole stage.",
)
.help("Remove the line; tune spark.sql.adaptive.skewJoin.skewedPartitionFactor / ...ThresholdInBytes if splitting is too eager.");

fn aqe_disabled(s: &Setting) -> Option<Finding> {
    if !is_false(s.value) {
        return None;
    }
    let key = s.key;
    Some(match s.meaning {
        M::AqeEnabled => finding!(CFG001_AQE, key),
        M::AqeCoalesce => finding!(CFG001_COALESCE),
        M::AqeSkewJoin => finding!(CFG001_SKEW),
        _ => return None,
    })
}

// ------------------------------------------------------------------ CFG002 / CFG007

const BROADCAST_KEYS: &[Meaning] = &[M::BroadcastThreshold, M::AqeBroadcastThreshold];

const CFG002: Msg = Msg::new(
    "CFG002",
    "broadcast-disabled",
    "{key}={value} disables {scope} for the whole session: every small-table join becomes a sort-merge join that shuffles the large side.",
)
.help("Remove it. For the one join that misbehaved, use a hint on that join (df.hint(\"merge\") or hint(\"shuffle_hash\")) instead.");

fn broadcast_disabled(s: &Setting) -> Option<Finding> {
    let n = parse_bytes(s.value)?;
    if n > 0 {
        return None;
    }
    let (key, value) = (s.key, s.value);
    let scope = if s.meaning == M::AqeBroadcastThreshold {
        "runtime (AQE) broadcast conversion"
    } else {
        "automatic broadcast joins"
    };
    Some(finding!(CFG002, key, value, scope))
}

/// Spark's hard limit for one broadcast relation.
const BROADCAST_HARD_LIMIT: i128 = 8 << 30;

const CFG007_HELP: &str = "Keep the default and broadcast specific small, filtered frames with F.broadcast(df); keep table statistics fresh (ANALYZE TABLE ... COMPUTE STATISTICS).";
const CFG007_HARD_LIMIT: Msg = Msg::new(
    "CFG007",
    "over-hard-limit",
    "{key} set to {size}: at or above Spark's 8 GB broadcast limit, so any join that qualifies fails (\"Cannot broadcast the table that is larger than 8GB\"), usually after the driver runs out of memory building it.",
)
.help(CFG007_HELP);
const CFG007_RAISED: Msg = Msg::new(
    "CFG007",
    "raised",
    "{key} raised to {size}: every table estimated under that size is collected to the driver and copied to every executor (driver OOM / broadcast timeouts; stale statistics let big tables through).",
)
.help(CFG007_HELP);

fn broadcast_threshold_too_high(s: &Setting) -> Option<Finding> {
    let n = parse_bytes(s.value)?;
    let max = s.settings.broadcast_threshold_max;
    if max == 0 || n < max as i128 {
        return None;
    }
    let key = s.key;
    let size = human_bytes(n);
    Some(if n >= BROADCAST_HARD_LIMIT {
        finding!(CFG007_HARD_LIMIT, key, size).with_severity(Severity::Error)
    } else {
        finding!(CFG007_RAISED, key, size)
    })
}

// ------------------------------------------------------------------ CFG008

const CFG008: Msg = Msg::new(
    "CFG008",
    "pushdown-disabled",
    "{key}=false: {format} scans stop using row-group min/max statistics to skip data, so every filtered read decodes all of it.",
)
.help("Remove the line. If one reader bug forced it, set it back right after that read (or noqa it with the reason).");

/// CSV / JSON / Avro (Spark 3.0+ / 3.1+): filters are applied while parsing, so
/// rows that fail them are never converted. Smaller effect than skipping whole
/// row groups, hence info.
const CFG008_PARSER: Msg = Msg::new(
    "CFG008",
    "parser-pushdown-disabled",
    "{key}=false: {format} reads stop applying filters while parsing, so every row is converted in full before the filter drops it.",
)
.help("Remove the line (the default is true). If one reader bug forced it, set it back right after that read (or noqa it with the reason).");

fn predicate_pushdown_disabled(s: &Setting) -> Option<Finding> {
    if !is_false(s.value) {
        return None;
    }
    let key = s.key;
    let (format, parser) = match s.meaning {
        M::ParquetFilterPushdown => ("Parquet", false),
        M::OrcFilterPushdown => ("ORC", false),
        M::CsvFilterPushdown => ("CSV", true),
        M::JsonFilterPushdown => ("JSON", true),
        M::AvroFilterPushdown => ("Avro", true),
        _ => return None,
    };
    if parser {
        return Some(finding!(CFG008_PARSER, key, format).info());
    }
    Some(finding!(CFG008, key, format))
}

// ------------------------------------------------------------------ CFG009

const COMPACTION_HELP: &str = "Remove it and let Delta size files (optimized writes + auto compaction). If one latency-bound stream needs it off, set the table property on that table only and schedule OPTIMIZE for it.";
const CFG009: Msg = Msg::new(
    "CFG009",
    "session",
    "{key}=false turns off {what} for {scope}: appends, MERGEs and streaming writes leave many small files (slower reads, a bigger Delta log, OPTIMIZE debt).",
)
.help(COMPACTION_HELP);
const CFG009_TABLE: Msg = Msg::new(
    "CFG009",
    "table-property",
    "Table property {properties} = false: writes to this table stop sizing their files, so appends and streaming writes leave many small files (slower reads, OPTIMIZE debt).",
)
.help(COMPACTION_HELP);

fn delta_file_compaction_disabled(s: &Setting) -> Option<Finding> {
    if !is_false(s.value) {
        return None;
    }
    let key = s.key;
    let what = match s.meaning {
        M::OptimizeWrite => "optimized writes",
        M::AutoCompact => "auto compaction",
        _ => return None,
    };
    let scope = if s.owner == Owner::DeltaDefault {
        "every Delta table this session creates"
    } else {
        "every Delta table this session writes"
    };
    Some(finding!(CFG009, key, what, scope))
}

/// `delta.autoOptimize.optimizeWrite` / `autoCompact` = false, one finding naming
/// every such property of the statement.
fn compaction_properties_off(props: &[Prop]) -> Option<Finding> {
    let mut off: Vec<&str> = Vec::new();
    for p in props {
        if is_false(&p.value) && !off.contains(&p.key) {
            off.push(p.key);
        }
    }
    if off.is_empty() {
        return None;
    }
    Some(finding!(CFG009_TABLE, properties = off.join(", ")))
}

// ------------------------------------------------------------------ CFG010

const CFG010: Msg = Msg::new(
    "CFG010",
    "disk-cache-disabled",
    "spark.databricks.io.cache.enabled=false turns off the Databricks disk cache: every later read of the same Parquet/Delta files goes back to cloud storage instead of the workers' local SSDs.",
)
.help("Remove the line (usually left over from a cold-read benchmark). If a job really must not cache, noqa it with the reason.");

fn disk_cache_disabled(s: &Setting) -> Option<Finding> {
    if !is_false(s.value) {
        return None;
    }
    Some(finding!(CFG010))
}

// ------------------------------------------------------------------ CFG011

/// At or above this many rows per Arrow batch, wide rows exhaust Python-worker memory.
const ARROW_BATCH_HIGH: i64 = 100_000;
/// Below this many rows per batch, the vectorised path loses most of its benefit.
const ARROW_BATCH_LOW: i64 = 500;

const CFG011_HIGH_HELP: &str = "Keep the default {default}, or lower it for wide rows; for memory per batch use spark.sql.execution.arrow.maxBytesPerBatch and size spark.executor.memoryOverhead for Python.";
const CFG011_UNLIMITED: Msg = Msg::new(
    "CFG011",
    "unlimited",
    "{key}={n} removes the Arrow batch limit: each pandas UDF / applyInPandas / mapInPandas / toPandas batch holds a whole partition outside the JVM heap (Python worker killed, exit 137, no JVM error).",
)
.help(CFG011_HIGH_HELP)
.setting(M::ArrowMaxRecordsPerBatch, Show::Text);
const CFG011_HIGH: Msg = Msg::new(
    "CFG011",
    "too-high",
    "{key}={n} (default {default}): Arrow batches live in executor memory overhead, so big batches of wide rows get Python workers killed (exit 137 / container exceeded memory) on every pandas UDF in the job.",
)
.help(CFG011_HIGH_HELP)
.setting(M::ArrowMaxRecordsPerBatch, Show::Text);
const CFG011_LOW: Msg = Msg::new(
    "CFG011",
    "too-low",
    "{key}={n} (default {default}): batches this small spend more time crossing the JVM/Python boundary than computing, losing most of the vectorised speed-up.",
)
.help("Use the default {default} unless rows are very wide; if memory forced this, raise spark.executor.memoryOverhead instead.")
.setting(M::ArrowMaxRecordsPerBatch, Show::Text);

fn arrow_batch_size_extreme(s: &Setting) -> Option<Finding> {
    let n: i64 = s.value.trim().parse().ok()?;
    if n <= 0 {
        Some(finding!(CFG011_UNLIMITED, n))
    } else if n >= ARROW_BATCH_HIGH {
        Some(finding!(CFG011_HIGH, n))
    } else if n < ARROW_BATCH_LOW {
        Some(finding!(CFG011_LOW, n).info())
    } else {
        None
    }
}

// ------------------------------------------------------------------ CFG012

/// Below this, scan or post-shuffle tasks get so small that scheduling dominates.
const PARTITION_SIZE_LOW: i128 = 8 << 20;

const PARTITION_HIGH_HELP: &str = "Keep the default (128 MB scan / 64 MB advisory) or stay within a few hundred MB; for a skewed join, rely on AQE skew handling instead of bigger partitions.";
const PARTITION_LOW_HELP: &str = "Keep the default. If a CPU-heavy UDF stage needs more tasks, repartition that frame instead of shrinking partitions for the whole session (or noqa it with the reason).";
const CFG012_OPEN_COST: Msg = Msg::new(
    "CFG012",
    "open-cost-free",
    "{key}={value} (default {default}): small files count as free to open, so one scan task gets packed with thousands of them (slow listing-bound straggler tasks).",
)
.help(PARTITION_LOW_HELP)
.setting(M::FileOpenCost, Show::Bytes);
const CFG012_HIGH: Msg = Msg::new(
    "CFG012",
    "too-big",
    "{key} set to {size} (default {default}): {what} tasks this big spill to disk or run executors out of memory, and too few of them leave cores idle.",
)
.help(PARTITION_HIGH_HELP);
const CFG012_LOW: Msg = Msg::new(
    "CFG012",
    "too-small",
    "{key} set to {size} (default {default}): {what} partitions this small turn every stage into thousands of tiny tasks (scheduling overhead, many small output files).",
)
.help(PARTITION_LOW_HELP);

fn file_partition_size_extreme(s: &Setting) -> Option<Finding> {
    let (name, v) = (s.key, s.value);
    let n = parse_bytes(v)?;
    let (high, what) = match s.meaning {
        M::MaxPartitionBytes => (1i128 << 30, "scan"),
        M::FileOpenCost => {
            // Only 0 / negative is a problem: every file then counts as free to open.
            if n > 0 {
                return None;
            }
            return Some(finding!(CFG012_OPEN_COST, value = v).info());
        }
        M::AdvisoryPartitionSize => (2i128 << 30, "post-shuffle"),
        _ => return None,
    };
    let default = Show::Bytes.default_of(s.meaning)?;
    if n <= 0 {
        return None;
    }
    let size = human_bytes(n);
    if n > high {
        Some(finding!(CFG012_HIGH, key = name, size, default, what))
    } else if n < PARTITION_SIZE_LOW {
        Some(finding!(CFG012_LOW, key = name, size, default, what).info())
    } else {
        None
    }
}

// ------------------------------------------------------------------ CFG013

const CFG013: Msg = Msg::new(
    "CFG013",
    "min-partition-num",
    "{key}={value} makes AQE keep about {value} post-shuffle partitions or more: the coalescing target shrinks to the shuffle size / {value} (on Databricks it also overrides minPartitionSize), so small shuffles keep many tiny tasks (and small output files). The key is deprecated since Spark 3.2.",
)
.help("Remove it (Databricks: \"Don't set this property\"). To control partition size use spark.sql.adaptive.advisoryPartitionSizeInBytes / coalescePartitions.minPartitionSize; to make AQE follow the advisory size, set spark.sql.adaptive.coalescePartitions.parallelismFirst=false.");
const CFG013_LEGACY: Msg = Msg::new(
    "CFG013",
    "legacy-key",
    "{key}={value} is a Spark 2.x setting that Spark 3.0 and later ignore: it no longer sets a minimum post-shuffle partition count.",
)
.help("Remove it. AQE coalesces post-shuffle partitions by size: spark.sql.adaptive.advisoryPartitionSizeInBytes / coalescePartitions.minPartitionSize.");

fn aqe_min_partition_num_set(s: &Setting) -> Option<Finding> {
    // The Spark 2.x key still works when the project targets Spark 2.
    if s.meaning == M::LegacyMinPostShufflePartitions && s.settings.spark_version >= (3, 0) {
        return Some(finding!(CFG013_LEGACY, key = s.key, value = s.value).info());
    }
    // Spark rejects anything but a positive int; 1 is the same as
    // `parallelismFirst=false` (AQE follows the advisory size), so harmless.
    let n: i64 = s.value.trim().parse().ok()?;
    if n <= 1 {
        return None;
    }
    Some(finding!(CFG013, key = s.key, value = s.value).info())
}

// ------------------------------------------------------------------ CFG014

const CFG014_HELP: &str = "Remove the line (usually a workaround for one old codegen-size or reader-type error). If one query still needs it, set it back right after that query, or noqa it with the reason. On Photon compute the cost falls on the operators and scans that run in the Spark engine (Photon runs its own columnar engine).";
const CFG014_CODEGEN: Msg = Msg::new(
    "CFG014",
    "whole-stage-codegen",
    "{key}=false turns off whole-stage code generation: every operator of every query runs row by row through virtual iterator calls instead of one compiled loop, multiplying CPU time for the whole session.",
)
.help(CFG014_HELP);
const CFG014_PARQUET: Msg = Msg::new(
    "CFG014",
    "parquet-vectorized-reader",
    "{key}=false makes every Parquet/Delta scan decode values row by row instead of in columnar batches, multiplying CPU time for the whole session.",
)
.help(CFG014_HELP);
const CFG014_ORC: Msg = Msg::new(
    "CFG014",
    "orc-vectorized-reader",
    "{key}=false makes every ORC scan decode values row by row instead of in columnar batches, multiplying CPU time for the whole session.",
)
.help(CFG014_HELP);

fn engine_acceleration_disabled(s: &Setting) -> Option<Finding> {
    if !is_false(s.value) {
        return None;
    }
    let key = s.key;
    let m = match s.meaning {
        M::WholeStageCodegen => &CFG014_CODEGEN,
        M::ParquetVectorizedReader => &CFG014_PARQUET,
        M::OrcVectorizedReader => &CFG014_ORC,
        _ => return None,
    };
    Some(finding!(m, key))
}

// ------------------------------------------------------------------ CFG015

const CFG015_HELP: &str = "Remove the line (usually left from a plan comparison or a benchmark). If one query needs it off, set it back right after that query, or noqa it with the reason.";
const CFG015_FILE: Msg = Msg::new(
    "CFG015",
    "dynamic-file-pruning",
    "{key}=false turns off dynamic file pruning: joins and MERGEs stop skipping the Delta files of the big table that cannot match the small side, so they read every file.",
)
.help(CFG015_HELP);
const CFG015_PARTITION: Msg = Msg::new(
    "CFG015",
    "dynamic-partition-pruning",
    "{key}=false turns off dynamic partition pruning: a join on a partition column reads every partition of the big table instead of only the ones the small side selects.",
)
.help(CFG015_HELP);
const CFG015_REUSE: Msg = Msg::new(
    "CFG015",
    "exchange-reuse",
    "{key}=false turns off exchange reuse: dynamic partition pruning only runs by reusing the join's broadcast (by default), so a join on a partition column reads every partition, and a subplan used twice in one query (a self-join, a CTE read twice) runs its shuffle again.",
)
.help(CFG015_HELP);

fn dynamic_pruning_disabled(s: &Setting) -> Option<Finding> {
    if !is_false(s.value) {
        return None;
    }
    let key = s.key;
    let m = match s.meaning {
        M::DynamicFilePruning => &CFG015_FILE,
        M::DynamicPartitionPruning => &CFG015_PARTITION,
        M::ExchangeReuse => &CFG015_REUSE,
        _ => return None,
    };
    Some(finding!(m, key))
}

// ------------------------------------------------------------------ CFG016

/// Spark's `timeStringAs(s, SECONDS)` (whole seconds, as Spark reads a `timeConf(SECONDS)`
/// key) in milliseconds ([`sparklint_source::spark_conf::time_as`]).
fn parse_seconds_ms(s: &str) -> Option<i128> {
    use sparklint_source::spark_conf::{TimeUnit, time_as};
    time_as(s, TimeUnit::Seconds).map(|secs| i128::from(secs) * 1000)
}

/// The CFG016 message for a `spark.sql.broadcastTimeout` value, or None (default or
/// lower, or not a constant duration).
const CFG016_HELP: &str = "Find the join that times out: shrink or filter its broadcast side, drop a forced broadcast hint, or refresh table statistics (ANALYZE TABLE) so Spark stops broadcasting it; keep the default timeout.";
const CFG016_NEVER: Msg = Msg::new(
    "CFG016",
    "never-times-out",
    "{key}={value} (default {default}): a negative value means a broadcast never times out, so an oversized or stuck broadcast holds the whole cluster until someone kills the job.",
)
.help(CFG016_HELP)
.setting(M::BroadcastTimeout, Show::Seconds);
const CFG016_RAISED: Msg = Msg::new(
    "CFG016",
    "raised",
    "{key} raised to {timeout} (default {default}): a broadcast that needs longer is usually far bigger than estimated or built by a slow query, and the longer wait keeps the cluster busy on it (AQE broadcast stages ignore this setting since Spark 3.2).",
)
.help(CFG016_HELP)
.setting(M::BroadcastTimeout, Show::Seconds);

fn broadcast_timeout_raised(s: &Setting) -> Option<Finding> {
    let v = s.value;
    let ms = parse_seconds_ms(v)?;
    let f = if ms < 0 {
        finding!(CFG016_NEVER, value = v)
    } else {
        // Spark's default (the settings catalogue's) or lower is fine.
        let default_ms = catalogue::default_of(M::BroadcastTimeout).and_then(parse_seconds_ms)?;
        if ms <= default_ms {
            return None;
        }
        let secs = ms / 1000;
        let timeout = if secs >= 3600 && secs % 3600 == 0 {
            format!("{} h", secs / 3600)
        } else if secs >= 60 && secs % 60 == 0 {
            format!("{} min", secs / 60)
        } else {
            format!("{secs} s")
        };
        finding!(CFG016_RAISED, timeout)
    };
    Some(f.info())
}

// ------------------------------------------------------------------ CFG017

/// A `spark.driver.maxResultSize` at or above this is reported (info).
const DRIVER_RESULT_HUGE: i128 = 16 << 30;

const CFG017_HELP: &str = "Keep a limit (the default {default}, or a few GB sized below the driver memory) and bring less data to the driver: aggregate or limit in Spark, write the result to a table, or iterate with toLocalIterator().";
const CFG017_UNLIMITED: Msg = Msg::new(
    "CFG017",
    "unlimited",
    "{key}={value} removes the driver's result limit (default {default}): an oversized collect(), toPandas() or broadcast then crashes the driver with an out-of-memory error, losing the session while the cluster sits idle, instead of failing that one job cleanly.",
)
.help(CFG017_HELP)
.setting(M::DriverMaxResultSize, Show::Text);
const CFG017_HUGE: Msg = Msg::new(
    "CFG017",
    "huge",
    "{key} raised to {size} (default {default}): results this large are serialised and held on the driver, which usually runs out of memory or stalls in garbage collection before the limit is reached.",
)
.help(CFG017_HELP)
.setting(M::DriverMaxResultSize, Show::Text);

fn driver_result_limit_removed(s: &Setting) -> Option<Finding> {
    let v = s.value;
    let n = parse_bytes(v)?;
    Some(if n <= 0 {
        finding!(CFG017_UNLIMITED, value = v).with_severity(Severity::Warning)
    } else if n < DRIVER_RESULT_HUGE {
        return None;
    } else {
        finding!(CFG017_HUGE, size = human_bytes(n)).with_severity(Severity::Info)
    })
}

// ------------------------------------------------------------------ CFG018

const CFG018_HELP: &str = "Remove the line (the default true is right for almost every workload); to trade CPU for size, pick a codec with spark.io.compression.codec instead.";
const CFG018_SHUFFLE: Msg = Msg::new(
    "CFG018",
    "shuffle",
    "{key}=false: shuffle map output is written and sent uncompressed: several times more shuffle bytes over the network and on local disk.",
)
.help(CFG018_HELP);
const CFG018_SPILL: Msg = Msg::new(
    "CFG018",
    "shuffle-spill",
    "{key}=false: data spilled during shuffles is written uncompressed: several times more local disk traffic in every spilling stage.",
)
.help(CFG018_HELP);
const CFG018_BROADCAST: Msg = Msg::new(
    "CFG018",
    "broadcast",
    "{key}=false: broadcast variables and broadcast-join tables are sent uncompressed to every executor.",
)
.help(CFG018_HELP);
const CFG018_CACHE: Msg = Msg::new(
    "CFG018",
    "columnar-cache",
    "{key}=false: cached tables and DataFrames are stored uncompressed: they take several times more executor memory, so more blocks are evicted and recomputed.",
)
.help(CFG018_HELP);

fn io_compression_disabled(s: &Setting) -> Option<Finding> {
    let key = s.key;
    if !is_false(s.value) {
        return None;
    }
    let m = match s.meaning {
        M::ShuffleCompress => &CFG018_SHUFFLE,
        M::ShuffleSpillCompress => &CFG018_SPILL,
        M::BroadcastCompress => &CFG018_BROADCAST,
        M::ColumnarCacheCompressed => &CFG018_CACHE,
        _ => return None,
    };
    Some(finding!(m, key))
}

// ------------------------------------------------------------------ CFG019

const DELETION_VECTOR_HELP: &str = "Remove it (deletion vectors are the Databricks default for new tables). Keep it off only for a table that an old Delta reader or an external engine without deletion-vector support must read, and say so in a noqa.";
const CFG019: Msg = Msg::new(
    "CFG019",
    "session-default",
    "spark.databricks.delta.properties.defaults.enableDeletionVectors=false creates every new Delta table of this session without deletion vectors: every DELETE, UPDATE and MERGE rewrites each whole data file that holds a changed row instead of writing a small row bitmap (write amplification on every change).",
)
.help(DELETION_VECTOR_HELP);
const CFG019_TABLE: Msg = Msg::new(
    "CFG019",
    "table-property",
    "Table property delta.enableDeletionVectors = false: every DELETE, UPDATE and MERGE rewrites each whole data file that holds a changed row instead of writing a small row bitmap (write amplification on every change).",
)
.help(DELETION_VECTOR_HELP);

fn deletion_vectors_disabled(s: &Setting) -> Option<Finding> {
    if !is_false(s.value) {
        return None;
    }
    Some(finding!(CFG019))
}

fn deletion_vectors_property_off(props: &[Prop]) -> Option<Finding> {
    props
        .iter()
        .any(|p| is_false(&p.value))
        .then(|| finding!(CFG019_TABLE))
}

// ------------------------------------------------------------------ CFG020

/// CFG020 verdict for a `dataSkippingNumIndexedCols` value: `Some(true)` = 0 (no
/// statistics, warning), `Some(false)` = -1 (statistics on every column, info).
fn stats_cols_verdict(v: &str) -> Option<bool> {
    match v.trim().parse::<i64>().ok()? {
        0 => Some(true),
        -1 => Some(false),
        _ => None,
    }
}

const CFG020_NONE: Msg = Msg::new(
    "CFG020",
    "no-statistics",
    "{setting} writes no min/max file statistics: every filtered query reads every file (no data skipping), and ZORDER or clustering on the table prunes nothing.",
)
.help("Remove it (the default indexes the first 32 columns), or list the filter columns in delta.dataSkippingStatsColumns.");
const CFG020_ALL: Msg = Msg::new(
    "CFG020",
    "every-column",
    "{setting} collects statistics on every column: on wide tables each write pays for min/max on hundreds of columns that no filter uses.",
)
.help("List the columns queries filter on in delta.dataSkippingStatsColumns instead (or move them to the front of the schema).");

/// `setting` names the key and its value as written (`X = 0`, `X = ''`).
fn stats_finding(setting: &str, none: bool) -> Finding {
    if none {
        finding!(CFG020_NONE, setting)
    } else {
        finding!(CFG020_ALL, setting).info()
    }
}

/// `<what> = 0` / `<what> = -1` for a `dataSkippingNumIndexedCols` verdict.
fn num_indexed_finding(what: &str, none: bool) -> Finding {
    let value = if none { "0" } else { "-1" };
    stats_finding(&format!("{what} = {value}"), none)
}

fn file_statistics_disabled(s: &Setting) -> Option<Finding> {
    let none = stats_cols_verdict(s.value)?;
    Some(num_indexed_finding(
        "spark.databricks.delta.properties.defaults.dataSkippingNumIndexedCols (the default for every new Delta table of this session)",
        none,
    ))
}

/// The first statistics property of the statement that turns statistics off (or on
/// for every column).
fn file_statistics_properties(props: &[Prop]) -> Option<Finding> {
    props.iter().find_map(|p| {
        if p.meaning == Some(M::DataSkippingStatsColumns) {
            p.value
                .trim()
                .is_empty()
                .then(|| stats_finding("Table property delta.dataSkippingStatsColumns = ''", true))
        } else {
            stats_cols_verdict(&p.value).map(|none| {
                num_indexed_finding("Table property delta.dataSkippingNumIndexedCols", none)
            })
        }
    })
}

// ------------------------------------------------------------------ CFG021

/// The short names (last dotted segment) of the optimizer rules a
/// `excludedRules` value lists; empty for an empty / blank list.
fn excluded_rule_names(v: &str) -> Vec<&str> {
    v.split(',')
        .map(str::trim)
        .map(|r| r.trim_matches(|c| c == '\'' || c == '"').trim())
        .filter(|r| !r.is_empty())
        .map(|r| r.rsplit('.').next().unwrap_or(r))
        .collect()
}

const CFG021: Msg = Msg::new(
    "CFG021",
    "rules-excluded",
    "{key} turns off Catalyst optimizer rules ({rules}) for {scope} of this session: lost optimizations such as filter pushdown, column pruning or join reordering make queries read and shuffle more. Unknown rule names are silently ignored, so a name copied from another Spark version does nothing.",
)
.help("Remove it once the optimizer issue it worked around is fixed; otherwise scope it (set it back right after the affected query) and say why in a comment or noqa.");

fn optimizer_rules_excluded(s: &Setting) -> Option<Finding> {
    let names = excluded_rule_names(s.value);
    if names.is_empty() {
        return None;
    }
    let key = s.key;
    let scope = if s.meaning == M::AqeOptimizerExcludedRules {
        "every adaptive re-optimisation"
    } else {
        "every query"
    };
    let rules = if names.len() > 3 {
        format!("{} and {} more", names[..3].join(", "), names.len() - 3)
    } else {
        names.join(", ")
    };
    Some(finding!(CFG021, key, rules, scope).info())
}

// ------------------------------------------------------------------ CFG022

/// Below this a fixed Delta target file size is reported (Databricks autotunes
/// 256 MB - 1 GB by table size; its own MERGE-heavy tuning goes no lower than ~16 MB).
const TARGET_FILE_SIZE_MIN: i128 = 16 << 20;

const TARGET_FILE_SIZE_HELP: &str = "Remove it and let Databricks autotune file sizes; for a MERGE-heavy table set delta.tuneFileSizesForRewrites = true instead of a fixed small size.";
const CFG022: Msg = Msg::new(
    "CFG022",
    "session-default",
    "{key} = {size} gives every new Delta table of this session a fixed target file size below 16 MB: OPTIMIZE, auto compaction and optimized writes then aim for files that small instead of autotuning (256 MB to 1 GB by table size), so every read opens many more files and the Delta log grows with every write.",
)
.help(TARGET_FILE_SIZE_HELP);
const CFG022_TABLE: Msg = Msg::new(
    "CFG022",
    "table-property",
    "Table property delta.targetFileSize = {size} is below 16 MB: OPTIMIZE, auto compaction and optimized writes then aim for files that small instead of autotuning (256 MB to 1 GB by table size), so every read opens many more files and the Delta log grows with every write.",
)
.help(TARGET_FILE_SIZE_HELP);

/// The fixed target size `v` when it is a valid size below the threshold.
fn small_target_size(v: &str) -> Option<i128> {
    parse_bytes(v).filter(|n| (1..TARGET_FILE_SIZE_MIN).contains(n))
}

fn target_file_size_default_small(s: &Setting) -> Option<Finding> {
    let n = small_target_size(s.value)?;
    Some(finding!(CFG022, key = s.key, size = human_bytes(n)))
}

fn target_file_size_property_small(props: &[Prop]) -> Option<Finding> {
    props.iter().find_map(|p| {
        small_target_size(&p.value).map(|n| finding!(CFG022_TABLE, size = human_bytes(n)))
    })
}

#[cfg(test)]
mod tests {
    use super::{
        Conf, Finding, Prop, Setting, Severity, Via, excluded_rule_names, human_bytes, parse_bytes,
        parse_seconds_ms,
    };
    use crate::config::LinterSettings;

    /// The [`Conf`] row of `code` from the rule table.
    fn row(code: &str) -> &'static Conf {
        crate::rules::table()
            .find(|r| r.code == code)
            .and_then(|r| r.conf)
            .unwrap_or_else(|| panic!("{code} has no Conf row"))
    }

    /// `code`'s verdict on `key = value` written via `via` (key matched like the
    /// engine does: case-insensitively, shown with the row's casing).
    fn verdict_via(code: &str, key: &str, value: &str, via: Via) -> Option<Finding> {
        let row = row(code);
        let known = sparklint_source::spark_settings::lookup(key)
            .unwrap_or_else(|| panic!("{key} is not in the settings catalogue"));
        let meaning = known.meaning().expect("a watched key has a meaning");
        assert!(row.watches(meaning), "{code} does not watch {key}");
        let settings = LinterSettings::default();
        (row.verdict)(&Setting {
            key: known.name,
            meaning,
            owner: known.owner(),
            value,
            via,
            settings: &settings,
        })
    }

    fn verdict(code: &str, key: &str, value: &str) -> Option<Finding> {
        verdict_via(code, key, value, Via::RuntimeConf)
    }

    /// None = not flagged; Some(None) = flagged at the rule's default severity.
    fn sev(code: &str, key: &str, value: &str) -> Option<Option<Severity>> {
        verdict(code, key, value).map(|f| f.severity)
    }

    fn table(code: &str, props: &[(&str, &str)]) -> Option<Finding> {
        let row = row(code);
        let props: Vec<Prop> = props
            .iter()
            .map(|(k, v)| {
                let key = row
                    .table_key(k)
                    .unwrap_or_else(|| panic!("{code} does not watch {k}"));
                Prop::new(key, v.to_string())
            })
            .collect();
        (row.table_verdict.expect("table verdict"))(&props)
    }

    #[test]
    fn rows_watch_distinct_catalogued_meanings() {
        use sparklint_source::spark_settings::spellings;
        for r in crate::rules::table() {
            let Some(c) = r.conf else { continue };
            assert!(!c.keys.is_empty(), "{} watches no key", r.code);
            for (i, m) in c.keys.iter().enumerate() {
                assert!(
                    spellings(*m).next().is_some(),
                    "{}: {m:?} has no key",
                    r.code
                );
                assert!(!c.keys[..i].contains(m), "{} lists {m:?} twice", r.code);
            }
            assert_eq!(
                c.table_keys.is_empty(),
                c.table_verdict.is_none(),
                "{}",
                r.code
            );
        }
    }

    #[test]
    fn key_display_name_comes_from_the_row() {
        let f = verdict("CFG002", "SPARK.SQL.AUTOBROADCASTJOINTHRESHOLD", "-1").unwrap();
        assert!(
            f.message
                .starts_with("spark.sql.autoBroadcastJoinThreshold=-1 disables automatic")
        );
        let f = verdict(
            "CFG002",
            "spark.sql.adaptive.autoBroadcastJoinThreshold",
            "0",
        )
        .unwrap();
        assert!(f.message.contains("runtime (AQE) broadcast conversion"));
        let f = verdict("CFG008", "spark.sql.orc.filterpushdown", "false").unwrap();
        assert!(
            f.message
                .starts_with("spark.sql.orc.filterPushdown=false: ORC scans")
        );
        for (key, format) in [
            ("spark.sql.csv.filterPushdown.enabled", "CSV"),
            ("spark.sql.json.filterpushdown.enabled", "JSON"),
            ("spark.sql.avro.filterPushdown.enabled", "Avro"),
        ] {
            let f = verdict("CFG008", key, "false").unwrap();
            assert!(
                f.message
                    .contains(&format!("{format} reads stop applying filters")),
                "{key}: {}",
                f.message
            );
            assert_eq!(
                sev("CFG008", key, "FALSE"),
                Some(Some(Severity::Info)),
                "{key}"
            );
            assert_eq!(sev("CFG008", key, "true"), None, "{key}");
        }
    }

    #[test]
    fn false_switch_rows() {
        let off = [
            ("CFG001", "spark.sql.adaptive.enabled"),
            ("CFG001", "spark.sql.adaptive.skewJoin.enabled"),
            ("CFG008", "spark.sql.parquet.filterPushdown"),
            ("CFG008", "spark.sql.orc.filterPushdown"),
            ("CFG009", "spark.databricks.delta.autoCompact.enabled"),
            ("CFG010", "spark.databricks.io.cache.enabled"),
            ("CFG014", "spark.sql.codegen.wholeStage"),
            ("CFG015", "spark.databricks.optimizer.dynamicFilePruning"),
            ("CFG015", "spark.sql.exchange.reuse"),
            ("CFG018", "spark.sql.inMemoryColumnarStorage.compressed"),
            (
                "CFG019",
                "spark.databricks.delta.properties.defaults.enableDeletionVectors",
            ),
        ];
        for (code, key) in off {
            assert_eq!(sev(code, key, "false"), Some(None), "{code} {key}");
            assert_eq!(sev(code, key, "FALSE"), Some(None), "{code} {key}");
            assert_eq!(sev(code, key, "true"), None, "{code} {key}");
            assert_eq!(sev(code, key, "0"), None, "{code} {key}");
        }
    }

    #[test]
    fn pandas_on_spark_ops_on_diff_frames_row() {
        let key = "pandas_on_Spark.compute.ops_on_diff_frames";
        assert_eq!(sev("PDS005", key, "true"), Some(None));
        assert_eq!(sev("PDS005", &key.to_ascii_lowercase(), "TRUE"), Some(None));
        assert_eq!(sev("PDS005", key, "false"), None);
        assert_eq!(sev("PDS005", key, "1"), None);
    }

    #[test]
    fn compaction_wording() {
        let m = |k: &str| verdict("CFG009", k, "false").unwrap().message;
        assert!(
            m("spark.databricks.delta.optimizeWrite.enabled")
                .contains("optimized writes for every Delta table this session writes")
        );
        assert!(
            m("spark.databricks.delta.properties.defaults.autoOptimize.autoCompact")
                .contains("auto compaction for every Delta table this session creates")
        );
    }

    #[test]
    fn broadcast_threshold_bands() {
        assert_eq!(
            sev("CFG002", "spark.sql.autoBroadcastJoinThreshold", "10m"),
            None
        );
        assert_eq!(
            sev("CFG002", "spark.sql.autoBroadcastJoinThreshold", "auto"),
            None
        );
        let s = |v: &str| sev("CFG007", "spark.sql.autoBroadcastJoinThreshold", v);
        assert_eq!(s("100m"), None);
        assert_eq!(s("-1"), None);
        assert_eq!(s("1g"), Some(None));
        assert_eq!(s("2g"), Some(None));
        assert_eq!(s("8g"), Some(Some(Severity::Error)));
        assert!(
            verdict(
                "CFG007",
                "spark.sql.autoBroadcastJoinThreshold",
                "2147483648"
            )
            .unwrap()
            .message
            .contains("raised to 2 GB")
        );
    }

    /// The settings engine: whether a write takes effect (catalogue owner + how it is
    /// written + session already running) and what counts as setting it back. Each
    /// case lists `line:CODE[severity]` (`+` = "set back later" note) for CFG001,
    /// CFG003, CFG017 and CFG018.
    #[test]
    fn engine_effect_and_restore() {
        const PY: &str = "from pyspark.sql import SparkSession\nfrom pyspark import SparkConf\n";
        const DBX: &str = "# Databricks notebook source\nfrom pyspark.sql import SparkSession\n";
        let cases: &[(&str, &str, &[&str])] = &[
            // A launch-time key at runtime does nothing: CFG003 only.
            (
                PY,
                "spark.conf.set('spark.driver.maxResultSize', '0')\n\
                 spark.sql('SET spark.shuffle.compress = false')",
                &["3:CFG003[error]", "4:CFG003[error]"],
            ),
            // Builder / SparkConf in a plain module take effect: the value rule.
            (
                PY,
                "s = SparkSession.builder.config('spark.driver.maxResultSize', '0').getOrCreate()\n\
                 c = SparkConf().set('spark.shuffle.compress', 'false')",
                &["3:CFG017[warning]", "4:CFG018[warning]"],
            ),
            // The same writes on a running notebook session are ignored: CFG003 only
            // (the value rule stays silent).
            (
                DBX,
                "s = SparkSession.builder.config('spark.driver.maxResultSize', '0').getOrCreate()\n\
                 s = SparkSession.builder.config('spark.shuffle.compress', 'false').getOrCreate()",
                &["3:CFG003[warning]", "4:CFG003[warning]"],
            ),
            // A later write that does nothing sets nothing back.
            (
                PY,
                "s = SparkSession.builder.config('spark.shuffle.compress', 'false').getOrCreate()\n\
                 s.conf.set('spark.shuffle.compress', 'true')\n\
                 s.conf.unset('spark.shuffle.compress')",
                &["3:CFG018[warning]", "4:CFG003[error]", "5:CFG003[error]"],
            ),
            // A repeat of the same flagged value is no restore.
            (
                PY,
                "spark.conf.set('spark.sql.adaptive.enabled', 'false')\n\
                 spark.conf.set('spark.sql.adaptive.enabled', 'false')",
                &["3:CFG001[warning]", "4:CFG001[warning]"],
            ),
            // An effective later write of an accepted value, or an unset, restores.
            (
                PY,
                "spark.conf.set('spark.sql.adaptive.enabled', 'false')\n\
                 spark.conf.set('spark.sql.adaptive.enabled', 'true')\n\
                 spark.conf.set('spark.sql.inMemoryColumnarStorage.compressed', 'false')\n\
                 spark.conf.unset('spark.sql.inMemoryColumnarStorage.compressed')",
                &["3:CFG001[info]+", "5:CFG018[info]+"],
            ),
            // The review's repro: builder in a running notebook, then the same values
            // at runtime. No value finding, no "set back later".
            (
                DBX,
                "spark = (SparkSession.builder\n\
                 .config('spark.shuffle.compress', 'false')\n\
                 .config('spark.driver.maxResultSize', '0')\n\
                 .getOrCreate())\n\
                 spark.conf.set('spark.shuffle.compress', 'false')\n\
                 spark.conf.set('spark.driver.maxResultSize', '0')\n\
                 spark.conf.set('spark.sql.inMemoryColumnarStorage.compressed', 'false')",
                &[
                    "4:CFG003[warning]",
                    "5:CFG003[warning]",
                    "7:CFG003[error]",
                    "8:CFG003[error]",
                    "9:CFG018[warning]",
                ],
            ),
        ];
        let settings =
            LinterSettings::for_selectors(&["CFG001", "CFG003", "CFG017", "CFG018"]).unwrap();
        for (head, body, want) in cases {
            let src = format!("{head}{body}\n");
            let f =
                sparklint_source::SourceFile::from_text(std::path::Path::new("t.py"), src.clone());
            let mut got: Vec<(usize, String)> =
                crate::lint_source(&f, &settings, &sparklint_semantic::NoSummaries, None)
                    .into_iter()
                    .map(|d| {
                        let line = src[..usize::from(d.range.start())].matches('\n').count() + 1;
                        let sev = format!("{:?}", d.severity).to_ascii_lowercase();
                        let note = if d.message.ends_with(super::SET_BACK_NOTE)
                            || d.message.ends_with(super::REPLACED_NOTE)
                        {
                            "+"
                        } else {
                            ""
                        };
                        (line, format!("{line}:{}[{sev}]{note}", d.code))
                    })
                    .collect();
            got.sort();
            let got: Vec<String> = got.into_iter().map(|(_, s)| s).collect();
            assert_eq!(got, *want, "{body}");
        }
    }

    #[test]
    fn target_file_size_bands() {
        let key = "spark.databricks.delta.properties.defaults.targetFileSize";
        for (v, flagged) in [
            ("8mb", true),
            ("1048576", true),
            ("16777215", true),
            ("512KB", true),
            ("16mb", false),
            ("16777216", false),
            ("128mb", false),
            ("1g", false),
            ("0", false),
            ("-1", false),
            ("auto", false),
            ("", false),
        ] {
            assert_eq!(sev("CFG022", key, v).is_some(), flagged, "default {v:?}");
            assert_eq!(
                table("CFG022", &[("delta.targetFileSize", v)]).is_some(),
                flagged,
                "property {v:?}"
            );
        }
        let f = verdict("CFG022", key, "8388608").unwrap();
        assert!(f.message.contains("= 8 MB"), "{}", f.message);
        assert_eq!(f.severity, None);
        let f = table("CFG022", &[("DELTA.TARGETFILESIZE", "1mb")]).unwrap();
        assert!(
            f.message
                .starts_with("Table property delta.targetFileSize = 1 MB")
        );
    }

    #[test]
    fn excluded_rule_lists() {
        assert_eq!(
            excluded_rule_names(
                "org.apache.spark.sql.catalyst.optimizer.PushDownPredicates, org.apache.spark.sql.catalyst.optimizer.ColumnPruning"
            ),
            vec!["PushDownPredicates", "ColumnPruning"]
        );
        assert_eq!(
            excluded_rule_names("ConstantFolding"),
            vec!["ConstantFolding"]
        );
        assert_eq!(excluded_rule_names("'org.a.B', ,"), vec!["B"]);
        assert!(excluded_rule_names("").is_empty());
        assert!(excluded_rule_names("  ").is_empty());
        assert!(excluded_rule_names(" , ,").is_empty());
        let m = verdict(
            "CFG021",
            "spark.sql.adaptive.optimizer.excludedRules",
            "a.A,b.B,c.C,d.D,e.E",
        )
        .unwrap();
        assert_eq!(m.severity, Some(Severity::Info));
        assert!(
            m.message
                .contains("(A, B, C and 2 more) for every adaptive re-optimisation")
        );
        assert!(verdict("CFG021", "spark.sql.optimizer.excludedRules", " ").is_none());
    }

    #[test]
    fn tblproperties_compaction_off() {
        let names = |props: &[(&str, &str)]| {
            table("CFG009", props).map(|f| {
                f.message
                    .trim_start_matches("Table property ")
                    .split(" = ")
                    .next()
                    .unwrap()
                    .to_string()
            })
        };
        assert_eq!(
            names(&[("delta.autoOptimize.optimizeWrite", "false")]).as_deref(),
            Some("delta.autoOptimize.optimizeWrite")
        );
        assert_eq!(
            names(&[
                ("delta.autooptimize.autocompact", "false"),
                ("DELTA.AUTOOPTIMIZE.OPTIMIZEWRITE", "FALSE"),
                ("delta.autoOptimize.autoCompact", "false"),
            ])
            .as_deref(),
            Some("delta.autoOptimize.autoCompact, delta.autoOptimize.optimizeWrite")
        );
        assert_eq!(names(&[("delta.autoOptimize.optimizeWrite", "true")]), None);
    }

    #[test]
    fn tblproperties_deletion_vectors_and_stats() {
        assert!(table("CFG019", &[("delta.enableDeletionVectors", "false")]).is_some());
        assert!(table("CFG019", &[("delta.enableDeletionVectors", "true")]).is_none());
        let f = table(
            "CFG020",
            &[
                ("delta.dataSkippingNumIndexedCols", "32"),
                ("delta.dataSkippingStatsColumns", " "),
                ("delta.dataSkippingNumIndexedCols", "-1"),
            ],
        )
        .unwrap();
        assert!(
            f.message
                .starts_with("Table property delta.dataSkippingStatsColumns = '' writes no")
        );
        let f = table("CFG020", &[("delta.dataskippingnumindexedcols", "-1")]).unwrap();
        assert_eq!(f.severity, Some(Severity::Info));
        assert!(table("CFG020", &[("delta.dataSkippingStatsColumns", "a,b")]).is_none());
    }

    #[test]
    fn stats_cols_bands() {
        assert_eq!(super::stats_cols_verdict("0"), Some(true));
        assert_eq!(super::stats_cols_verdict(" 0 "), Some(true));
        assert_eq!(super::stats_cols_verdict("-1"), Some(false));
        assert_eq!(super::stats_cols_verdict("32"), None);
        assert_eq!(super::stats_cols_verdict("-2"), None);
        assert_eq!(super::stats_cols_verdict("none"), None);
    }

    #[test]
    fn arrow_batch_bands() {
        let v = |s: &str| sev("CFG011", "spark.sql.execution.arrow.maxRecordsPerBatch", s);
        assert_eq!(v("10000"), None);
        assert_eq!(v("500"), None);
        assert_eq!(v("99999"), None);
        assert_eq!(v("100000"), Some(None));
        assert_eq!(v(" 1000000 "), Some(None));
        assert_eq!(v("0"), Some(None));
        assert_eq!(v("-1"), Some(None));
        assert_eq!(v("100"), Some(Some(Severity::Info)));
        assert_eq!(v("10k"), None);
        assert_eq!(v("auto"), None);
    }

    #[test]
    fn partition_size_bands() {
        let v = |k: &str, s: &str| sev("CFG012", k, s);
        let mpb = "spark.sql.files.maxpartitionbytes";
        let adv = "spark.sql.adaptive.advisorypartitionsizeinbytes";
        let old = "spark.sql.adaptive.shuffle.targetPostShuffleInputSize";
        let open = "spark.sql.files.opencostinbytes";
        let high = Some(None);
        let low = Some(Some(Severity::Info));
        assert_eq!(v(mpb, "134217728"), None);
        assert_eq!(v(mpb, "256m"), None);
        assert_eq!(v(mpb, "1g"), None);
        assert_eq!(v(mpb, "8m"), None);
        assert_eq!(v(mpb, "2g"), high);
        assert_eq!(v(mpb, "1048576"), low);
        assert_eq!(v(mpb, "4MB"), low);
        assert_eq!(v(mpb, "auto"), None);
        assert_eq!(v(mpb, "0"), None);
        assert_eq!(v(adv, "2g"), None);
        assert_eq!(v(adv, "4g"), high);
        assert_eq!(v(adv, "1m"), low);
        assert_eq!(v(old, "4g"), high);
        assert_eq!(v(open, "4194304"), None);
        assert_eq!(v(open, "0"), low);
        assert_eq!(v(open, "-1"), low);
        let m = verdict("CFG012", adv, "4g").unwrap().message;
        assert!(m.starts_with("spark.sql.adaptive.advisoryPartitionSizeInBytes set to 4 GB (default 64 MB): post-shuffle"));
    }

    #[test]
    fn min_partition_num_values() {
        let k = "spark.sql.adaptive.coalescePartitions.minPartitionNum";
        assert_eq!(sev("CFG013", k, "2"), Some(Some(Severity::Info)));
        assert_eq!(sev("CFG013", k, " 400 "), Some(Some(Severity::Info)));
        // 1 = AQE follows the advisory size; Spark rejects the rest.
        for v in ["1", "0", "-5", "1.5", "abc", ""] {
            assert!(verdict("CFG013", k, v).is_none(), "{v}");
        }
        // The Spark 2.x key: ignored since 3.0, whatever its value.
        let old = "spark.sql.adaptive.minNumPostShufflePartitions";
        for v in ["200", "1", "-1"] {
            let f = verdict("CFG013", old, v).unwrap();
            assert_eq!(f.severity, Some(Severity::Info));
            assert!(
                f.message
                    .starts_with(&format!("{old}={v} is a Spark 2.x setting")),
                "{}",
                f.message
            );
        }
    }

    #[test]
    fn bytes_like_spark() {
        assert_eq!(parse_bytes("-1"), Some(-1));
        assert_eq!(parse_bytes("10485760"), Some(10 << 20));
        assert_eq!(parse_bytes("10m"), Some(10 << 20));
        assert_eq!(parse_bytes("10MB"), Some(10 << 20));
        assert_eq!(parse_bytes(" 2g "), Some(2 << 30));
        assert_eq!(parse_bytes("16gb"), Some(16 << 30));
        assert_eq!(parse_bytes("512k"), Some(512 << 10));
        assert_eq!(parse_bytes("100b"), Some(100));
        assert_eq!(parse_bytes("-1g"), Some(-(1 << 30)));
        assert_eq!(parse_bytes("1.5g"), None);
        assert_eq!(parse_bytes("auto"), None);
        assert_eq!(parse_bytes(""), None);
        assert_eq!(parse_bytes("10 m"), None);
        assert_eq!(parse_bytes("1mib"), Some(1 << 20));
        assert_eq!(parse_bytes("9223372036854775808"), None);
    }

    #[test]
    fn seconds_like_spark() {
        assert_eq!(parse_seconds_ms("300"), Some(300_000));
        assert_eq!(parse_seconds_ms(" 600s "), Some(600_000));
        assert_eq!(parse_seconds_ms("10min"), Some(600_000));
        assert_eq!(parse_seconds_ms("10m"), Some(600_000));
        assert_eq!(parse_seconds_ms("1h"), Some(3_600_000));
        assert_eq!(parse_seconds_ms("2d"), Some(172_800_000));
        // whole seconds, as Spark reads the key
        assert_eq!(parse_seconds_ms("1500ms"), Some(1000));
        assert_eq!(parse_seconds_ms("10sec"), None);
        assert_eq!(parse_seconds_ms("-1"), Some(-1000));
        assert_eq!(parse_seconds_ms("1.5h"), None);
        assert_eq!(parse_seconds_ms("forever"), None);
        assert_eq!(parse_seconds_ms(""), None);
    }

    #[test]
    fn driver_result_bands() {
        let s = |v: &str| {
            verdict_via("CFG017", "spark.driver.maxResultSize", v, Via::Builder).map(|f| f.severity)
        };
        assert_eq!(s("0"), Some(Some(Severity::Warning)));
        assert_eq!(s("-1"), Some(Some(Severity::Warning)));
        assert_eq!(s("16g"), Some(Some(Severity::Info)));
        assert_eq!(s("32GB"), Some(Some(Severity::Info)));
        assert_eq!(s("20480m"), Some(Some(Severity::Info)));
        assert_eq!(s("1g"), None);
        assert_eq!(s("4g"), None);
        assert_eq!(s("15g"), None);
        assert_eq!(s("2147483648"), None);
        assert_eq!(s("unlimited"), None);
        assert_eq!(s("1.5g"), None);
        assert!(
            verdict_via(
                "CFG017",
                "spark.driver.maxResultSize",
                "64g",
                Via::SparkConf
            )
            .unwrap()
            .message
            .contains("64 GB")
        );
    }

    #[test]
    fn broadcast_timeout_bands() {
        let m = |s: &str| verdict("CFG016", "spark.sql.broadcastTimeout", s).map(|f| f.message);
        let v = |s: &str| m(s).is_some();
        assert!(!v("300"));
        assert!(!v("300s"));
        assert!(!v("5min"));
        assert!(!v("120"));
        assert!(!v("0"));
        assert!(v("301"));
        assert!(v("600"));
        assert!(v("1h"));
        assert!(v("36000"));
        assert!(v("-1"));
        assert!(!v("auto"));
        assert!(m("3600").unwrap().contains("1 h"));
        assert!(m("600").unwrap().contains("10 min"));
        assert!(m("301").unwrap().contains("301 s"));
    }

    /// The message variants quoted in the CFG012-CFG017 catalog entries (the public
    /// rule pages): keep both in step.
    #[test]
    fn catalog_quoted_messages_cfg012_to_cfg017() {
        let msg = |code: &str, key: &str, v: &str, via: Via| {
            verdict_via(code, key, v, via).unwrap().message
        };
        let rt = Via::RuntimeConf;
        assert_eq!(
            msg("CFG012", "spark.sql.files.maxPartitionBytes", "1m", rt),
            "spark.sql.files.maxPartitionBytes set to 1 MB (default 128 MB): scan partitions this small turn every stage into thousands of tiny tasks (scheduling overhead, many small output files)."
        );
        assert_eq!(
            msg("CFG012", "spark.sql.files.openCostInBytes", "0", rt),
            "spark.sql.files.openCostInBytes=0 (default 4 MB): small files count as free to open, so one scan task gets packed with thousands of them (slow listing-bound straggler tasks)."
        );
        assert_eq!(
            msg(
                "CFG013",
                "spark.sql.adaptive.coalescePartitions.minPartitionNum",
                "400",
                rt
            ),
            "spark.sql.adaptive.coalescePartitions.minPartitionNum=400 makes AQE keep about 400 post-shuffle partitions or more: the coalescing target shrinks to the shuffle size / 400 (on Databricks it also overrides minPartitionSize), so small shuffles keep many tiny tasks (and small output files). The key is deprecated since Spark 3.2."
        );
        assert_eq!(
            msg(
                "CFG014",
                "spark.sql.parquet.enableVectorizedReader",
                "False",
                rt
            ),
            "spark.sql.parquet.enableVectorizedReader=false makes every Parquet/Delta scan decode values row by row instead of in columnar batches, multiplying CPU time for the whole session."
        );
        assert_eq!(
            msg(
                "CFG015",
                "spark.sql.optimizer.dynamicPartitionPruning.enabled",
                "false",
                rt
            ),
            "spark.sql.optimizer.dynamicPartitionPruning.enabled=false turns off dynamic partition pruning: a join on a partition column reads every partition of the big table instead of only the ones the small side selects."
        );
        assert_eq!(
            msg("CFG015", "spark.sql.exchange.reuse", "false", rt),
            "spark.sql.exchange.reuse=false turns off exchange reuse: dynamic partition pruning only runs by reusing the join's broadcast (by default), so a join on a partition column reads every partition, and a subplan used twice in one query (a self-join, a CTE read twice) runs its shuffle again."
        );
        assert_eq!(
            msg("CFG016", "spark.sql.broadcastTimeout", "-1", rt),
            "spark.sql.broadcastTimeout=-1 (default 300 s): a negative value means a broadcast never times out, so an oversized or stuck broadcast holds the whole cluster until someone kills the job."
        );
        assert_eq!(
            msg("CFG017", "spark.driver.maxResultSize", "64g", Via::Builder),
            "spark.driver.maxResultSize raised to 64 GB (default 1g): results this large are serialised and held on the driver, which usually runs out of memory or stalls in garbage collection before the limit is reached."
        );
    }

    /// Per-file settings index: key → writes in source order, set / unset.
    #[test]
    fn file_settings_index() {
        let src = "from pyspark.sql import SparkSession\n\
            spark = SparkSession.builder.config('spark.sql.shuffle.partitions', '8').getOrCreate()\n\
            spark.conf.set('spark.sql.sources.partitionOverwriteMode', 'dynamic')\n\
            spark.conf.unset('spark.sql.sources.partitionOverwriteMode')\n\
            spark.sql('SET spark.sql.ansi.enabled = true')\n\
            # spark.conf.set('spark.sql.adaptive.enabled', 'false')\n\
            x = 'spark.sql.adaptive.enabled'\n";
        crate::checker::testing::with_checker(src, &["ALL"], |ch| {
            let idx = super::file_settings(ch);
            let mode = "spark.sql.sources.partitionoverwritemode";
            let ws = idx.writes(mode);
            assert_eq!(ws.len(), 2);
            assert_eq!(ws[0].value.as_deref(), Some("dynamic"));
            assert!(!ws[0].unset && ws[1].unset);
            assert_eq!(idx.values(mode).collect::<Vec<_>>(), ["dynamic"]);
            assert_eq!(
                idx.values("spark.sql.shuffle.partitions")
                    .collect::<Vec<_>>(),
                ["8"]
            );
            assert_eq!(idx.writes("spark.sql.ansi.enabled").len(), 1);
            // Comments and unrelated strings are no writes.
            assert!(idx.writes("spark.sql.adaptive.enabled").is_empty());
            let end = ruff_text_size::TextRange::empty(ruff_text_size::TextSize::of(src));
            assert_eq!(
                super::in_force(ch, super::M::ShufflePartitions, end),
                super::InForce::Set(Some("8".into()))
            );
            assert_eq!(
                super::in_force(ch, super::M::AqeEnabled, end),
                super::InForce::Default
            );
        });
    }

    /// The value of a setting in force at a call: the last effective write before it.
    #[test]
    fn in_force_at_a_call() {
        use super::InForce::{Default, Set};
        let set = |v: &str| Set(Some(v.to_string()));
        let head =
            "from pyspark.sql import SparkSession\nspark = SparkSession.builder.getOrCreate()\n";
        let k = "spark.sql.streaming.schemaInference";
        let cases: Vec<(&str, String, super::InForce)> = vec![
            ("not set", "READ\n".into(), Default),
            (
                "set then read",
                format!("spark.conf.set('{k}', 'true')\nREAD\n"),
                set("true"),
            ),
            (
                "false then read",
                format!("spark.conf.set('{k}', 'false')\nREAD\n"),
                set("false"),
            ),
            (
                "read then set",
                format!("READ\nspark.conf.set('{k}', 'true')\n"),
                Default,
            ),
            (
                "set then unset",
                format!("spark.conf.set('{k}', 'true')\nspark.conf.unset('{k}')\nREAD\n"),
                Default,
            ),
            (
                "any casing, SQL SET",
                "spark.sql('SET spark.sql.streaming.SCHEMAINFERENCE = true')\nREAD\n".into(),
                set("true"),
            ),
            (
                "last write wins",
                format!("spark.conf.set('{k}', 'true')\nspark.conf.set('{k}', 'false')\nREAD\n"),
                set("false"),
            ),
            (
                "non-constant value",
                format!("spark.conf.set('{k}', v)\nREAD\n"),
                Set(None),
            ),
        ];
        for (name, body, want) in cases {
            let src = format!("{head}{body}").replace("READ", "df = spark.readStream.json('/p')");
            let at = src.find("spark.readStream").unwrap();
            let at =
                ruff_text_size::TextRange::empty(ruff_text_size::TextSize::try_from(at).unwrap());
            crate::checker::testing::with_checker(&src, &["ALL"], |ch| {
                assert_eq!(
                    super::in_force(ch, super::M::StreamingSchemaInference, at),
                    want,
                    "{name}"
                );
            });
        }
    }

    /// A help text that states several defaults in prose agrees with the catalogue.
    #[test]
    fn stated_defaults_match_the_catalogue() {
        use super::super::msg::Show;
        let scan = Show::Bytes.default_of(super::M::MaxPartitionBytes).unwrap();
        let advisory = Show::Bytes
            .default_of(super::M::AdvisoryPartitionSize)
            .unwrap();
        assert!(
            super::PARTITION_HIGH_HELP.contains(&format!("({scan} scan / {advisory} advisory)")),
            "{}",
            super::PARTITION_HIGH_HELP
        );
    }

    #[test]
    fn human_bytes_is_exact() {
        let cases: &[(i128, &str)] = &[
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
        ];
        for (n, want) in cases {
            assert_eq!(human_bytes(*n), *want, "{n}");
        }
    }
}
