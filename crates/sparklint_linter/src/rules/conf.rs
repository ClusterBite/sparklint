//! Spark config: the config-value rules engine.
//!
//! Config writes are matched and resolved once per file by the settings timeline
//! ([`super::settings`]: the one config-write matcher, "value in force at this call",
//! "set back / replaced later"); this module judges the values.
//!
//! **Config-value rules.** A rule that judges the value a config key is set to is one
//! [`Conf`] row on its `Rule` (`Rule::new("CFG0nn").conf(&Conf::new(MEANINGS, verdict))`):
//! the settings it watches, by their [`Meaning`] tag in the Spark settings catalogue
//! (`sparklint_source::spark_settings`: keys, aliases, display casing, owner), and
//! a verdict function that turns a value into a [`Finding`]. A meaning with a Delta
//! table-property row (`delta.*`, the catalogue's `Owner::DeltaTable`) is also watched
//! where a statement sets table properties ([`super::table_properties`]: `spark.sql`
//! `TBLPROPERTIES (..)`, Lakeflow `table_properties={..}`, writer V2
//! `tableProperty(k, v)`, Delta builder `property(k, v)`): each watched property
//! reaches the SAME verdict as a [`Setting`] with that owner, and the verdict picks
//! its message variant by [`Setting::owner`]. Verdicts get the value already read by the catalogue row's kind
//! ([`Setting::value`]: a switch, a size in bytes, a duration in seconds, a number, a
//! list ...; a value Spark rejects reaches no verdict) and its display
//! ([`Setting::shown`], the same unit as the row's `{default}`): no verdict parses or
//! formats a value itself. This module owns the rest: one timeline walk at the end of the file for all enabled rows,
//! per-key dispatch, the display name of the key ([`Setting::key`]), skipping writes
//! that take no effect (the timeline's `Entry::effect`: a launch-time setting written
//! on a running session does nothing; CFG003 reports it and no verdict sees it), the
//! "set back later" downgrade (a flagged write that a later EFFECTIVE write of the same
//! key in the file undoes — a value the verdict accepts, or `spark.conf.unset(k)` — is
//! a scoped workaround: it stays reported, at info; a repeat of the flagged value is no
//! restore; a table property is judged per statement, at most one finding per rule
//! and statement, never set back) and reporting. Rules with an extra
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

use ruff_python_ast::{self as ast, Expr};
use ruff_text_size::TextRange;
use sparklint_source::spark_settings::{
    self as catalogue, Limit, Meaning, Meaning as M, Owner, Row as CatalogueRow, Value,
};

use super::Rule;
use super::helpers::*;
use super::msg::{Args, Msg, Shown};
pub use super::settings::Via;
use super::settings::{Entry, SettingId, Timeline, timeline};
use super::table_properties::TableProperty;
use crate::checker::Checker;
use crate::config::LinterSettings;
use crate::diagnostic::{Diagnostic, Later, Severity};
use crate::finding;

/// The config-value rules (see [`Conf`]). CFG008's JDBC-reader half is a separate hook.
pub const RULES: &[Rule] = &[
    Rule::new("CFG001")
        .conf(
            &Conf::new(
                &[M::AqeEnabled, M::AqeCoalesce, M::AqeSkewJoin],
                aqe_disabled,
            )
            .compared(),
        )
        .msgs(&[CFG001_AQE, CFG001_COALESCE, CFG001_SKEW]),
    Rule::new("CFG002")
        .conf(&Conf::new(BROADCAST_KEYS, broadcast_disabled).compared())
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
        .conf(&Conf::new(
            &[M::OptimizeWrite, M::AutoCompact],
            delta_file_compaction_disabled,
        ))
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
        .conf(&Conf::new(&[M::DeletionVectors], deletion_vectors_disabled))
        .msgs(&[CFG019, CFG019_TABLE]),
    Rule::new("CFG020")
        .conf(&Conf::new(
            &[M::DataSkippingNumIndexedCols, M::DataSkippingStatsColumns],
            file_statistics_disabled,
        ))
        .msgs(&[CFG020_NONE, CFG020_ALL]),
    Rule::new("CFG021")
        .conf(&Conf::new(
            &[M::OptimizerExcludedRules, M::AqeOptimizerExcludedRules],
            optimizer_rules_excluded,
        ))
        .msgs(&[CFG021, CFG021_IGNORED]),
    Rule::new("CFG022")
        .conf(&Conf::new(
            &[M::TargetFileSize, M::CompactionFileSize],
            file_size_small,
        ))
        .msgs(&[CFG022, CFG022_TABLE, CFG022_COMPACTION]),
];

// ------------------------------------------------------------------ rule rows

/// A config value as a verdict sees it: a session config write, or a table property
/// one statement sets ([`Setting::owner`] `DeltaTable`).
#[derive(Debug, Clone, Copy)]
pub struct Setting<'a> {
    /// The key as the catalogue spells it (usual casing, for messages).
    pub key: &'static str,
    /// What the key means (the catalogue's tag): verdicts branch on it, never on the
    /// key text.
    pub meaning: Meaning,
    /// Who owns the key (a session switch, a table default, a table property ...).
    pub owner: Owner,
    /// The key's catalogue row: its kind and Spark's default for THIS key (two keys of
    /// one meaning can default differently).
    pub row: &'static CatalogueRow,
    /// The value, read once by the catalogue row's kind (`Value::Bool(false)`,
    /// `Value::Bytes(10485760)`, `Value::Seconds(3600)` ...).
    pub value: &'a Value,
    /// The value as messages show it (`10 MB`, `1 h`): the kind's one display, the
    /// same unit as the row's `{default}`.
    pub shown: &'a str,
    /// The value text as written (normalised: `"-1"`, `"10m"`), for `key=value`
    /// messages that quote the line.
    pub text: &'a str,
    /// How the write reaches Spark (a launch-time key set on a running session is
    /// CFG003's case, not a value problem); `None` for a table property.
    pub via: Option<Via>,
    pub settings: &'a LinterSettings,
    /// Where [`Setting::sibling`] looks.
    siblings: Siblings<'a>,
}

/// Where the other settings in force next to a [`Setting`] are found.
#[derive(Debug, Clone, Copy)]
enum Siblings<'a> {
    /// A table property: the other properties of the same statement.
    Statement(&'a [TableProperty]),
    /// A session write: the file's settings timeline, at the write (`at`). A Delta
    /// table default looks at the other defaults, a session switch at the session.
    Timeline(&'a Timeline, TextRange, Owner),
    /// Nothing else is known (verdict table tests).
    #[cfg(test)]
    None,
}

/// A setting in force next to the one judged ([`Setting::sibling`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Sibling {
    /// The key as the catalogue spells it, for the judged setting's owner.
    pub key: &'static str,
    pub value: Value,
}

impl Setting<'_> {
    /// Spark's default of this key as messages show it (the same unit as
    /// [`Setting::shown`]), from its catalogue row.
    pub fn default_shown(&self) -> Option<String> {
        self.row.default_value().map(|v| v.shown())
    }

    /// The value of the setting `meaning` in force next to this one, with the same
    /// owner: for a table property the same statement's property of that meaning (the
    /// last one written), for a session write the value in force at that write on the
    /// settings timeline (`None` = not set, or not to a value its kind accepts).
    pub fn sibling(&self, meaning: Meaning) -> Option<Sibling> {
        match self.siblings {
            Siblings::Statement(props) => props.iter().rev().find_map(|p| {
                let known = p
                    .known
                    .filter(|k| k.owner() == Owner::DeltaTable && k.meaning() == Some(meaning))?;
                Some(Sibling {
                    key: known.name,
                    value: p.value.clone()?,
                })
            }),
            Siblings::Timeline(tl, at, owner) => {
                let id = if owner == Owner::DeltaDefault {
                    SettingId::TableDefault(meaning)
                } else {
                    SettingId::Session(meaning)
                };
                let value = tl.at(&id, at).value()?.clone();
                let key = catalogue::ROWS
                    .iter()
                    .find(|r| r.meaning == Some(meaning) && r.owner == owner)
                    .map_or_else(|| catalogue::name_of(meaning), |r| Some(r.name))?;
                Some(Sibling { key, value })
            }
            #[cfg(test)]
            Siblings::None => None,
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

/// Verdict on one write of a watched setting: a session config write or a table
/// property (None = not flagged).
pub type Verdict = fn(&Setting<'_>) -> Option<Finding>;

/// One config-value rule: the settings it watches and its verdicts (see the module doc).
#[derive(Debug)]
pub struct Conf {
    /// The catalogue meanings it watches (every key with that tag).
    pub keys: &'static [Meaning],
    pub verdict: Verdict,
    /// A file where this answers `true` gets none of the row's session findings
    /// (IOD019: every write sets its own cap). Asked after the walk.
    pub unless: Option<fn(&Checker) -> bool>,
    /// A switch that benchmark and lab code turns off on purpose, to see the plain plan:
    /// info in a file that compares runs ([`super::experiment`]).
    pub part_of_comparison: bool,
}

impl Conf {
    pub const fn new(keys: &'static [Meaning], verdict: Verdict) -> Self {
        Self {
            keys,
            verdict,
            unless: None,
            part_of_comparison: false,
        }
    }

    /// See [`Self::part_of_comparison`].
    pub const fn compared(mut self) -> Self {
        self.part_of_comparison = true;
        self
    }

    /// Skip the session findings of a file where `f` answers `true`.
    pub const fn unless(mut self, f: fn(&Checker) -> bool) -> Self {
        self.unless = Some(f);
        self
    }

    fn watches(&self, m: Meaning) -> bool {
        self.keys.contains(&m)
    }

    /// Watches a meaning that has a Delta table-property row.
    fn watches_table_properties(&self) -> bool {
        self.keys
            .iter()
            .any(|m| TABLE_PROPERTY_MEANINGS.contains(m))
    }
}

/// The meanings with a Delta table-property row in the catalogue
/// (`Owner::DeltaTable`; a test checks the list against the catalogue).
const TABLE_PROPERTY_MEANINGS: &[Meaning] = &[
    M::DataSkippingNumIndexedCols,
    M::DataSkippingStatsColumns,
    M::OptimizeWrite,
    M::AutoCompact,
    M::DeletionVectors,
    M::TargetFileSize,
];

/// The call hook of every enabled [`Conf`] row that watches a table property: the
/// table properties the statement sets ([`super::table_properties::of`]) are judged
/// and reported here, per statement (session settings are judged at the end, over the
/// file's settings timeline).
pub(crate) fn on_call(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    if !ch
        .hooks
        .conf
        .iter()
        .any(|(_, r)| r.watches_table_properties())
    {
        return;
    }
    let props = super::table_properties::of(ch, c, expr);
    if props.is_empty() {
        return;
    }
    for i in 0..ch.hooks.conf.len() {
        let (code, row) = ch.hooks.conf[i];
        if let Some(f) = judge_statement(row, &props, ch.settings) {
            ch.report(f.diagnostic(code, method_range(expr)));
        }
    }
}

/// `row`'s verdict on the table properties of one statement: every watched property
/// ([`Setting::owner`] `DeltaTable`) whose value its kind reads, in written order; the
/// first finding is the statement's.
fn judge_statement(
    row: &Conf,
    props: &[TableProperty],
    settings: &LinterSettings,
) -> Option<Finding> {
    props.iter().find_map(|p| {
        let known = p.known?;
        let meaning = known.meaning()?;
        if known.owner() != Owner::DeltaTable || !row.watches(meaning) {
            return None;
        }
        let value = p.value.as_ref()?;
        (row.verdict)(&Setting {
            key: known.name,
            meaning,
            owner: Owner::DeltaTable,
            row: known.row,
            value,
            shown: &value.shown(),
            text: &p.text,
            via: None,
            settings,
            siblings: Siblings::Statement(props),
        })
    })
}

/// The finish hook of every enabled [`Conf`] row.
pub(crate) fn on_finish(ch: &mut Checker) {
    for i in 0..ch.hooks.conf.len() {
        let (code, row) = ch.hooks.conf[i];
        if row.unless.is_some_and(|f| f(ch)) {
            continue;
        }
        let diags = judge(ch, code, row);
        for d in diags {
            ch.report(d);
        }
    }
}

/// `code`'s findings over the file's settings timeline, in source order: every write
/// of a watched setting that takes effect (a table property written as a session
/// setting configures nothing) is judged by the row's verdict; a flagged write that
/// the timeline says is undone later ([`super::settings::Timeline::replaced_after`]: a later effective
/// write of the same key the rule does not flag — an accepted value, an unset, a
/// value that is not constant) is info with a note, and so is a switch a file that
/// compares runs turns off ([`Conf::part_of_comparison`]).
fn judge(ch: &Checker, code: &'static str, row: &Conf) -> Vec<Diagnostic> {
    let tl = timeline(ch);
    let judged: Vec<(&Entry, Option<Finding>)> = tl
        .entries()
        .iter()
        .filter_map(|e| {
            let known = e.known?;
            let meaning = known.meaning()?;
            if known.owner() == Owner::DeltaTable || !row.watches(meaning) || !e.effect {
                return None;
            }
            // A value Spark rejects (it does not parse as the row's kind) sets nothing.
            let found = match (&e.value, e.write.value.as_deref()) {
                (Some(value), Some(text)) => (row.verdict)(&Setting {
                    key: known.name,
                    meaning,
                    owner: known.owner(),
                    row: known.row,
                    value,
                    shown: &value.shown(),
                    text,
                    via: Some(e.write.via),
                    settings: ch.settings,
                    siblings: Siblings::Timeline(tl, e.write.at, known.owner()),
                }),
                _ => None,
            };
            Some((e, found))
        })
        .collect();
    // A flagged write is known by its timeline entry: the verdict depends on nothing
    // else.
    let flagged = |l: &Entry| {
        judged
            .iter()
            .any(|(e, f)| f.is_some() && std::ptr::eq(*e, l))
    };
    let mut out = Vec::new();
    for (e, f) in &judged {
        let Some(f) = f else { continue };
        let later = match tl.replaced_after(e, flagged) {
            Later::Kept if row.part_of_comparison && ch.experiment().compares_runs() => {
                Later::Compared
            }
            later => later,
        };
        out.push(f.clone().diagnostic(code, e.write.at).with_later(later));
    }
    out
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
    if !s.value.is_false() {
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
    if s.value.number()? > 0 {
        return None;
    }
    let (key, value) = (s.key, s.text);
    let scope = if s.meaning == M::AqeBroadcastThreshold {
        "runtime (AQE) broadcast conversion"
    } else {
        "automatic broadcast joins"
    };
    Some(finding!(CFG002, key, value, scope))
}

/// Spark's hard limit for one broadcast relation.
const BROADCAST_HARD_LIMIT: Limit = Limit::bytes(8 << 30);

const CFG007_HELP: &str = "Keep the default and broadcast specific small, filtered frames with F.broadcast(df); keep table statistics fresh (ANALYZE TABLE ... COMPUTE STATISTICS).";
const CFG007_HARD_LIMIT: Msg = Msg::new(
    "CFG007",
    "over-hard-limit",
    "{key} set to {size}: at or above Spark's {hard_limit} broadcast limit, so any join that qualifies fails (\"Cannot broadcast the table that is larger than 8GB\"), usually after the driver runs out of memory building it.",
)
.help(CFG007_HELP)
.shows(&[("hard_limit", Shown::Limit(BROADCAST_HARD_LIMIT))]);
const CFG007_RAISED: Msg = Msg::new(
    "CFG007",
    "raised",
    "{key} raised to {size}: every table estimated under that size is collected to the driver and copied to every executor (driver OOM / broadcast timeouts; stale statistics let big tables through).",
)
.help(CFG007_HELP);

fn broadcast_threshold_too_high(s: &Setting) -> Option<Finding> {
    let n = s.value.number()?;
    let max = s.settings.broadcast_threshold_max;
    if max == 0 || i128::from(n) < i128::from(max) {
        return None;
    }
    let (key, size) = (s.key, s.shown);
    Some(if n >= BROADCAST_HARD_LIMIT.n {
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
    if !s.value.is_false() {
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
    if !s.value.is_false() {
        return None;
    }
    let key = s.key;
    let what = match s.meaning {
        M::OptimizeWrite => "optimized writes",
        M::AutoCompact => "auto compaction",
        _ => return None,
    };
    let scope = match s.owner {
        // One finding per statement names every compaction property it turns off.
        Owner::DeltaTable => {
            let other = if s.meaning == M::OptimizeWrite {
                M::AutoCompact
            } else {
                M::OptimizeWrite
            };
            let mut off = vec![key];
            if let Some(o) = s.sibling(other).filter(|o| o.value.is_false()) {
                off.push(o.key);
            }
            return Some(finding!(CFG009_TABLE, properties = off.join(", ")));
        }
        Owner::DeltaDefault => "every Delta table this session creates",
        _ => "every Delta table this session writes",
    };
    Some(finding!(CFG009, key, what, scope))
}

// ------------------------------------------------------------------ CFG010

const CFG010: Msg = Msg::new(
    "CFG010",
    "disk-cache-disabled",
    "spark.databricks.io.cache.enabled=false turns off the Databricks disk cache: every later read of the same Parquet/Delta files goes back to cloud storage instead of the workers' local SSDs.",
)
.help("Remove the line (usually left over from a cold-read benchmark). If a job really must not cache, noqa it with the reason.");

fn disk_cache_disabled(s: &Setting) -> Option<Finding> {
    if !s.value.is_false() {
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
.setting(M::ArrowMaxRecordsPerBatch);
const CFG011_HIGH: Msg = Msg::new(
    "CFG011",
    "too-high",
    "{key}={n} (default {default}): Arrow batches live in executor memory overhead, so big batches of wide rows get Python workers killed (exit 137 / container exceeded memory) on every pandas UDF in the job.",
)
.help(CFG011_HIGH_HELP)
.setting(M::ArrowMaxRecordsPerBatch);
const CFG011_LOW: Msg = Msg::new(
    "CFG011",
    "too-low",
    "{key}={n} (default {default}): batches this small spend more time crossing the JVM/Python boundary than computing, losing most of the vectorised speed-up.",
)
.help("Use the default {default} unless rows are very wide; if memory forced this, raise spark.executor.memoryOverhead instead.")
.setting(M::ArrowMaxRecordsPerBatch);

fn arrow_batch_size_extreme(s: &Setting) -> Option<Finding> {
    let n = s.value.number()?;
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
const PARTITION_SIZE_LOW: Limit = Limit::bytes(8 << 20);
/// Above these, scan / post-shuffle tasks get big enough to spill.
const SCAN_PARTITION_HIGH: Limit = Limit::bytes(1 << 30);
const ADVISORY_PARTITION_HIGH: Limit = Limit::bytes(2 << 30);

const PARTITION_HIGH_HELP: &str = "Keep the default ({scan_default} scan / {advisory_default} advisory) or stay within a few hundred MB; for a skewed join, rely on AQE skew handling instead of bigger partitions.";
const PARTITION_LOW_HELP: &str = "Keep the default. If a CPU-heavy UDF stage needs more tasks, repartition that frame instead of shrinking partitions for the whole session (or noqa it with the reason).";
const CFG012_OPEN_COST: Msg = Msg::new(
    "CFG012",
    "open-cost-free",
    "{key}={value} (default {default}): small files count as free to open, so one scan task gets packed with thousands of them (slow listing-bound straggler tasks).",
)
.help(PARTITION_LOW_HELP)
.setting(M::FileOpenCost);
const CFG012_HIGH: Msg = Msg::new(
    "CFG012",
    "too-big",
    "{key} set to {size} (default {default}): {what} tasks this big spill to disk or run executors out of memory, and too few of them leave cores idle.",
)
.help(PARTITION_HIGH_HELP)
.shows(&[
    ("scan_default", Shown::Default(M::MaxPartitionBytes)),
    ("advisory_default", Shown::Default(M::AdvisoryPartitionSize)),
]);
const CFG012_LOW: Msg = Msg::new(
    "CFG012",
    "too-small",
    "{key} set to {size} (default {default}): {what} partitions this small turn every stage into thousands of tiny tasks (scheduling overhead, many small output files).",
)
.help(PARTITION_LOW_HELP);

fn file_partition_size_extreme(s: &Setting) -> Option<Finding> {
    let (name, v) = (s.key, s.text);
    let n = s.value.number()?;
    let (high, what) = match s.meaning {
        M::MaxPartitionBytes => (SCAN_PARTITION_HIGH, "scan"),
        M::FileOpenCost => {
            // Only 0 / negative is a problem: every file then counts as free to open.
            if n > 0 {
                return None;
            }
            return Some(finding!(CFG012_OPEN_COST, value = v).info());
        }
        M::AdvisoryPartitionSize => (ADVISORY_PARTITION_HIGH, "post-shuffle"),
        _ => return None,
    };
    let default = s.default_shown()?;
    if n <= 0 {
        return None;
    }
    let size = s.shown;
    if n > high.n {
        Some(finding!(CFG012_HIGH, key = name, size, default, what))
    } else if n < PARTITION_SIZE_LOW.n {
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
    // Spark 3.0 dropped the key, so any text is accepted (and ignored): its row is free
    // text. Spark 2.x read it as an int.
    let n = if s.meaning == M::LegacyMinPostShufflePartitions {
        if s.settings.spark_version >= (3, 0) {
            return Some(finding!(CFG013_LEGACY, key = s.key, value = s.text).info());
        }
        catalogue::Kind::Int.parse(s.text)?.number()?
    } else {
        s.value.number()?
    };
    // Spark rejects anything but a positive int; 1 is the same as
    // `parallelismFirst=false` (AQE follows the advisory size), so harmless.
    if n <= 1 {
        return None;
    }
    Some(finding!(CFG013, key = s.key, value = s.text).info())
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
    if !s.value.is_false() {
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
    if !s.value.is_false() {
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

/// The CFG016 message for a `spark.sql.broadcastTimeout` value, or None (default or
/// lower, or not a constant duration).
const CFG016_HELP: &str = "Find the join that times out: shrink or filter its broadcast side, drop a forced broadcast hint, or refresh table statistics (ANALYZE TABLE) so Spark stops broadcasting it; keep the default timeout.";
const CFG016_NEVER: Msg = Msg::new(
    "CFG016",
    "never-times-out",
    "{key}={value} (default {default}): a negative value means a broadcast never times out, so an oversized or stuck broadcast holds the whole cluster until someone kills the job.",
)
.help(CFG016_HELP)
.setting(M::BroadcastTimeout);
const CFG016_RAISED: Msg = Msg::new(
    "CFG016",
    "raised",
    "{key} raised to {timeout} (default {default}): a broadcast that needs longer is usually far bigger than estimated or built by a slow query, and the longer wait keeps the cluster busy on it (AQE broadcast stages ignore this setting since Spark 3.2).",
)
.help(CFG016_HELP)
.setting(M::BroadcastTimeout);

fn broadcast_timeout_raised(s: &Setting) -> Option<Finding> {
    let secs = s.value.number()?;
    let f = if secs < 0 {
        finding!(CFG016_NEVER, value = s.text)
    } else {
        // Spark's default (the settings catalogue's) or lower is fine.
        if secs <= s.row.default_value()?.number()? {
            return None;
        }
        finding!(CFG016_RAISED, timeout = s.shown)
    };
    Some(f.info())
}

// ------------------------------------------------------------------ CFG017

/// A `spark.driver.maxResultSize` at or above this is reported (info).
const DRIVER_RESULT_HUGE: Limit = Limit::bytes(16 << 30);

const CFG017_HELP: &str = "Keep a limit (the default {default}, or a few GB sized below the driver memory) and bring less data to the driver: aggregate or limit in Spark, write the result to a table, or iterate with toLocalIterator().";
const CFG017_UNLIMITED: Msg = Msg::new(
    "CFG017",
    "unlimited",
    "{key}={value} removes the driver's result limit (default {default}): an oversized collect(), toPandas() or broadcast then crashes the driver with an out-of-memory error, losing the session while the cluster sits idle, instead of failing that one job cleanly.",
)
.help(CFG017_HELP)
.setting(M::DriverMaxResultSize);
const CFG017_HUGE: Msg = Msg::new(
    "CFG017",
    "huge",
    "{key} raised to {size} (default {default}): results this large are serialised and held on the driver, which usually runs out of memory or stalls in garbage collection before the limit is reached.",
)
.help(CFG017_HELP)
.setting(M::DriverMaxResultSize);

fn driver_result_limit_removed(s: &Setting) -> Option<Finding> {
    let n = s.value.number()?;
    Some(if n <= 0 {
        finding!(CFG017_UNLIMITED, value = s.text).with_severity(Severity::Warning)
    } else if n < DRIVER_RESULT_HUGE.n {
        return None;
    } else {
        finding!(CFG017_HUGE, size = s.shown).with_severity(Severity::Info)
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
    if !s.value.is_false() {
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
    if !s.value.is_false() {
        return None;
    }
    Some(if s.owner == Owner::DeltaTable {
        finding!(CFG019_TABLE)
    } else {
        finding!(CFG019)
    })
}

// ------------------------------------------------------------------ CFG020

/// CFG020 verdict for a `dataSkippingNumIndexedCols` value: `Some(true)` = 0 (no
/// statistics, warning), `Some(false)` = -1 (statistics on every column, info).
fn stats_cols_verdict(v: &Value) -> Option<bool> {
    match v.number()? {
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

/// A non-empty `dataSkippingStatsColumns` next to a `dataSkippingNumIndexedCols`
/// (the same statement, or the session default in force at the write: Delta copies
/// both onto every new table) takes precedence over it (Delta collects statistics on
/// exactly the listed columns), so the count is not judged then.
fn file_statistics_disabled(s: &Setting) -> Option<Finding> {
    let table = s.owner == Owner::DeltaTable;
    if s.meaning == M::DataSkippingStatsColumns {
        // An empty column list = statistics on no column (Delta parses '' as an
        // empty list, valid).
        return s.value.text()?.trim().is_empty().then(|| {
            stats_finding(
                if table {
                    "Table property delta.dataSkippingStatsColumns = ''"
                } else {
                    "spark.databricks.delta.properties.defaults.dataSkippingStatsColumns (the default for every new Delta table of this session) = ''"
                },
                true,
            )
        });
    }
    let listed = s
        .sibling(M::DataSkippingStatsColumns)
        .is_some_and(|l| l.value.text().is_some_and(|t| !t.trim().is_empty()));
    if listed {
        return None;
    }
    let none = stats_cols_verdict(s.value)?;
    Some(num_indexed_finding(
        if table {
            "Table property delta.dataSkippingNumIndexedCols"
        } else {
            "spark.databricks.delta.properties.defaults.dataSkippingNumIndexedCols (the default for every new Delta table of this session)"
        },
        none,
    ))
}

// ------------------------------------------------------------------ CFG021

/// The short names (last dotted segment) of the optimizer rules an `excludedRules`
/// list names; empty for an empty / blank list.
fn excluded_rule_names(v: &Value) -> Vec<&str> {
    v.items()
        .iter()
        .map(|r| r.rsplit('.').next().unwrap_or(r))
        .collect()
}

/// Rules the main optimizer never excludes (Spark's `Optimizer.nonExcludableRules`, the
/// names common to Spark 3.3 through 4.x): it logs a warning and keeps them.
const NON_EXCLUDABLE_RULES: &[&str] = &[
    "RewriteDistinctAggregates",
    "ReplaceDeduplicateWithAggregate",
    "ReplaceIntersectWithSemiJoin",
    "ReplaceExceptWithFilter",
    "ReplaceExceptWithAntiJoin",
    "RewriteExceptAll",
    "RewriteIntersectAll",
    "ReplaceDistinctWithAggregate",
    "PullupCorrelatedPredicates",
    "RewriteCorrelatedScalarSubquery",
    "RewritePredicateSubquery",
    "NormalizeFloatingNumbers",
    "ReplaceUpdateFieldsExpression",
    "RewriteLateralSubquery",
];

/// Does Spark actually exclude the rule an `excludedRules` item names? It compares each
/// item with the rule's full class name (`Rule.ruleName`), so a short name (no package)
/// matches nothing; the main optimizer also keeps its non-excludable rules.
fn rule_excludable(item: &str, adaptive: bool) -> bool {
    let Some((package, name)) = item.rsplit_once('.') else {
        return false;
    };
    adaptive
        || package != "org.apache.spark.sql.catalyst.optimizer"
        || !NON_EXCLUDABLE_RULES.contains(&name)
}

const CFG021: Msg = Msg::new(
    "CFG021",
    "rules-excluded",
    "{key} turns off Catalyst optimizer rules ({rules}) for {scope} of this session: lost optimizations such as filter pushdown, column pruning or join reordering make queries read and shuffle more. Unknown rule names are silently ignored, so a name copied from another Spark version does nothing.",
)
.help("Remove it once the optimizer issue it worked around is fixed; otherwise scope it (set it back right after the affected query) and say why in a comment or noqa.");
const CFG021_IGNORED: Msg = Msg::new(
    "CFG021",
    "rules-not-excluded",
    "{key} names only rules Spark does not exclude ({rules}): it matches full class names such as org.apache.spark.sql.catalyst.optimizer.ColumnPruning and always keeps the rules a query needs to run correctly, so this setting changes nothing.",
)
.help("Remove it. If a rule really must be off, give its full class name and set it back right after the affected query.");

/// `A, B, C and N more`.
fn rule_list(names: &[&str]) -> String {
    if names.len() > 3 {
        format!("{} and {} more", names[..3].join(", "), names.len() - 3)
    } else {
        names.join(", ")
    }
}

fn optimizer_rules_excluded(s: &Setting) -> Option<Finding> {
    let items = s.value.items();
    if items.is_empty() {
        return None;
    }
    let key = s.key;
    let adaptive = s.meaning == M::AqeOptimizerExcludedRules;
    let short = |r: &String| r.rsplit('.').next().unwrap_or(r).to_string();
    let excluded: Vec<String> = items
        .iter()
        .filter(|r| rule_excludable(r, adaptive))
        .map(short)
        .collect();
    if excluded.is_empty() {
        let rules = rule_list(&excluded_rule_names(s.value));
        return Some(finding!(CFG021_IGNORED, key, rules).info());
    }
    let scope = if adaptive {
        "every adaptive re-optimisation"
    } else {
        "every query"
    };
    let rules = rule_list(&excluded.iter().map(String::as_str).collect::<Vec<_>>());
    Some(finding!(CFG021, key, rules, scope).info())
}

// ------------------------------------------------------------------ CFG022

/// Below this a fixed Delta target file size is reported (Databricks autotunes
/// 256 MB - 1 GB by table size; its own MERGE-heavy tuning goes no lower than ~16 MB).
const TARGET_FILE_SIZE_MIN: Limit = Limit::bytes(16 << 20);
const SHOWS_MIN_SIZE: &[(&str, Shown)] = &[("min_size", Shown::Limit(TARGET_FILE_SIZE_MIN))];

const TARGET_FILE_SIZE_HELP: &str = "Remove it and let Databricks autotune file sizes; for a MERGE-heavy table set delta.tuneFileSizesForRewrites = true instead of a fixed small size.";
const CFG022: Msg = Msg::new(
    "CFG022",
    "session-default",
    "{key} = {size} gives every new Delta table of this session a fixed target file size below {min_size}: OPTIMIZE, auto compaction and optimized writes then aim for files that small instead of autotuning (256 MB to 1 GB by table size), so every read opens many more files and the Delta log grows with every write.",
)
.help(TARGET_FILE_SIZE_HELP)
.shows(SHOWS_MIN_SIZE);
const CFG022_TABLE: Msg = Msg::new(
    "CFG022",
    "table-property",
    "Table property delta.targetFileSize = {size} is below {min_size}: OPTIMIZE, auto compaction and optimized writes then aim for files that small instead of autotuning (256 MB to 1 GB by table size), so every read opens many more files and the Delta log grows with every write.",
)
.help(TARGET_FILE_SIZE_HELP)
.shows(SHOWS_MIN_SIZE);

const CFG022_COMPACTION: Msg = Msg::new(
    "CFG022",
    "compaction",
    "{key} = {size} makes Delta compaction write files below {min_size} (default {default}): OPTIMIZE or auto compaction then rewrites small files into other small files, so reads still open many files and every compaction run rewrites data for little gain.",
)
.help("Remove it and keep the default target size; to tune file sizes per table use the delta.targetFileSize table property ({min_size} or more) or delta.tuneFileSizesForRewrites = true.")
.shows(SHOWS_MIN_SIZE);

/// A fixed target size below the threshold.
fn small_target_size(v: &Value) -> bool {
    v.number()
        .is_some_and(|n| (1..TARGET_FILE_SIZE_MIN.n).contains(&n))
}

fn file_size_small(s: &Setting) -> Option<Finding> {
    small_target_size(s.value).then(|| {
        if s.meaning == M::CompactionFileSize {
            // Each compaction key has its own default (its catalogue row).
            let default = s.default_shown().unwrap_or_default();
            finding!(CFG022_COMPACTION, key = s.key, size = s.shown, default)
        } else if s.owner == Owner::DeltaTable {
            finding!(CFG022_TABLE, size = s.shown)
        } else {
            finding!(CFG022, key = s.key, size = s.shown)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{Conf, Finding, Owner, Setting, Severity, Siblings, Via};
    use crate::config::LinterSettings;
    use crate::diagnostic::Later;
    use crate::rules::table_properties::TableProperty;
    use sparklint_source::spark_settings::Kind;

    /// The [`Conf`] row of `code` from the rule table.
    fn row(code: &str) -> &'static Conf {
        crate::rules::table()
            .find(|r| r.code == code)
            .and_then(|r| r.conf)
            .unwrap_or_else(|| panic!("{code} has no Conf row"))
    }

    /// `code`'s verdict on `key = value` written via `via` (key matched like the
    /// engine does: case-insensitively, shown with the row's casing; a value the key's
    /// kind rejects reaches no verdict). A Delta table property (`delta.*`) is judged
    /// as a statement that sets only it.
    fn verdict_via(code: &str, key: &str, text: &str, via: Via) -> Option<Finding> {
        let row = row(code);
        let known = sparklint_source::spark_settings::lookup(key)
            .unwrap_or_else(|| panic!("{key} is not in the settings catalogue"));
        let meaning = known.meaning().expect("a watched key has a meaning");
        assert!(row.watches(meaning), "{code} does not watch {key}");
        if known.owner() == Owner::DeltaTable {
            return statement(code, &[(key, text)]);
        }
        let settings = LinterSettings::default();
        let value = known.parse(text)?;
        (row.verdict)(&Setting {
            key: known.name,
            meaning,
            owner: known.owner(),
            row: known.row,
            value: &value,
            shown: &value.shown(),
            text,
            via: Some(via),
            settings: &settings,
            siblings: Siblings::None,
        })
    }

    /// `code`'s finding on one statement setting the table properties `props` (in
    /// written order), as the engine judges it.
    fn statement(code: &str, props: &[(&str, &str)]) -> Option<Finding> {
        let row = row(code);
        let props: Vec<TableProperty> = props
            .iter()
            .map(|(k, v)| TableProperty::new(k, v.to_string()))
            .collect();
        super::judge_statement(row, &props, &LinterSettings::default())
    }

    fn verdict(code: &str, key: &str, value: &str) -> Option<Finding> {
        verdict_via(code, key, value, Via::RuntimeConf)
    }

    /// None = not flagged; Some(None) = flagged at the rule's default severity.
    fn sev(code: &str, key: &str, value: &str) -> Option<Option<Severity>> {
        verdict(code, key, value).map(|f| f.severity)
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
        }
    }

    #[test]
    fn table_property_meanings_match_the_catalogue() {
        use sparklint_source::spark_settings::ROWS;
        let mut rows: Vec<_> = ROWS
            .iter()
            .filter(|r| r.owner == Owner::DeltaTable)
            .filter_map(|r| r.meaning)
            .collect();
        rows.dedup();
        assert_eq!(rows, super::TABLE_PROPERTY_MEANINGS);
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
                        let note = if d.later == Later::Kept { "" } else { "+" };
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
                verdict("CFG022", "delta.targetFileSize", v).is_some(),
                flagged,
                "property {v:?}"
            );
        }
        let f = verdict("CFG022", key, "8388608").unwrap();
        assert!(f.message.contains("= 8 MB"), "{}", f.message);
        assert_eq!(f.severity, None);
        for (k, v, flagged) in [
            (
                "spark.databricks.delta.optimize.maxFileSize",
                "8388608",
                true,
            ),
            (
                "spark.databricks.delta.autoCompact.maxFileSize",
                "1048576",
                true,
            ),
            ("spark.databricks.delta.optimize.maxFileSize", "8mb", false),
            (
                "spark.databricks.delta.optimize.maxFileSize",
                "16777216",
                false,
            ),
            ("spark.databricks.delta.optimize.maxFileSize", "0", false),
            (
                "spark.databricks.delta.autoCompact.maxFileSize",
                "-1",
                false,
            ),
        ] {
            assert_eq!(verdict("CFG022", k, v).is_some(), flagged, "{k} {v:?}");
        }
        let f = verdict(
            "CFG022",
            "spark.databricks.delta.autoCompact.maxFileSize",
            "1048576",
        )
        .unwrap();
        assert!(
            f.message.contains("= 1 MB") && f.message.contains("default 128 MB"),
            "{}",
            f.message
        );
        let f = verdict("CFG022", "DELTA.TARGETFILESIZE", "1mb").unwrap();
        assert!(
            f.message
                .starts_with("Table property delta.targetFileSize = 1 MB")
        );
    }

    #[test]
    fn excluded_rule_lists() {
        let names = |v: &str| {
            super::excluded_rule_names(&Kind::List.parse(v).unwrap())
                .into_iter()
                .map(str::to_string)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            names(
                "org.apache.spark.sql.catalyst.optimizer.PushDownPredicates, org.apache.spark.sql.catalyst.optimizer.ColumnPruning"
            ),
            vec!["PushDownPredicates", "ColumnPruning"]
        );
        assert_eq!(names("ConstantFolding"), vec!["ConstantFolding"]);
        assert_eq!(names("'org.a.B', ,"), vec!["B"]);
        assert!(names("").is_empty());
        assert!(names("  ").is_empty());
        assert!(names(" , ,").is_empty());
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
    fn excluded_rules_spark_ignores() {
        let main = "spark.sql.optimizer.excludedRules";
        let aqe = "spark.sql.adaptive.optimizer.excludedRules";
        let msg = |key: &str, v: &str| verdict("CFG021", key, v).unwrap().message;
        let opt = "org.apache.spark.sql.catalyst.optimizer.";
        // Short names match no rule; non-excludable rules are kept by the main optimizer.
        assert!(
            msg(main, "ConstantFolding")
                .contains("only rules Spark does not exclude (ConstantFolding)")
        );
        assert!(msg(main, &format!("{opt}RewritePredicateSubquery")).contains("does not exclude"));
        assert!(
            msg(
                main,
                &format!("ColumnPruning, {opt}NormalizeFloatingNumbers")
            )
            .contains("(ColumnPruning, NormalizeFloatingNumbers)")
        );
        // The adaptive optimizer has no non-excludable list; another package is not checked.
        assert!(msg(aqe, &format!("{opt}RewritePredicateSubquery")).contains("turns off"));
        assert!(msg(main, "com.example.RewritePredicateSubquery").contains("turns off"));
        // Mixed: only the rules really excluded are named.
        let m = msg(
            main,
            &format!("ConstantFolding, {opt}PushDownPredicates, {opt}RewriteExceptAll"),
        );
        assert!(m.contains("(PushDownPredicates) for every query"), "{m}");
        let m = msg(main, "A,B,C,D,E");
        assert!(m.contains("(A, B, C and 2 more)"), "{m}");
    }

    #[test]
    fn tblproperties_compaction_off() {
        let names = |props: &[(&str, &str)]| {
            statement("CFG009", props).map(|f| {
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
        assert!(verdict("CFG019", "delta.enableDeletionVectors", "false").is_some());
        assert!(verdict("CFG019", "delta.enableDeletionVectors", "true").is_none());
        let f = statement(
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
        let f = verdict("CFG020", "delta.dataskippingnumindexedcols", "-1").unwrap();
        assert_eq!(f.severity, Some(Severity::Info));
        assert!(verdict("CFG020", "delta.dataSkippingStatsColumns", "a,b").is_none());
        // A non-empty column list in the same statement beats the count.
        assert!(
            statement(
                "CFG020",
                &[
                    ("delta.dataSkippingStatsColumns", "a,b"),
                    ("delta.dataSkippingNumIndexedCols", "0"),
                ],
            )
            .is_none()
        );
    }

    #[test]
    fn stats_cols_bands() {
        let v = |s: &str| {
            Kind::Int
                .parse(s)
                .and_then(|v| super::stats_cols_verdict(&v))
        };
        assert_eq!(v("0"), Some(true));
        assert_eq!(v(" 0 "), Some(true));
        assert_eq!(v("-1"), Some(false));
        assert_eq!(v("32"), None);
        assert_eq!(v("-2"), None);
        assert_eq!(v("none"), None);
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
            "spark.sql.broadcastTimeout=-1 (default 5 min): a negative value means a broadcast never times out, so an oversized or stuck broadcast holds the whole cluster until someone kills the job."
        );
        assert_eq!(
            msg("CFG017", "spark.driver.maxResultSize", "64g", Via::Builder),
            "spark.driver.maxResultSize raised to 64 GB (default 1 GB): results this large are serialised and held on the driver, which usually runs out of memory or stalls in garbage collection before the limit is reached."
        );
    }

    /// A help text that states several defaults in prose agrees with the catalogue.
    #[test]
    fn stated_defaults_match_the_catalogue() {
        use sparklint_source::spark_settings::default_shown;
        let scan = default_shown(super::M::MaxPartitionBytes).unwrap();
        let advisory = default_shown(super::M::AdvisoryPartitionSize).unwrap();
        let help = super::CFG012_HIGH.help_template().unwrap();
        assert!(
            help.contains(&format!("({scan} scan / {advisory} advisory)")),
            "{help}"
        );
    }

    /// Every message that shows a default gets it from the catalogue: a message bound
    /// to a setting needs that setting's default, and a message whose verdict passes
    /// the judged key's own default (listed here) needs one on every row of the
    /// meanings it reports.
    #[test]
    fn every_shown_default_is_declared() {
        use super::M;
        use sparklint_source::spark_settings::{ROWS, default_of};
        let passed: &[(&str, &[M])] = &[
            (
                "CFG012/too-big",
                &[M::MaxPartitionBytes, M::AdvisoryPartitionSize],
            ),
            (
                "CFG012/too-small",
                &[M::MaxPartitionBytes, M::AdvisoryPartitionSize],
            ),
            ("CFG022/compaction", &[M::CompactionFileSize]),
        ];
        for r in crate::rules::table() {
            for m in r.msgs {
                let shows_default = |t: Option<String>| t.is_some_and(|t| t.contains("{default}"));
                if let Some(meaning) = m.setting {
                    if m.text.contains("{default}")
                        || m.help.is_some_and(|h| h.contains("{default}"))
                    {
                        assert!(default_of(meaning).is_some(), "{}/{}", m.code, m.id);
                    }
                    continue;
                }
                if !(shows_default(Some(m.template())) || shows_default(m.help_template())) {
                    continue;
                }
                let id = format!("{}/{}", m.code, m.id);
                let Some((_, meanings)) = passed.iter().find(|(p, _)| *p == id) else {
                    panic!("{id} shows a {{default}} its verdict passes: list it here");
                };
                for row in ROWS
                    .iter()
                    .filter(|r| r.meaning.is_some_and(|x| meanings.contains(&x)))
                {
                    assert!(
                        row.default_value().is_some(),
                        "{id}: {} declares no default",
                        row.name
                    );
                }
            }
        }
    }

    /// The named limits a message states match the ones the verdict compares with,
    /// at the boundary.
    #[test]
    fn limit_boundaries() {
        let small = |t: &str| verdict("CFG022", "spark.databricks.delta.optimize.maxFileSize", t);
        assert!(small("16777215").is_some());
        assert!(small("16777216").is_none());
        let m = small("1048576").unwrap().message;
        assert!(m.contains("below 16 MB (default 1 GB)"), "{m}");
        let m = verdict(
            "CFG022",
            "spark.databricks.delta.autoCompact.maxFileSize",
            "1048576",
        )
        .unwrap()
        .message;
        assert!(
            m.contains("= 1 MB makes") && m.contains("(default 128 MB)"),
            "{m}"
        );
        let hard = |t: &str| sev("CFG007", "spark.sql.autoBroadcastJoinThreshold", t);
        assert_eq!(hard("8g"), Some(Some(Severity::Error)));
        assert_eq!(hard("8191m"), Some(None));
        assert_eq!(
            sev("CFG017", "spark.driver.maxResultSize", "16g"),
            Some(Some(Severity::Info))
        );
        assert_eq!(sev("CFG017", "spark.driver.maxResultSize", "16383m"), None);
        let part = |t: &str| sev("CFG012", "spark.sql.files.maxPartitionBytes", t);
        assert_eq!(part("8m"), None);
        assert_eq!(part("8191k"), Some(Some(Severity::Info)));
        assert_eq!(part("1g"), None);
        assert_eq!(part("1025m"), Some(None));
    }
}
