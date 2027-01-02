//! What a reader/writer call ends up configured with, for the rules: format, options,
//! schema, target [`Address`], write mode and layout, and whether that picture is
//! complete.
//!
//! The chain itself is read ONCE, by [`sparklint_semantic::reader::Chain`] (format,
//! options, schema, target expression, completeness; spellings and the format table
//! live there). [`IoSettings`] is the rules' adapter over it: it derefs to the chain and
//! adds the rule-facing questions — which data ([`IoSettings::address`]), how a write
//! lands ([`IoSettings::write_mode`]), the declared layout ([`IoSettings::layout`]).
//!
//! The target is answered as an [`Address`] ([`IoSettings::address`]): its kind
//! (table, paths, JDBC table, topic, nothing in view), the expression as written, the
//! text it resolves to and one normalised key. Rules never classify or normalise a
//! target themselves; shapes outside a reader/writer chain (`DeltaTable.forName` /
//! `forPath`, SQL relations and write targets, a pipeline `read_stream(name)`) build
//! their address with [`Address::delta`] / [`Address::sql`] / [`Address::table`].
//!
//! Every IO rule asks this module instead of walking the
//! `.format().option().options()` chain itself; rules that need to know an option is
//! *absent* must check [`Chain::complete`].
//!
//! A setting that comes in a pair — a per-call option and a session setting
//! (`checkpointLocation` / `spark.sql.streaming.checkpointLocation`,
//! `partitionOverwriteMode` / `spark.sql.sources.partitionOverwriteMode`; the settings
//! catalogue's `Row::options` names the pair) — is asked ONCE, with
//! [`IoSettings::effective`]: the call's own option, else the session value in force at
//! the call (the settings timeline), else Spark's default, or unknown when the chain is
//! not fully visible. Callers never merge option and session themselves.

use std::ops::Deref;

use ruff_python_ast::Expr;
use ruff_text_size::Ranged;
use sparklint_semantic::call_run::{RunKind, run_of_ty};
use sparklint_semantic::reader::Chain;
use sparklint_semantic::{Const, Hops, SemanticModel, SparkCall, SqlText, Ty, call_arg};

use super::helpers::method_call;
use super::settings::{InForce, in_force};
use crate::checker::Checker;
use sparklint_semantic::columns::{column_args, column_name};
use sparklint_source::spark_settings::{self as catalogue, Meaning, Value};

/// The settings of one reader/writer terminal call: the semantic chain reading plus
/// the rule-facing questions.
pub struct IoSettings<'e> {
    chain: Chain<'e>,
    /// [`Self::layout`], read once the chain is gathered.
    layout: Layout,
}

impl<'e> Deref for IoSettings<'e> {
    type Target = Chain<'e>;

    fn deref(&self) -> &Chain<'e> {
        &self.chain
    }
}

/// Where the value of a paired setting a reader / writer call runs with comes from
/// ([`IoSettings::effective`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Effective {
    /// The call sets its own option (it wins over the session): its value read as the
    /// setting's kind, `None` when not a constant the kind accepts. `session` = the
    /// session part it overrides, for a caller that falls back to it on an unreadable
    /// option.
    Option {
        value: Option<Value>,
        session: InForce,
    },
    /// No option on the call: the session setting in force at the call (its value as
    /// in [`InForce::Set`]).
    Session(Option<Value>),
    /// Neither: Spark's default applies.
    Default,
    /// The chain is not fully visible and shows no option: an unseen one may set it.
    /// `session` = the session part, for a caller that assumes no hidden option.
    Unknown { session: InForce },
}

impl Effective {
    /// The call's own option value, when it sets one the setting's kind accepts.
    pub(crate) fn own(&self) -> Option<&Value> {
        match self {
            Effective::Option { value, .. } => value.as_ref(),
            _ => None,
        }
    }
}

/// How a batch write lands (Spark's `SaveMode`, plus what the linter cannot tell).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaveMode {
    Append,
    Overwrite,
    ErrorIfExists,
    Ignore,
    Unknown,
}

impl SaveMode {
    /// A mode argument (`"append"`, `"error"`, any case, a name bound to one).
    fn of(model: &SemanticModel, e: &Expr) -> SaveMode {
        match model.const_str(e).map(str::to_ascii_lowercase).as_deref() {
            Some("append") => SaveMode::Append,
            Some("overwrite") => SaveMode::Overwrite,
            Some("error" | "errorifexists" | "default") => SaveMode::ErrorIfExists,
            Some("ignore") => SaveMode::Ignore,
            _ => SaveMode::Unknown,
        }
    }
}

/// Writer calls that declare the output layout.
const LAYOUT_CALLS: &[&str] = &[
    "partitionBy",
    "partitionedBy",
    "bucketBy",
    "sortBy",
    "clusterBy",
];

/// A writer's declared layout.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Layout {
    /// Column names given to `partitionBy` / `partitionedBy` (`"x"`, `F.col("x")`, a
    /// list, tuple or starred list of them).
    pub partition_by: Vec<String>,
    /// The layout calls (`partitionBy`, `partitionedBy`, `bucketBy`, `sortBy`,
    /// `clusterBy`), closest to the terminal first.
    pub steps: Vec<&'static str>,
}

impl Layout {
    /// The first of `methods` among the layout calls (closest to the terminal).
    pub fn step(&self, methods: &[&str]) -> Option<&'static str> {
        self.steps.iter().find(|s| methods.contains(s)).copied()
    }

    /// The writer declares a clustering or bucketing layout (`clusterBy`, `bucketBy`).
    pub fn clustered(&self) -> bool {
        self.step(&["clusterBy", "bucketBy"]).is_some()
    }
}

/// Options that name a message-bus topic (Kafka `subscribe` / `subscribePattern` /
/// `assign`, a writer's `topic`, Event Hubs `eventhubs.name`), first match wins.
const TOPIC_OPTIONS: &[&str] = &[
    "subscribe",
    "subscribepattern",
    "assign",
    "topic",
    "eventhubs.name",
];

/// What kind of data a read or write addresses ([`Address::kind`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AddressKind {
    /// A catalog table: `spark.table(t)`, `read.table(t)`, `readStream.table(t)`,
    /// `saveAsTable(t)`, `insertInto(t)`, `writeTo(t)`, `toTable(t)`,
    /// `DeltaTable.forName(spark, t)`, `mergeInto(t, ..)`, a SQL relation or SQL write
    /// target without a `/`.
    Table,
    /// File paths: `load(p)`, `csv([a, b])`, the `path` option, `DeltaTable.forPath`,
    /// a SQL `` delta.`/p` `` relation.
    Paths,
    /// A JDBC table: `jdbc(url, t)`, `format("jdbc")` with the `dbtable` option.
    JdbcTable,
    /// A message-bus topic named by an option (`subscribe`, `subscribePattern`,
    /// `assign`, `topic`, `eventhubs.name`) when no path or table is given.
    Topic,
    /// Nothing addressed in view (another reader, no target given).
    Other,
}

impl AddressKind {
    /// The one normalised key of an address text of this kind: tables (catalog and
    /// JDBC) trimmed, unquoted (backticks removed) and lower-cased; paths, topics and
    /// others trimmed with a trailing `/` removed. `None` for an empty text (a dynamic
    /// one has no text: [`SemanticModel::exact_text`], [`SqlText::names_hole`]).
    pub fn key(self, text: &str) -> Option<String> {
        let n = text.trim();
        if n.is_empty() {
            return None;
        }
        Some(match self {
            AddressKind::Table | AddressKind::JdbcTable => n.replace('`', "").to_ascii_lowercase(),
            _ => n.trim_end_matches('/').to_string(),
        })
    }
}

/// What one partition of the frame becomes at a write's sink
/// ([`IoSettings::partitions_control`]): the format table's answer.
pub use sparklint_semantic::reader::Lands as PartitionsControl;

/// Which data a read or write touches: the one answer every rule asking "which table /
/// path / topic is this?" shares (ask [`IoSettings::address`], or
/// [`Address::table`] / [`Address::delta`] / [`Address::sql`] for the shapes that
/// are no reader/writer chain).
#[derive(Debug, Clone)]
pub struct Address<'e> {
    pub kind: AddressKind,
    /// The expression naming it, as written (the terminal's target argument, the
    /// `writeTo(..)` table, the `path` / `dbtable` / topic option value). `None` for
    /// an address read from SQL text or when nothing is given.
    pub expr: Option<&'e Expr>,
    /// [`AddressKind::Topic`]: the option naming it (`subscribe` …, lower-case).
    pub option: Option<&'static str>,
    /// Its exact text ([`SemanticModel::exact_text`]: a literal, `+` of texts, an
    /// f-string whose every hole is a constant, a name every binding of which agrees),
    /// as written; `None` when any part is unknown (a parameter in an f-string).
    pub text: Option<String>,
}

impl<'e> Address<'e> {
    /// Nothing addressed.
    pub fn other() -> Self {
        Address {
            kind: AddressKind::Other,
            expr: None,
            option: None,
            text: None,
        }
    }

    fn of_expr(model: &SemanticModel, kind: AddressKind, e: Option<&'e Expr>) -> Self {
        Address {
            kind,
            expr: e,
            option: None,
            text: e.and_then(|e| model.exact_text(e)),
        }
    }

    /// A catalog table named by `e` (`spark.table(e)`, `mergeInto(e, ..)`,
    /// `dlt.read_stream(e)`).
    pub fn table(model: &SemanticModel, e: Option<&'e Expr>) -> Self {
        Self::of_expr(model, AddressKind::Table, e)
    }

    /// A relation or write target read from SQL text (lower-cased, unquoted): a path
    /// when it holds a `/` (`` delta.`/mnt/x` ``), else a table. A name with an
    /// f-string hole ([`SqlText::names_hole`]) has no text.
    pub fn sql(text: &str) -> Address<'static> {
        Address {
            kind: if text.contains('/') {
                AddressKind::Paths
            } else {
                AddressKind::Table
            },
            expr: None,
            option: None,
            text: (!SqlText::names_hole(text)).then(|| text.to_string()),
        }
    }

    /// The table of a `DeltaTable` value: `DeltaTable.forName(spark, t)` (a table) /
    /// `forPath(spark, p)` (a path), followed through names; else nothing in view.
    pub fn delta(model: &SemanticModel<'e>, e: &'e Expr) -> Self {
        let cur = model.value_of(e, Hops::DEFAULT);
        match method_call(cur) {
            Some((c, _, "forName")) => {
                Self::of_expr(model, AddressKind::Table, call_arg(c, 1, "tableOrViewName"))
            }
            Some((c, _, "forPath")) => {
                Self::of_expr(model, AddressKind::Paths, call_arg(c, 1, "path"))
            }
            _ => Self::other(),
        }
    }

    /// The one normalised key ([`AddressKind::key`] of [`Self::text`]; a topic as
    /// `option=topic`). `None` when the text is unknown.
    pub fn key(&self) -> Option<String> {
        let k = self.kind.key(self.text.as_deref()?)?;
        Some(match (self.kind, self.option) {
            (AddressKind::Topic, Some(o)) => format!("{o}={k}"),
            _ => k,
        })
    }

    /// [`AddressKind::Paths`]: each path expression (the elements of a list or tuple
    /// of paths, else the one expression). Empty for other kinds.
    pub fn paths(&self) -> Vec<&'e Expr> {
        match (self.kind, self.expr) {
            (AddressKind::Paths, Some(Expr::List(l))) => l.elts.iter().collect(),
            (AddressKind::Paths, Some(Expr::Tuple(t))) => t.elts.iter().collect(),
            (AddressKind::Paths, Some(e)) => vec![e],
            _ => Vec::new(),
        }
    }
}

impl<'e> IoSettings<'e> {
    /// Settings of a reader/writer call (`sc` on a `DataFrameReader`,
    /// `DataStreamReader`, `DataFrameWriter(V2)` or `DataStreamWriter`).
    pub fn of(ch: &Checker<'e>, sc: &SparkCall<'e>) -> Option<Self> {
        let chain = Chain::read(ch.model, sc)?;
        let layout = read_layout(ch.model, &chain);
        Some(IoSettings { chain, layout })
    }

    /// A DataFrame write action (`df.write…save()`, `df.writeTo(t).append()`) whose
    /// writer chain leads back to its DataFrame.
    pub fn write(ch: &Checker<'e>, expr: &'e Expr) -> Option<Self> {
        let sc = ch.model.spark_call(expr)?;
        let rt = sc.class();
        if run_of_ty(rt, sc.method).map(|r| r.kind) != Some(RunKind::Write)
            || !matches!(rt, Ty::DataFrameWriter | Ty::DataFrameWriterV2)
        {
            return None;
        }
        Self::of(ch, &sc).filter(|s| s.df.is_some())
    }

    /// The value the call runs with for the setting `meaning` ([`Effective`]): the
    /// call's own option (any of the catalogue row's `options` written on the chain,
    /// also on a chain that is not fully visible), else — when the chain is fully
    /// visible or the setting has no per-call option — the session value in force at
    /// the call (the settings timeline), else Spark's default; a chain not fully
    /// visible without the option is [`Effective::Unknown`].
    pub(crate) fn effective(&self, ch: &Checker, meaning: Meaning) -> Effective {
        let row = catalogue::row_of(meaning);
        let options = row.map_or(&[][..], |r| r.options);
        let session = in_force(ch, meaning, self.call.range());
        if let Some(key) = options
            .iter()
            .map(|o| o.to_ascii_lowercase())
            .find(|k| self.has(k))
        {
            let value = self
                .text(&key)
                .and_then(|t| row.and_then(|r| r.kind.parse(&t)));
            return Effective::Option { value, session };
        }
        if !options.is_empty() && !self.complete() {
            return Effective::Unknown { session };
        }
        match session {
            InForce::Set(v) => Effective::Session(v),
            InForce::Default => Effective::Default,
        }
    }

    /// Which data the call reads or writes ([`Address`]): a catalog table for
    /// `table` / `saveAsTable` / `insertInto` / `toTable` / `writeTo(..)`, a JDBC table
    /// for `jdbc(..)` or a `jdbc` format, else the paths given, else a topic option,
    /// else nothing. The expression is [`Chain::target`]: the terminal's target
    /// argument, the `writeTo(..)` table, the `path` option, or for a `jdbc` format the
    /// `dbtable` option (`format("jdbc").option("dbtable", t)...save()` / `load()`).
    pub fn address(&self) -> Address<'e> {
        let model = self.model();
        let target = self.target();
        let kind = if self.v2
            || matches!(
                self.method,
                "saveAsTable" | "insertInto" | "toTable" | "table"
            ) {
            AddressKind::Table
        } else if self.jdbc() {
            AddressKind::JdbcTable
        } else if target.is_some() {
            AddressKind::Paths
        } else if let Some((option, v)) = self.topic() {
            return Address {
                kind: AddressKind::Topic,
                expr: Some(v),
                option: Some(option),
                text: model.exact_text(v),
            };
        } else {
            AddressKind::Other
        };
        Address::of_expr(model, kind, target)
    }

    /// The call goes through JDBC: the `jdbc(..)` terminal or a `jdbc` format.
    fn jdbc(&self) -> bool {
        self.method == "jdbc" || self.format() == Some("jdbc")
    }

    /// What the partition count of the written frame controls at this sink
    /// ([`PartitionsControl`]): the final format's row in the format table (`jdbc` =
    /// connections, also for a table written through it; `kafka` = producers;
    /// `console` / `memory` / `noop` = nothing; file formats = files). A format without
    /// a row, or none known: connections for the `jdbc(..)` terminal, producers for a
    /// topic option, else files.
    pub fn partitions_control(&self) -> PartitionsControl {
        if let Some(lands) = self.lands() {
            return lands;
        }
        if self.method == "jdbc" {
            return PartitionsControl::Connections;
        }
        match self.address().kind {
            AddressKind::Topic => PartitionsControl::Producers,
            AddressKind::JdbcTable => PartitionsControl::Connections,
            AddressKind::Table | AddressKind::Paths | AddressKind::Other => {
                PartitionsControl::Files
            }
        }
    }

    /// The first topic option set ([`TOPIC_OPTIONS`]) and its value.
    fn topic(&self) -> Option<(&'static str, &'e Expr)> {
        TOPIC_OPTIONS
            .iter()
            .find_map(|k| self.option(k).map(|v| (*k, v)))
    }

    /// How the write lands ([`SaveMode`]): a `writeTo(..)` chain by its terminal
    /// (`append` / `overwrite` / `overwritePartitions` / `createOrReplace` / `replace` /
    /// `create`); `insertInto` by its `overwrite` flag when given (Python truthiness,
    /// pyspark's `if overwrite is not None`), else overwrite only for an overwrite mode
    /// (Spark appends for every other mode); other terminals by the mode
    /// ([`Chain::mode_arg`]), Spark's default `ErrorIfExists` when no mode is set and the
    /// chain is complete. `Unknown`: a mode or flag that is no constant, a mode set where
    /// the chain is not in view, a streaming writer.
    pub fn write_mode(&self) -> SaveMode {
        match self.class {
            Ty::DataFrameWriterV2 => {
                return match self.method {
                    "append" => SaveMode::Append,
                    "overwrite" | "overwritePartitions" | "createOrReplace" | "replace" => {
                        SaveMode::Overwrite
                    }
                    "create" => SaveMode::ErrorIfExists,
                    _ => SaveMode::Unknown,
                };
            }
            Ty::DataFrameWriter => {}
            _ => return SaveMode::Unknown,
        }
        let model = self.model();
        if self.method == "insertInto" {
            if let Some(flag) = model.given_arg(self.call, 1, "overwrite") {
                return match model.constant(flag).map(Const::truthy) {
                    Some(true) => SaveMode::Overwrite,
                    Some(false) => SaveMode::Append,
                    None => SaveMode::Unknown,
                };
            }
            return match self.mode_arg().map(|m| SaveMode::of(model, m)) {
                Some(SaveMode::Overwrite) => SaveMode::Overwrite,
                Some(SaveMode::Unknown) => SaveMode::Unknown,
                _ => SaveMode::Append,
            };
        }
        match self.mode_arg() {
            Some(m) => SaveMode::of(model, m),
            None if self.complete() => SaveMode::ErrorIfExists,
            None => SaveMode::Unknown,
        }
    }

    /// The writer's declared layout: `partitionBy` / `partitionedBy` columns and the
    /// layout calls (`bucketBy`, `clusterBy` …).
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// No builder call but `.mode()` between the writer and the terminal.
    pub fn bare(&self) -> bool {
        self.calls().iter().all(|(m, _)| *m == "mode")
    }

    /// Write mode text ([`Chain::mode_arg`] as a lower-cased string constant). The
    /// rules ask [`Self::write_mode`]; this is the table test's view of the text.
    #[cfg(test)]
    fn mode(&self) -> Option<String> {
        self.mode_arg()
            .and_then(|e| self.model().const_str(e))
            .map(str::to_ascii_lowercase)
    }
}

/// The writer's declared layout from the chain's layout calls.
fn read_layout(model: &SemanticModel, chain: &Chain) -> Layout {
    let steps: Vec<&'static str> = chain
        .calls()
        .iter()
        .filter_map(|(m, _)| LAYOUT_CALLS.iter().find(|l| **l == *m).copied())
        .collect();
    let partition_by = chain
        .calls()
        .iter()
        .filter(|(m, _)| *m == "partitionBy" || *m == "partitionedBy")
        .flat_map(|(_, c)| column_args(c.arguments.args.iter()).exprs)
        .filter_map(|e| column_name(model, e))
        .collect();
    Layout {
        partition_by,
        steps,
    }
}

#[cfg(test)]
mod tests {
    use super::IoSettings;
    use crate::checker::Checker;
    use crate::config::LinterSettings;
    use ruff_python_ast::{Expr, Stmt};
    use ruff_python_parser::parse_unchecked_source;
    use ruff_text_size::{Ranged, TextSize};
    use sparklint_semantic::{NoSummaries, build_model};
    use sparklint_source::SourceFile;
    use std::path::Path;

    /// What the module answers for the last statement's call.
    #[derive(Debug, PartialEq)]
    struct Answer {
        format: Option<String>,
        keys: Vec<String>,
        schema: bool,
        complete: bool,
        target: Option<String>,
        mode: Option<String>,
        df: bool,
    }

    fn answer(body: &str) -> Option<Answer> {
        with_settings(body, |ch, io| {
            let mut keys: Vec<String> = io.options().map(|(k, _)| k.to_string()).collect();
            keys.sort();
            Answer {
                format: io.format().map(str::to_string),
                keys,
                schema: io.has_schema(),
                complete: io.complete(),
                target: io.target().map(|t| ch.slice(t.range()).to_string()),
                mode: io.mode(),
                df: io.df.is_some(),
            }
        })
    }

    /// `f` of the settings of the last statement's call.
    fn with_settings<T>(body: &str, f: impl FnOnce(&Checker, &IoSettings) -> T) -> Option<T> {
        with_last(body, |ch, expr| {
            let sc = ch.model.spark_call(expr)?;
            let io = IoSettings::of(ch, &sc)?;
            Some(f(ch, &io))
        })
    }

    /// `f` of the last statement's expression.
    fn with_last<T>(body: &str, f: impl FnOnce(&Checker, &Expr) -> Option<T>) -> Option<T> {
        let src = format!(
            "from pyspark.sql import SparkSession\nfrom pyspark.sql import functions as F\nspark = SparkSession.builder.getOrCreate()\ndf = spark.table('t')\n{body}\n"
        );
        let file = SourceFile::from_text(Path::new("t.py"), src.clone());
        let settings = LinterSettings::for_selectors(&["IOD001"]).unwrap();
        let parsed = parse_unchecked_source(&file.text, file.py_source_type());
        assert!(parsed.errors().is_empty(), "{body}");
        let module = parsed.syntax();
        let opts =
            crate::semantic_options(&file, &settings, None, &sparklint_semantic::NoSummaries);
        let model = build_model(module, TextSize::of(src.as_str()), opts, &NoSummaries);
        let ch = Checker::new(&file, &model, &settings, module);
        let expr: &Expr = match module.body.last()? {
            Stmt::Assign(a) => &a.value,
            Stmt::Expr(e) => &e.value,
            _ => return None,
        };
        f(&ch, expr)
    }

    /// (settings in, answers out): format, option keys, schema, complete, target, mode.
    #[test]
    fn settings_table() {
        type Row<'a> = (
            &'a str,
            Option<&'a str>,
            &'a [&'a str],
            bool,
            bool,
            Option<&'a str>,
            Option<&'a str>,
        );
        let rows: &[Row] = &[
            // chain walk, terminal-named format, Spark precedence (last option wins)
            (
                "x = spark.read.format('json').option('inferSchema', True).csv('/p')",
                Some("csv"),
                &["inferschema", "path"],
                false,
                true,
                Some("'/p'"),
                None,
            ),
            // load(format=) beats .format(); positional format and schema
            (
                "x = spark.read.format('json').load('/p', format='CSV')",
                Some("csv"),
                &["path"],
                false,
                true,
                Some("'/p'"),
                None,
            ),
            (
                "x = spark.read.load('/p', 'csv', 'a INT')",
                Some("csv"),
                &["path"],
                true,
                true,
                Some("'/p'"),
                None,
            ),
            (
                "x = spark.read.csv('/p', 'a INT')",
                Some("csv"),
                &["path"],
                true,
                true,
                Some("'/p'"),
                None,
            ),
            (
                "x = spark.read.schema('a INT').json('/p')",
                Some("json"),
                &["path"],
                true,
                true,
                Some("'/p'"),
                None,
            ),
            // options(): keywords, inline dict, opaque dict, positional dict
            (
                "x = spark.read.options(header=True, **{'sep': ';'}).csv('/p')",
                Some("csv"),
                &["header", "path", "sep"],
                false,
                true,
                Some("'/p'"),
                None,
            ),
            (
                "o = {'maxOffsetsPerTrigger': 10}\nx = spark.readStream.format('kafka').options(**o).load()",
                Some("kafka"),
                &["maxoffsetspertrigger"],
                false,
                true,
                None,
                None,
            ),
            (
                "x = spark.read.options(**unknown_opts).csv('/p')",
                Some("csv"),
                &["path"],
                false,
                false,
                Some("'/p'"),
                None,
            ),
            (
                "o = {'a': 1}\nx = spark.read.options(o).csv('/p')",
                Some("csv"),
                &["path"],
                false,
                false,
                Some("'/p'"),
                None,
            ),
            // a dict used elsewhere may be mutated: opaque
            (
                "o = {'a': 1}\no['b'] = 2\nx = spark.read.options(**o).csv('/p')",
                Some("csv"),
                &["path"],
                false,
                false,
                Some("'/p'"),
                None,
            ),
            // option key held in a constant; a key that is no constant
            (
                "k = 'a'\nx = spark.read.option(k, 1).csv('/p')",
                Some("csv"),
                &["a", "path"],
                false,
                true,
                Some("'/p'"),
                None,
            ),
            (
                "x = spark.read.option(k(), 1).csv('/p')",
                Some("csv"),
                &["path"],
                false,
                false,
                Some("'/p'"),
                None,
            ),
            // stored builder, followed; separate configuring statement → incomplete
            (
                "r = spark.read.format('csv').option('header', True)\nx = r.load('/p')",
                Some("csv"),
                &["header", "path"],
                false,
                true,
                Some("'/p'"),
                None,
            ),
            (
                "r = spark.read.format('csv')\nr.schema('a INT')\nx = r.load('/p')",
                Some("csv"),
                &["path"],
                false,
                false,
                Some("'/p'"),
                None,
            ),
            (
                "r = spark.read\nr.option('sep', ';')\nx = r.csv('/p')",
                Some("csv"),
                &["path"],
                false,
                false,
                Some("'/p'"),
                None,
            ),
            // a name bound on several paths, each a fresh builder: what the paths
            // agree on (an option set on one path only is set, value unknown)
            (
                "if df:\n    r = spark.read.format('csv')\nelse:\n    r = spark.read.format('csv').option('header', True)\nx = r.load('/p')",
                Some("csv"),
                &["header", "path"],
                false,
                true,
                Some("'/p'"),
                None,
            ),
            (
                "r = spark.read.format('csv').schema(s) if df else spark.read.format('json')\nx = r.load('/p')",
                None,
                &["path"],
                true,
                true,
                Some("'/p'"),
                None,
            ),
            (
                "if df:\n    w = df.write.mode('append')\nelse:\n    w = df.write.mode('append').option('mergeSchema', True)\nw.saveAsTable('t')",
                None,
                &["mergeschema"],
                false,
                true,
                Some("'t'"),
                Some("append"),
            ),
            // writer paths that differ beyond options: not analysed
            (
                "if df:\n    w = df.write.mode('append')\nelse:\n    w = df.write.mode('overwrite')\nw.saveAsTable('t')",
                None,
                &[],
                false,
                false,
                Some("'t'"),
                None,
            ),
            // one path of unknown origin, a loop-carried builder, a long chain of names
            (
                "def mk():\n    return spark.read\nr = mk() if df else spark.read\nx = r.option('a', 1).csv('/p')",
                Some("csv"),
                &["a", "path"],
                false,
                false,
                Some("'/p'"),
                None,
            ),
            (
                "r = spark.read\nfor k in ks:\n    r = r.option('a', k)\nx = r.csv('/p')",
                Some("csv"),
                &["a", "path"],
                false,
                false,
                Some("'/p'"),
                None,
            ),
            (
                "r0 = spark.read.format('csv')\nr1 = r0\nr2 = r1\nr3 = r2\nr4 = r3\nr5 = r4\nx = r5.load('/p')",
                Some("csv"),
                &["path"],
                false,
                true,
                Some("'/p'"),
                None,
            ),
            // chain origin not visible (helper result, parameter) → incomplete;
            // `spark.read` / `df.writeStream` roots → complete
            (
                "def mk():\n    return spark.read.option('sep', ';')\nx = mk().csv('/p')",
                Some("csv"),
                &["path"],
                false,
                false,
                Some("'/p'"),
                None,
            ),
            (
                "from pyspark.sql.streaming import DataStreamWriter\ndef g(w: DataStreamWriter) -> DataStreamWriter:\n    return w\nx = g(df.writeStream).start('/p')",
                None,
                &["path"],
                false,
                false,
                Some("'/p'"),
                None,
            ),
            (
                "r = spark.readStream\nx = r.format('delta').load('/p')",
                Some("delta"),
                &["path"],
                false,
                true,
                Some("'/p'"),
                None,
            ),
            (
                "w = df.writeStream\nx = w.start('/p')",
                None,
                &["path"],
                false,
                true,
                Some("'/p'"),
                None,
            ),
            // jdbc arguments and properties dict become options
            (
                "x = spark.read.jdbc('u', 't', column='id', properties={'pushDownPredicate': 'false'})",
                Some("jdbc"),
                &["dbtable", "partitioncolumn", "pushdownpredicate", "url"],
                false,
                true,
                Some("'t'"),
                None,
            ),
            // `None` arguments are dropped like pyspark does (also through a name)
            (
                "n = None\nx = spark.read.jdbc('u', 't', None, predicates=n, inferSchema=None)",
                Some("jdbc"),
                &["dbtable", "url"],
                false,
                true,
                Some("'t'"),
                None,
            ),
            // streaming writer: start(path, format, ...) and **options
            (
                "x = df.writeStream.format('delta').start('/o', checkpointLocation='/c')",
                Some("delta"),
                &["checkpointlocation", "path"],
                false,
                true,
                Some("'/o'"),
                None,
            ),
            (
                "x = df.writeStream.toTable('t', 'delta')",
                Some("delta"),
                &[],
                false,
                true,
                Some("'t'"),
                None,
            ),
            // batch writers: mode keyword / positional / chain, path option, writeTo
            (
                "df.write.format('delta').mode('overwrite').option('path', '/q').save()",
                Some("delta"),
                &["path"],
                false,
                true,
                Some("'/q'"),
                Some("overwrite"),
            ),
            (
                "df.write.mode('overwrite').save('/p', 'parquet', 'append')",
                Some("parquet"),
                &["path"],
                false,
                true,
                Some("'/p'"),
                Some("append"),
            ),
            (
                "df.write.saveAsTable('t', mode='Append')",
                None,
                &[],
                false,
                true,
                Some("'t'"),
                Some("append"),
            ),
            (
                "w = df.write.mode('append')\nw.insertInto('t')",
                None,
                &[],
                false,
                true,
                Some("'t'"),
                Some("append"),
            ),
            // a mode held in a constant; a None mode keeps the one set before
            (
                "MODE = 'append'\ndf.write.mode(MODE).saveAsTable('t')",
                None,
                &[],
                false,
                true,
                Some("'t'"),
                Some("append"),
            ),
            (
                "df.write.mode('append').saveAsTable('t', mode=None)",
                None,
                &[],
                false,
                true,
                Some("'t'"),
                Some("append"),
            ),
            (
                "df.write.mode('overwrite').mode(None).save('/p')",
                None,
                &["path"],
                false,
                true,
                Some("'/p'"),
                Some("overwrite"),
            ),
            (
                "df.writeTo('cat.t').using('delta').append()",
                Some("delta"),
                &[],
                false,
                true,
                Some("'cat.t'"),
                None,
            ),
        ];
        for (src, format, keys, schema, complete, target, mode) in rows {
            let a = answer(src).unwrap_or_else(|| panic!("no settings for {src}"));
            let want = Answer {
                format: format.map(str::to_string),
                keys: keys.iter().map(|k| k.to_string()).collect(),
                schema: *schema,
                complete: *complete,
                target: target.map(str::to_string),
                mode: mode.map(str::to_string),
                df: a.df,
            };
            assert_eq!(a, want, "{src}");
        }
    }

    /// (write call, save mode, layout steps): every spelling of the save mode.
    #[test]
    fn write_mode_table() {
        use super::SaveMode::{self, *};
        let rows: &[(&str, SaveMode, &[&str])] = &[
            // terminal argument, keyword or positional; `.mode()`; Spark's default
            ("df.write.save('/p', mode='append')", Append, &[]),
            (
                "df.write.mode('append').save('/p', 'delta', 'Overwrite')",
                Overwrite,
                &[],
            ),
            ("df.write.mode('ignore').saveAsTable('t')", Ignore, &[]),
            (
                "df.write.mode('error').saveAsTable('t')",
                ErrorIfExists,
                &[],
            ),
            (
                "df.write.mode('errorifexists').parquet('/p')",
                ErrorIfExists,
                &[],
            ),
            ("df.write.saveAsTable('t')", ErrorIfExists, &[]),
            (
                "df.write.mode(saveMode='overwrite').saveAsTable('t')",
                Overwrite,
                &[],
            ),
            // constants; None is not given; no constant / unknown text
            (
                "M = 'append'
df.write.mode(M).saveAsTable('t')",
                Append,
                &[],
            ),
            (
                "df.write.mode('append').mode(None).saveAsTable('t')",
                Append,
                &[],
            ),
            (
                "df.write.mode('append').saveAsTable('t', mode=None)",
                Append,
                &[],
            ),
            ("df.write.mode(m()).saveAsTable('t')", Unknown, &[]),
            ("df.write.mode('upsert').saveAsTable('t')", Unknown, &[]),
            // a chain not in view: no mode is no default
            (
                "def mk():
    return df.write
mk().saveAsTable('t')",
                Unknown,
                &[],
            ),
            // insertInto: the flag (truthiness) when given, else overwrite only for an
            // overwrite mode
            ("df.write.insertInto('t')", Append, &[]),
            ("df.write.insertInto('t', True)", Overwrite, &[]),
            (
                "df.write.mode('overwrite').insertInto('t', overwrite=False)",
                Append,
                &[],
            ),
            (
                "df.write.mode('overwrite').insertInto('t', overwrite=None)",
                Overwrite,
                &[],
            ),
            (
                "O = None
df.write.mode('overwrite').insertInto('t', O)",
                Overwrite,
                &[],
            ),
            (
                "O = True
df.write.insertInto('t', O)",
                Overwrite,
                &[],
            ),
            ("df.write.insertInto('t', 'false')", Overwrite, &[]),
            ("df.write.insertInto('t', 0)", Append, &[]),
            ("df.write.insertInto('t', flag())", Unknown, &[]),
            ("df.write.mode('overwrite').insertInto('t')", Overwrite, &[]),
            ("df.write.mode('error').insertInto('t')", Append, &[]),
            ("df.write.mode(m()).insertInto('t')", Unknown, &[]),
            // writeTo terminals
            ("df.writeTo('t').append()", Append, &[]),
            ("df.writeTo('t').overwritePartitions()", Overwrite, &[]),
            ("df.writeTo('t').overwrite(c)", Overwrite, &[]),
            ("df.writeTo('t').createOrReplace()", Overwrite, &[]),
            (
                "df.writeTo('t').partitionedBy('d').create()",
                ErrorIfExists,
                &["partitionedBy"],
            ),
            // layout calls, closest to the terminal first
            (
                "df.write.partitionBy('d').bucketBy(4, 'k').sortBy('k').saveAsTable('t')",
                ErrorIfExists,
                &["sortBy", "bucketBy", "partitionBy"],
            ),
            (
                "df.write.clusterBy('k').mode('append').saveAsTable('t')",
                Append,
                &["clusterBy"],
            ),
            // a streaming writer has output modes, not save modes
            (
                "df.writeStream.outputMode('append').start('/p')",
                Unknown,
                &[],
            ),
        ];
        for (src, mode, steps) in rows {
            let got = with_settings(src, |_, io| (io.write_mode(), io.layout().steps.clone()))
                .unwrap_or_else(|| panic!("no settings for {src}"));
            assert_eq!(got, (*mode, steps.to_vec()), "{src}");
        }
        let cols = with_settings(
            "df.write.partitionBy('a', F.col('b')).partitionBy(*['c']).save('/p')",
            |_, io| io.layout().partition_by.clone(),
        );
        assert_eq!(cols, Some(vec!["c".to_string(), "a".into(), "b".into()]));
    }

    #[test]
    fn writers_lead_back_to_their_dataframe() {
        assert!(answer("df.write.mode('append').save('/p')").unwrap().df);
        assert!(answer("df.writeTo('t').append()").unwrap().df);
        // Not a reader/writer call.
        assert!(answer("x = df.count()").is_none());
        assert!(answer("x = [1].count(1)").is_none());
    }

    /// (read/write, address out): kind, expression as written, resolved text, key.
    #[test]
    fn address_table() {
        use super::AddressKind::{self, *};
        type Row<'a> = (
            &'a str,
            AddressKind,
            Option<&'a str>,
            Option<&'a str>,
            Option<&'a str>,
        );
        let rows: &[Row] = &[
            // tables: unquoted, lower-cased; names held in constants resolved
            (
                "x = spark.read.table('`Cat`.Db.T')",
                Table,
                Some("'`Cat`.Db.T'"),
                Some("`Cat`.Db.T"),
                Some("cat.db.t"),
            ),
            (
                "T = 'db.Orders'\nx = spark.readStream.table(T)",
                Table,
                Some("T"),
                Some("db.Orders"),
                Some("db.orders"),
            ),
            (
                "df.write.mode('append').saveAsTable('db.t')",
                Table,
                Some("'db.t'"),
                Some("db.t"),
                Some("db.t"),
            ),
            (
                "df.write.insertInto(tableName='db.t')",
                Table,
                Some("'db.t'"),
                Some("db.t"),
                Some("db.t"),
            ),
            (
                "df.writeTo('db.T').append()",
                Table,
                Some("'db.T'"),
                Some("db.T"),
                Some("db.t"),
            ),
            (
                "df.writeStream.toTable('db.t')",
                Table,
                Some("'db.t'"),
                Some("db.t"),
                Some("db.t"),
            ),
            // a table named by an f-string hole is dynamic: no text, no key
            (
                "x = spark.read.table(f'db.{t}')",
                Table,
                Some("f'db.{t}'"),
                None,
                None,
            ),
            // constant holes and `+` are read; a literal `{}` is text, not a hole
            (
                "DB = 'Db'\nx = spark.read.table(f'{DB}.t')",
                Table,
                Some("f'{DB}.t'"),
                Some("Db.t"),
                Some("db.t"),
            ),
            (
                "DB = 'db'\nx = spark.read.table(DB + '.t')",
                Table,
                Some("DB + '.t'"),
                Some("db.t"),
                Some("db.t"),
            ),
            (
                "x = spark.read.load('/a/{}/b')",
                Paths,
                Some("'/a/{}/b'"),
                Some("/a/{}/b"),
                Some("/a/{}/b"),
            ),
            // paths: trailing `/` dropped, case kept; lists of paths
            (
                "x = spark.read.parquet('/Mnt/x/')",
                Paths,
                Some("'/Mnt/x/'"),
                Some("/Mnt/x/"),
                Some("/Mnt/x"),
            ),
            (
                "x = spark.read.format('delta').option('path', '/p').load()",
                Paths,
                Some("'/p'"),
                Some("/p"),
                Some("/p"),
            ),
            (
                "x = spark.read.csv(['/a.csv', '/b.csv'])",
                Paths,
                Some("['/a.csv', '/b.csv']"),
                None,
                None,
            ),
            (
                "df.write.mode('overwrite').parquet('/o')",
                Paths,
                Some("'/o'"),
                Some("/o"),
                Some("/o"),
            ),
            (
                "df.writeStream.format('delta').start('/o')",
                Paths,
                Some("'/o'"),
                Some("/o"),
                Some("/o"),
            ),
            // JDBC tables: the jdbc terminal's table, a jdbc format's dbtable option
            (
                "x = spark.read.jdbc('u', 'Sales.Orders')",
                JdbcTable,
                Some("'Sales.Orders'"),
                Some("Sales.Orders"),
                Some("sales.orders"),
            ),
            (
                "df.write.format('jdbc').option('dbtable', 'S.T').mode('append').save()",
                JdbcTable,
                Some("'S.T'"),
                Some("S.T"),
                Some("s.t"),
            ),
            (
                "x = spark.read.format('jdbc').option('url', 'u').load()",
                JdbcTable,
                None,
                None,
                None,
            ),
            // topics: keyed with the option naming them
            (
                "x = spark.readStream.format('kafka').option('subscribe', 'orders').load()",
                Topic,
                Some("'orders'"),
                Some("orders"),
                Some("subscribe=orders"),
            ),
            (
                "x = spark.readStream.format('kafka').option('subscribePattern', 'o.*').load()",
                Topic,
                Some("'o.*'"),
                Some("o.*"),
                Some("subscribepattern=o.*"),
            ),
            // nothing in view
            (
                "x = spark.readStream.format('rate').load()",
                Other,
                None,
                None,
                None,
            ),
        ];
        for (src, kind, expr, text, key) in rows {
            let got = with_settings(src, |ch, io| {
                let a = io.address();
                (
                    a.kind,
                    a.expr.map(|e| ch.slice(e.range()).to_string()),
                    a.text.clone(),
                    a.key(),
                )
            })
            .unwrap_or_else(|| panic!("no settings for {src}"));
            let want = (
                *kind,
                expr.map(str::to_string),
                text.map(str::to_string),
                key.map(str::to_string),
            );
            assert_eq!(got, want, "{src}");
        }
        // Each path of a list, for path rules (IOD015).
        let paths = with_settings("x = spark.read.csv(('/a.gz', P))", |ch, io| {
            io.address()
                .paths()
                .iter()
                .map(|e| ch.slice(e.range()).to_string())
                .collect::<Vec<_>>()
        });
        assert_eq!(paths, Some(vec!["'/a.gz'".to_string(), "P".into()]));
    }

    /// What a write's partition count controls, per sink spelling.
    #[test]
    fn partitions_control() {
        use super::PartitionsControl::{self, *};
        let rows: &[(&str, PartitionsControl)] = &[
            ("df.write.parquet('/o')", Files),
            ("df.write.format('delta').save('/o')", Files),
            ("df.write.saveAsTable('db.t')", Files),
            ("df.write.insertInto('db.t')", Files),
            ("df.writeTo('db.t').append()", Files),
            ("df.write.format(f).save('/o')", Files),
            ("df.write.save()", Files),
            // a kafka write without a topic option: topic from the data's column
            ("df.write.format('kafka').save()", Producers),
            ("df.write.format('Kafka').saveAsTable('db.k')", Producers),
            ("df.write.format('csv').option('topic', 't').save()", Files),
            ("df.write.jdbc('u', 't')", Connections),
            (
                "df.write.format('jdbc').option('dbtable', 't').save()",
                Connections,
            ),
            ("df.write.format('jdbc').saveAsTable('db.t')", Connections),
            (
                "df.write.format('kafka').option('topic', 't').save()",
                Producers,
            ),
            (
                "df.write.format('eventhubs').option('eventhubs.name', 'e').save()",
                Producers,
            ),
            ("df.write.format('noop').mode('overwrite').save()", Nothing),
            ("df.write.format('console').save()", Nothing),
            ("df.write.format('Memory').save()", Nothing),
        ];
        for (src, want) in rows {
            let got = with_settings(src, |_, io| io.partitions_control())
                .unwrap_or_else(|| panic!("no settings for {src}"));
            assert_eq!(got, *want, "{src}");
        }
    }

    /// Addresses that are no reader/writer chain: SQL text, Delta tables.
    #[test]
    fn address_of_sql_and_delta() {
        use super::{Address, AddressKind};
        let sql = |t: &str| {
            let a = Address::sql(t);
            (a.kind, a.key())
        };
        assert_eq!(sql("db.t"), (AddressKind::Table, Some("db.t".into())));
        assert_eq!(sql("/mnt/x/"), (AddressKind::Paths, Some("/mnt/x".into())));
        assert_eq!(sql("db.{}"), (AddressKind::Table, None));
        let delta = |body: &str| {
            with_last(body, |ch, e| {
                let Expr::Call(c) = e else { return None };
                let Expr::Attribute(a) = &*c.func else {
                    return None;
                };
                let a = Address::delta(ch.model, &a.value);
                Some((a.kind, a.key()))
            })
        };
        let pre = "from delta.tables import DeltaTable\n";
        assert_eq!(
            delta(&format!(
                "{pre}dt = DeltaTable.forName(spark, '`Db`.T')\ndt.toDF()"
            )),
            Some((AddressKind::Table, Some("db.t".into())))
        );
        assert_eq!(
            delta(&format!("{pre}DeltaTable.forPath(spark, '/p/').toDF()")),
            Some((AddressKind::Paths, Some("/p".into())))
        );
        assert_eq!(
            delta(&format!("{pre}dt = make()\ndt.toDF()")),
            Some((AddressKind::Other, None))
        );
    }
}

#[cfg(test)]
mod effective_tests {
    use super::{Effective, IoSettings};
    use crate::checker::testing::with_checker;
    use crate::rules::settings::InForce;
    use ruff_python_ast::{Expr, Stmt};
    use sparklint_source::spark_settings::{Meaning as M, Value as V};

    const HEAD: &str = "from pyspark.sql import SparkSession\nspark = SparkSession.builder.getOrCreate()\ndf = spark.readStream.table('s')\n";
    const CHK: &str = "spark.conf.set('spark.sql.streaming.checkpointLocation', '/s')\n";
    const DYN: &str = "spark.conf.set('spark.sql.sources.partitionOverwriteMode', 'dynamic')\n";
    const CAP: &str = "spark.conf.set('spark.sql.files.maxRecordsPerFile', 5000)\n";

    /// `effective(meaning)` for the last reader / writer call statement.
    fn effective(body: &str, m: M) -> Effective {
        let src = format!("{HEAD}{body}\n");
        with_checker(&src, &["ALL"], |ch| {
            ch.module
                .body
                .iter()
                .rev()
                .find_map(|s| {
                    let Stmt::Expr(e) = s else { return None };
                    let expr: &Expr = &e.value;
                    let sc = ch.model.spark_call(expr)?;
                    Some(IoSettings::of(ch, &sc)?.effective(ch, m))
                })
                .expect(body)
        })
    }

    fn text(t: &str) -> Option<V> {
        Some(V::Text(t.into()))
    }

    /// (case, setup + call, meaning, answer): option only, session only, both, an
    /// option on an incomplete chain, an incomplete chain without it, a setting with
    /// no per-call option.
    #[test]
    fn effective_table() {
        use Effective::*;
        let set = |v: &str| InForce::Set(text(v));
        let dynamic = || InForce::Set(Some(V::Enum("dynamic")));
        let w = "df.writeStream.format('delta')";
        let cases: Vec<(&str, String, M, Effective)> = vec![
            (
                "neither",
                format!("{w}.start('/t')"),
                M::StreamingCheckpointLocation,
                Default,
            ),
            (
                "option only",
                format!("{w}.option('checkpointLocation', '/c').start('/t')"),
                M::StreamingCheckpointLocation,
                Option {
                    value: text("/c"),
                    session: InForce::Default,
                },
            ),
            (
                "session only",
                format!("{CHK}{w}.start('/t')"),
                M::StreamingCheckpointLocation,
                Session(text("/s")),
            ),
            (
                "both: the option wins, the session part is kept",
                format!("{CHK}{w}.option('checkpointLocation', '/c').start('/t')"),
                M::StreamingCheckpointLocation,
                Option {
                    value: text("/c"),
                    session: set("/s"),
                },
            ),
            (
                "session set after the call",
                format!("{w}.start('/t')\n{CHK}"),
                M::StreamingCheckpointLocation,
                Default,
            ),
            (
                "option on an incomplete chain still answers",
                format!("{w}.option('checkpointLocation', '/c').options(**o).start('/t')"),
                M::StreamingCheckpointLocation,
                Option {
                    value: text("/c"),
                    session: InForce::Default,
                },
            ),
            (
                "incomplete chain without the option: unknown",
                format!("{CHK}{w}.options(**o).start('/t')"),
                M::StreamingCheckpointLocation,
                Unknown { session: set("/s") },
            ),
            (
                "non-constant option value",
                format!("{w}.option('checkpointLocation', p).start('/t')"),
                M::StreamingCheckpointLocation,
                Option {
                    value: None,
                    session: InForce::Default,
                },
            ),
            (
                "writer option read as the row's kind, any casing",
                format!(
                    "{DYN}df.write.mode('overwrite').option('PartitionOverwriteMode', 'STATIC').saveAsTable('t')"
                ),
                M::PartitionOverwriteMode,
                Option {
                    value: Some(V::Enum("static")),
                    session: dynamic(),
                },
            ),
            (
                "an option value the kind rejects",
                "df.write.option('partitionOverwriteMode', 'auto').saveAsTable('t')".into(),
                M::PartitionOverwriteMode,
                Option {
                    value: None,
                    session: InForce::Default,
                },
            ),
            (
                "a writer's own row cap, read by the setting's kind",
                format!("{CAP}df.write.option('maxRecordsPerFile', 50_000).parquet('/p')"),
                M::MaxRecordsPerFile,
                Option {
                    value: Some(V::Int(50_000)),
                    session: InForce::Set(Some(V::Int(5000))),
                },
            ),
            (
                "a row cap text Spark's toLong refuses",
                "df.write.option('maxRecordsPerFile', '10_000').parquet('/p')".into(),
                M::MaxRecordsPerFile,
                Option {
                    value: None,
                    session: InForce::Default,
                },
            ),
            (
                "the session row cap on a write without its own",
                format!("{CAP}df.write.parquet('/p')"),
                M::MaxRecordsPerFile,
                Session(Some(V::Int(5000))),
            ),
            (
                "session mode on a batch writer",
                format!("{DYN}df.write.mode('overwrite').saveAsTable('t')"),
                M::PartitionOverwriteMode,
                Session(Some(V::Enum("dynamic"))),
            ),
            (
                "no per-call option: an incomplete chain cannot hide one",
                "spark.conf.set('spark.sql.streaming.schemaInference', 'true')\nspark.readStream.options(**o).json('/p')"
                    .into(),
                M::StreamingSchemaInference,
                Session(Some(V::Bool(true))),
            ),
        ];
        for (name, body, m, want) in cases {
            assert_eq!(effective(&body, m), want, "{name}");
        }
    }
}
