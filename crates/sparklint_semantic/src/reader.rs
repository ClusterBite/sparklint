//! "What is this reader / writer configured with?" — the ONE reading of a
//! reader/writer chain and the ONE format table.
//!
//! [`FORMATS`] holds what the linter knows per data source format: whether a
//! reader/writer method is named after it (`spark.read.csv(..)`), whether it scans files,
//! where its schema comes from, whether its scan is costly (text parsing, a remote
//! database) and what one written partition becomes ([`Lands`]). [`format_arg`] / [`step_format`] are the one spelling table of how a call
//! names a format (`format(..)`, `using(..)`, a format-named terminal, the terminal's
//! `format=` / positional format argument), and [`Chain::read`] gathers a whole chain from
//! its terminal call: format, options, schema, target expression and completeness.
//!
//! The plan cost ([`crate::transform::call_cost`]), the linter's reader/writer settings
//! adapter and the project-level read nodes all ask this module; none of them re-reads a
//! `.format(..)` call or keeps its own format list. A new format = one [`FORMATS`] row; a
//! new spelling = one [`format_arg`] / [`params`] arm plus a `spellings` test row.
//!
//! [`Chain::read`] starts at a terminal call (`load`, `csv`, `jdbc`, `save`,
//! `saveAsTable`, `start`, `toTable` …) and gathers, with Spark's precedence (the
//! terminal's arguments first, then the builder calls closest to it):
//!
//! - the builder chain, followed back through variables (`r = spark.read.format(..)`
//!   then `r.load()`); a name bound on several paths (`if`/`else`, or an `if`
//!   expression) is gathered per path and merged: a format / option value counts when
//!   every path agrees, an option set on some paths only is set with an unknown value,
//!   and writers whose paths differ beyond options/format/schema are not analysed;
//! - `.option(k, v)`, `.options(k=v)`, `.options(**{..})` and `.options(**d)` with `d`
//!   a dict literal used only there; the terminal's keyword arguments, `load(format=)`
//!   / `start(format=)` / `save(format=)`, positional `schema` / `format` / jdbc
//!   arguments, and the jdbc `properties` dict;
//! - each setting remembers where it was written ([`Origin`]): a builder option, a
//!   terminal parameter, or the jdbc `properties` dict. [`params`] marks the
//!   parameters Spark has no option for (`jdbc(.., predicates=)`): such a key takes
//!   effect only as the terminal's argument ([`Chain::argument`],
//!   [`Chain::in_effect`]), never as `.option(..)` or a `properties` key;
//! - completeness: `**kwargs` we cannot see, `.options(d)`, a non-constant option key,
//!   the stored builder configured by a separate statement (`r.option(..)` /
//!   `r.schema(..)` on its own line: builders mutate in place), a loop-carried builder,
//!   or a builder the oracle does not know to be rooted at `spark.read` /
//!   `spark.readStream` / `df.write` / `df.writeStream` / `df.writeTo` on every path
//!   (`Facts::fresh_builder`: a parameter, a helper's result) make the settings
//!   incomplete — callers that need to know an option is *absent* must check
//!   [`Chain::complete`].
//!
//! The type oracle asks the same chain what a read gives: the rows a database read runs
//! ([`Chain::relation`]), the schema given ([`Chain::schema`]) and the columns the
//! format always has ([`Chain::fixed_columns`]). It asks while it infers the terminal
//! itself ([`Chain::inferring`], with the receiver's type at hand). These three answer
//! "unknown" when another statement or path may have set another value
//! ([`Setting::sure`]). Options that cannot be read (`options(**credentials)`) are taken
//! not to repeat a setting the chain writes out, but they may hold one it does not.

use ruff_python_ast::comparable::ComparableExpr;
use ruff_python_ast::{self as ast, Expr, ExprName};
use ruff_text_size::{Ranged, TextRange, TextSize};
use rustc_hash::FxHashMap;

use crate::chain::{Budget, End, Tree, Unknown, Walk};
use crate::frame_columns::collect_names;
use crate::handle::Kind;
use crate::infer::call_arg;
use crate::model::{BindingId, BindingKind, SemanticModel};
use crate::spark_call::SparkCall;
use crate::types::{Ty, TypeInfo};
use crate::values::Hops;

// ------------------------------------------------------------------- format table

/// Where a format's schema comes from when none is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaFrom {
    /// The source fixes the columns (`text`: one `value` column; `jdbc`: the table's).
    Source,
    /// Read from metadata stored in the files (`parquet`, `orc`, `avro`).
    FileMetadata,
    /// Inferred by sampling the data (`csv`, `json`, `xml`).
    Sampled,
}

/// One data source format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    /// Lower-case name (`csv`, `jdbc` …).
    pub name: &'static str,
    /// Readers and writers have a method named after it (`spark.read.csv(..)`,
    /// `df.write.parquet(..)`).
    pub method: bool,
    /// Reads files from paths (a streaming file source needs a schema).
    pub file_based: bool,
    /// Where its schema comes from.
    pub schema: SchemaFrom,
    /// Its scan parses text or goes through a remote database: costly enough to count
    /// as expensive lineage.
    pub costly: bool,
    /// What a streaming query writing to it does with its output.
    pub sink: SinkKind,
    /// What one partition of a frame written to it becomes.
    pub lands: Lands,
    /// A stream from it can give the same rows again after a restart. `socket` keeps
    /// nothing, `rate` makes its rows up: a checkpoint cannot bring the place back.
    pub replays: bool,
}

/// What one partition of a written frame becomes at a sink ([`Format::lands`],
/// [`Chain::lands`]): the question behind "does the partition count set a file count
/// here?".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lands {
    /// Output files (paths, catalog tables, a format nothing more is known about).
    Files,
    /// Concurrent database connections (`jdbc`).
    Connections,
    /// Message-bus producers (`kafka`, or a topic option).
    Producers,
    /// Nothing that lasts: a sink that prints, keeps in memory or drops its rows
    /// (`console`, `memory`, `noop`).
    Nothing,
}

/// What a streaming sink format does with a query's output ([`Format::sink`],
/// [`Chain::sink_kind`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SinkKind {
    /// Stores it (files, a table, a message bus): any format without a row of its own.
    #[default]
    Stored,
    /// Prints it to the driver log (`console`) or keeps it in driver memory
    /// (`memory`): a debugging sink.
    Debug,
    /// Drops it (`noop`): a benchmark sink.
    Benchmark,
}

const fn fmt(
    name: &'static str,
    method: bool,
    file_based: bool,
    schema: SchemaFrom,
    costly: bool,
) -> Format {
    Format {
        name,
        method,
        file_based,
        schema,
        costly,
        sink: SinkKind::Stored,
        lands: Lands::Files,
        replays: true,
    }
}

/// A remote database: each written partition opens its own connection.
const fn database(name: &'static str, schema: SchemaFrom, costly: bool) -> Format {
    Format {
        lands: Lands::Connections,
        ..fmt(name, true, false, schema, costly)
    }
}

/// A streaming sink that stores nothing (no reader/writer method of its own).
const fn sink(name: &'static str, sink: SinkKind) -> Format {
    Format {
        sink,
        lands: Lands::Nothing,
        ..fmt(name, false, false, SchemaFrom::Source, false)
    }
}

/// A message bus: no reader/writer method, no files, the source fixes the columns,
/// a written partition is one producer.
const fn bus(name: &'static str) -> Format {
    Format {
        lands: Lands::Producers,
        ..fmt(name, false, false, SchemaFrom::Source, false)
    }
}

/// A streaming source that keeps nothing to read again (no reader/writer method, never
/// written to).
const fn passing(name: &'static str) -> Format {
    Format {
        replays: false,
        ..fmt(name, false, false, SchemaFrom::Source, false)
    }
}

/// Every format the linter knows something about.
pub const FORMATS: &[Format] = &[
    fmt("csv", true, true, SchemaFrom::Sampled, true),
    fmt("json", true, true, SchemaFrom::Sampled, true),
    fmt("parquet", true, true, SchemaFrom::FileMetadata, false),
    fmt("orc", true, true, SchemaFrom::FileMetadata, false),
    fmt("xml", true, true, SchemaFrom::Sampled, true),
    fmt("text", true, true, SchemaFrom::Source, false),
    database("jdbc", SchemaFrom::Source, true),
    fmt("avro", true, true, SchemaFrom::FileMetadata, false),
    bus("kafka"),
    sink("console", SinkKind::Debug),
    sink("memory", SinkKind::Debug),
    sink("noop", SinkKind::Benchmark),
    passing("socket"),
    passing("rate"),
    passing("rate-micro-batch"),
];

/// The columns of the sources that always have the same ones, by format name. Beside
/// [`FORMATS`], because `binaryfile` has no row there (nothing else is known about it).
/// What changes the list is [`Chain::fixed_columns`]' business.
const FIXED_COLUMNS: &[(&str, &[&str])] = &[
    (
        "binaryfile",
        &["path", "modificationTime", "length", "content"],
    ),
    ("text", &["value"]),
    (
        "kafka",
        &[
            "key",
            "value",
            "topic",
            "partition",
            "offset",
            "timestamp",
            "timestampType",
        ],
    ),
    ("rate", &["timestamp", "value"]),
];

/// Databricks Auto Loader's format name: the files' format is the
/// [`AUTO_LOADER_FORMAT_OPTION`] option ([`Chain::scan_format`]).
pub const AUTO_LOADER: &str = "cloudfiles";

/// The option naming the files' format under [`AUTO_LOADER`] (lower-case).
pub const AUTO_LOADER_FORMAT_OPTION: &str = "cloudfiles.format";

/// Spark's older provider names and implementing class names of its built-in formats,
/// lower-cased, with the short name each resolves to (`DataSource.lookupDataSource`:
/// its `backwardCompatibilityMap`, the Databricks spark-avro replacement, and a class
/// name loaded directly).
const FORMAT_ALIASES: &[(&str, &str)] = &[
    ("com.databricks.spark.csv", "csv"),
    (
        "org.apache.spark.sql.execution.datasources.csv.csvfileformat",
        "csv",
    ),
    ("org.apache.spark.sql.json", "json"),
    ("org.apache.spark.sql.json.defaultsource", "json"),
    ("org.apache.spark.sql.execution.datasources.json", "json"),
    (
        "org.apache.spark.sql.execution.datasources.json.defaultsource",
        "json",
    ),
    (
        "org.apache.spark.sql.execution.datasources.json.jsonfileformat",
        "json",
    ),
    ("com.databricks.spark.xml", "xml"),
    ("org.apache.spark.sql.execution.datasources.xml", "xml"),
    (
        "org.apache.spark.sql.execution.datasources.xml.xmlfileformat",
        "xml",
    ),
    ("org.apache.spark.sql.parquet", "parquet"),
    ("org.apache.spark.sql.parquet.defaultsource", "parquet"),
    (
        "org.apache.spark.sql.execution.datasources.parquet",
        "parquet",
    ),
    (
        "org.apache.spark.sql.execution.datasources.parquet.defaultsource",
        "parquet",
    ),
    (
        "org.apache.spark.sql.execution.datasources.parquet.parquetfileformat",
        "parquet",
    ),
    ("org.apache.spark.sql.hive.orc", "orc"),
    ("org.apache.spark.sql.hive.orc.defaultsource", "orc"),
    ("org.apache.spark.sql.hive.orc.orcfileformat", "orc"),
    ("org.apache.spark.sql.execution.datasources.orc", "orc"),
    (
        "org.apache.spark.sql.execution.datasources.orc.defaultsource",
        "orc",
    ),
    (
        "org.apache.spark.sql.execution.datasources.orc.orcfileformat",
        "orc",
    ),
    (
        "org.apache.spark.sql.execution.datasources.text.textfileformat",
        "text",
    ),
    ("com.databricks.spark.avro", "avro"),
    ("org.apache.spark.sql.avro.avrofileformat", "avro"),
    ("org.apache.spark.sql.jdbc", "jdbc"),
    ("org.apache.spark.sql.jdbc.defaultsource", "jdbc"),
    ("org.apache.spark.sql.execution.datasources.jdbc", "jdbc"),
    (
        "org.apache.spark.sql.execution.datasources.jdbc.defaultsource",
        "jdbc",
    ),
    (
        "org.apache.spark.sql.execution.datasources.jdbc.jdbcrelationprovider",
        "jdbc",
    ),
];

/// A format name as written, lower-cased, with Spark's older provider names and class
/// names resolved to the short name (`com.databricks.spark.csv` -> `csv`).
pub fn format_name(written: &str) -> String {
    let lower = written.to_ascii_lowercase();
    FORMAT_ALIASES
        .iter()
        .find(|(alias, _)| *alias == lower)
        .map_or(lower, |(_, name)| (*name).to_string())
}

/// The row of a format name (any case).
pub fn format(name: &str) -> Option<&'static Format> {
    FORMATS.iter().find(|f| f.name.eq_ignore_ascii_case(name))
}

/// The format a reader/writer method is named after (`csv`, `parquet`, `jdbc` …).
pub fn format_method(m: &str) -> Option<&'static Format> {
    FORMATS.iter().find(|f| f.method && f.name == m)
}

/// Whether a format (any case) scans costly ([`Format::costly`]).
pub fn costly_format(name: &str) -> bool {
    format(name).is_some_and(|f| f.costly)
}

/// Whether a format (any case) keeps row counts in its files or log, so a bare `count()`
/// reads no rows.
pub fn counts_rows(name: &str) -> bool {
    ["delta", "iceberg", "orc", "parquet"]
        .iter()
        .any(|f| name.eq_ignore_ascii_case(f))
}

/// Whether a bare `count()` over a costly format (any case) skips the parsing: Spark
/// counts the lines of a CSV file, and asks a database for rows without columns.
pub fn counts_unparsed(name: &str) -> bool {
    ["csv", "jdbc"].iter().any(|f| name.eq_ignore_ascii_case(f))
}

/// Whether a format (any case) names a table wherever it is kept: its directory has the
/// table's own schema and log, so `load("/p")` reads what `spark.table(name)` would.
pub fn table_format(name: &str) -> bool {
    ["delta", "iceberg"]
        .iter()
        .any(|f| name.eq_ignore_ascii_case(f))
}

/// Whether a stream from a format (any case) can give the same rows again after a
/// restart ([`Format::replays`]); a format without a row is taken to.
pub fn replays(name: &str) -> bool {
    format(name).is_none_or(|f| f.replays)
}

/// What happens again each time a plan over a costly read ([`costly_format`]) runs:
/// the words of the rules on repeated work (PRF006).
pub fn read_again(name: &str) -> String {
    if name.eq_ignore_ascii_case("jdbc") {
        return "the query runs on the source database again".into();
    }
    format!(
        "the {} source is read and parsed again",
        name.to_ascii_uppercase()
    )
}

/// What a streaming query writing to a format (any case) does with its output
/// ([`Format::sink`]; [`SinkKind::Stored`] for a format without a row).
pub fn sink_kind(name: &str) -> SinkKind {
    format(name).map_or(SinkKind::Stored, |f| f.sink)
}

/// What one written partition becomes at a format (any case) ([`Format::lands`]);
/// `None` for a format without a row.
pub fn lands(name: &str) -> Option<Lands> {
    format(name).map(|f| f.lands)
}

/// Whether a format (any case) reads files ([`Format::file_based`]).
pub fn file_format(name: &str) -> bool {
    format(name).is_some_and(|f| f.file_based)
}

/// The non-splittable compression codec a file path names by its extension, also
/// through a glob such as `*.csv.gz`: Hadoop picks the codec of a text-based file
/// from the extension and only bzip2 is splittable, so gzip (`.gz` / `.gzip`), zstd
/// (`.zst` / `.zstd`, both decoded since Spark 4.1), LZ4 (`.lz4`), Snappy (`.snappy`)
/// and deflate (`.deflate`) files are read by one task each.
pub fn unsplittable_codec(path: &str) -> Option<&'static str> {
    let p = path.trim().trim_end_matches('/').to_ascii_lowercase();
    [
        (".gz", "gzip"),
        (".gzip", "gzip"),
        (".zst", "zstd"),
        (".zstd", "zstd"),
        (".lz4", "lz4"),
        (".snappy", "snappy"),
        (".deflate", "deflate"),
    ]
    .into_iter()
    .find(|(ext, _)| p.ends_with(ext))
    .map(|(_, codec)| codec)
}

/// Reader methods that end the chain in a DataFrame: `load`, `table` and the
/// format-named methods.
pub fn is_read_terminal(m: &str) -> bool {
    matches!(m, "load" | "table") || format_method(m).is_some()
}

// ------------------------------------------------------------------- spellings

fn is_reader(t: Ty) -> bool {
    matches!(t, Ty::DataFrameReader | Ty::DataStreamReader)
}

fn is_writer(t: Ty) -> bool {
    matches!(
        t,
        Ty::DataFrameWriter | Ty::DataFrameWriterV2 | Ty::DataStreamWriter
    )
}

/// One terminal parameter ([`params`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Param {
    /// The option key it sets (`table` → `dbtable`) or one of the special names `path`
    /// / `format` / `schema` / `properties` / `target` / `mode`.
    pub key: &'static str,
    /// Spark has no option of this name: the parameter takes effect only as the
    /// terminal's argument (`jdbc(.., predicates=[..])`); `.option(key, ..)` or a
    /// `properties` key of that name does nothing.
    pub argument_only: bool,
}

/// A parameter that sets the option of its name ([`Param`]).
const fn p(key: &'static str) -> Param {
    Param {
        key,
        argument_only: false,
    }
}

/// A parameter Spark has no option for ([`Param::argument_only`]).
const fn arg_only(key: &'static str) -> Param {
    Param {
        key,
        argument_only: true,
    }
}

/// Terminal parameters by position ([`Param`]).
pub fn params(class: Ty, method: &str) -> &'static [Param] {
    let reader = is_reader(class);
    match method {
        "load" if reader => const { &[p("path"), p("format"), p("schema")] },
        "csv" | "json" | "xml" if reader => const { &[p("path"), p("schema")] },
        "jdbc" if reader => {
            const {
                &[
                    p("url"),
                    p("dbtable"),
                    p("partitioncolumn"),
                    p("lowerbound"),
                    p("upperbound"),
                    p("numpartitions"),
                    arg_only("predicates"),
                    p("properties"),
                ]
            }
        }
        "jdbc" => const { &[p("url"), p("dbtable"), p("mode"), p("properties")] },
        "save" => const { &[p("path"), p("format"), p("mode"), p("partitionby")] },
        "saveAsTable" => const { &[p("target"), p("format"), p("mode"), p("partitionby")] },
        "insertInto" => const { &[p("target"), p("overwrite")] },
        "start" => {
            const {
                &[
                    p("path"),
                    p("format"),
                    p("outputmode"),
                    p("partitionby"),
                    p("queryname"),
                ]
            }
        }
        "toTable" => {
            const {
                &[
                    p("target"),
                    p("format"),
                    p("outputmode"),
                    p("partitionby"),
                    p("queryname"),
                ]
            }
        }
        "table" => const { &[p("target")] },
        "parquet" | "orc" | "text" | "avro" if reader => const { &[p("path")] },
        _ if class == Ty::DataFrameWriter && format_method(method).is_some() => {
            const { &[p("path"), p("mode")] }
        }
        _ => &[],
    }
}

/// Whether `key` (lower-case) is a parameter Spark has no option for
/// ([`Param::argument_only`]) in the `method` terminal of a `class` chain.
pub fn argument_only(class: Ty, method: &str, key: &str) -> bool {
    params(class, method)
        .iter()
        .any(|p| p.argument_only && p.key == key)
}

/// Keyword spelling of a terminal parameter.
pub fn keyword(class: Ty, method: &str, param: &str) -> &'static str {
    match (param, method) {
        ("target", "saveAsTable") => "name",
        ("target", "insertInto" | "toTable" | "table") => "tableName",
        // `DataFrameReader.text(paths, ..)`; the streaming reader spells it `path`.
        ("path", "text") if class == Ty::DataFrameReader => "paths",
        ("dbtable", _) => "table",
        ("partitioncolumn", _) => "column",
        ("lowerbound", _) => "lowerBound",
        ("upperbound", _) => "upperBound",
        ("numpartitions", _) => "numPartitions",
        ("partitionby", _) => "partitionBy",
        ("outputmode", _) => "outputMode",
        ("queryname", _) => "queryName",
        ("path", _) => "path",
        ("format", _) => "format",
        ("schema", _) => "schema",
        ("properties", _) => "properties",
        ("url", _) => "url",
        ("predicates", _) => "predicates",
        ("mode", _) => "mode",
        ("overwrite", _) => "overwrite",
        _ => "",
    }
}

/// The expression one call of a `class` chain names its format with, as written:
/// `format(source)` / `using(provider)` (positional or keyword), or a terminal's
/// format parameter (`load(p, format=..)`, `load(p, "csv")`, `save(..)`,
/// `saveAsTable(..)`, `start(..)`, `toTable(..)`; [`params`]).
pub fn format_arg<'e>(class: Ty, m: &str, c: &'e ast::ExprCall) -> Option<&'e Expr> {
    match m {
        "format" => call_arg(c, 0, "source"),
        "using" => call_arg(c, 0, "provider"),
        _ => {
            let i = params(class, m).iter().position(|p| p.key == "format")?;
            call_arg(c, i, "format")
        }
    }
}

/// The format one call of a `class` chain sets, lower-cased: a format-named method
/// (`csv(..)`), else the constant [`format_arg`] through [`format_name`] (`None` is not
/// given).
pub fn step_format(model: &SemanticModel, class: Ty, m: &str, c: &ast::ExprCall) -> Option<String> {
    if let Some(f) = format_method(m) {
        return Some(f.name.to_string());
    }
    format_arg(class, m, c)
        .and_then(|e| model.const_str(e))
        .map(format_name)
}

impl SemanticModel<'_> {
    /// The format of the read `<receiver>.<m>(..)` (`c` its call, `class` the reader's
    /// type) on each path the reader was built on, the one closest to the read; `None`
    /// where none is in sight. [`Chain::format`] is the one format of them all.
    pub(crate) fn read_formats(
        &self,
        class: Ty,
        m: &str,
        c: &ast::ExprCall,
        receiver: &Expr,
    ) -> Vec<Option<String>> {
        if let Some(f) = step_format(self, class, m, c) {
            return vec![Some(f)];
        }
        let walk = Walk {
            budget: Budget::Bindings,
            ..Walk::DEFAULT
        };
        let tree = self.chain(receiver, walk, &mut |e| {
            let (_, recv, _) = method_call(e)?;
            is_reader(self.ty_of(recv).ty).then_some(recv)
        });
        let format = |e| {
            let (c, _, m) = method_call(e)?;
            step_format(self, class, m, c)
        };
        (tree.paths().iter())
            .map(|p| p.steps.iter().find_map(|s| format(s.expr)))
            .collect()
    }
}

// ------------------------------------------------------------------- chain reading

/// Builder methods that configure a stored reader/writer in place.
const CONFIG_METHODS: &[&str] = &["option", "options", "format", "schema"];

/// The handles a writer chain starts at (`df.write`, `df.writeStream`, `df.writeTo(t)`).
const WRITER_HANDLES: &[Kind] = &[Kind::Write, Kind::WriteStream, Kind::WriteTo];

fn method_call(e: &Expr) -> Option<(&ast::ExprCall, &Expr, &str)> {
    let Expr::Call(c) = e else { return None };
    let Expr::Attribute(a) = &*c.func else {
        return None;
    };
    Some((c, &a.value, a.attr.as_str()))
}

/// Where a setting of a chain was written ([`Chain::origin`]). The session-wide
/// twin of a setting (`spark.conf.set(..)`) is not part of the chain: the linter's
/// reader/writer settings adapter answers it next to the call's own setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// A builder call: `.option(k, v)`, `.options(k=v)`, `.options(**{..})`, or a
    /// terminal keyword pyspark forwards as an option (`load(p, header=True)`, a
    /// terminal `**{..}`).
    Option,
    /// A parameter of the terminal ([`params`]), positional or keyword
    /// (`jdbc(url, t, column=..)`, `csv(p)`).
    Argument,
    /// A key of the jdbc `properties` dict.
    Properties,
}

/// One gathered setting: its value (`None`: `option(k)` without a value, or values
/// the paths disagree on) and where it was written.
#[derive(Debug, Clone, Copy)]
struct Setting<'e> {
    value: Option<&'e Expr>,
    origin: Origin,
    /// No separate statement (`r.option(..)`) or unseen path may set the key again
    /// between here and the terminal.
    sure: bool,
}

/// The schema a chain is given ([`Chain::schema`]).
#[derive(Debug, Clone, PartialEq)]
pub enum Schema<'e> {
    /// None in view, and none can be out of view.
    Absent,
    /// The schema expression of each path (at least one).
    Given(Vec<&'e Expr>),
    /// Some path has none, or it may be set where it is not in view.
    Unknown,
}

/// How a name holding a builder or an options dict is used
/// ([`SemanticModel::holder_uses`]).
#[derive(Debug, Clone, Default)]
pub(crate) struct HolderUses {
    /// How often the name is read.
    count: usize,
    /// The [`CONFIG_METHODS`] calls on it: where the name is, and the method.
    configs: Vec<(TextSize, &'static str)>,
}

/// [`HolderUses`] by the binding's target range and kind.
pub(crate) type HolderUsesMap = FxHashMap<(TextRange, BindingKind), HolderUses>;

impl SemanticModel<'_> {
    fn count_holder_uses(&self, b: BindingId) -> HolderUses {
        let mut out = HolderUses::default();
        for u in self.binding_uses(b) {
            out.count += 1;
            let config = CONFIG_METHODS
                .iter()
                .find(|m| u.called && u.attr.as_deref() == Some(**m));
            out.configs.extend(config.map(|m| (u.range.start(), *m)));
        }
        out
    }

    /// The uses of every name that holds a reader / writer or a dict literal (carried
    /// into pass 2, see [`crate::model::Prior`]).
    pub(crate) fn all_holder_uses(&self) -> HolderUsesMap {
        let holds = |b: &crate::model::Binding| {
            b.ty.ty.is_io_builder() || matches!(b.value, Some(Expr::Dict(_)))
        };
        self.bindings()
            .iter()
            .enumerate()
            .filter(|(_, b)| holds(b))
            .map(|(i, b)| ((b.range, b.kind), self.count_holder_uses(i as BindingId)))
            .collect()
    }

    /// How the name bound by `b` (a builder or a dict) is used in the whole file.
    /// While the model is being built the uses after the current statement are not known
    /// yet: then as pass 1's finished model saw them, `None` in pass 1 itself.
    fn holder_uses(&self, b: BindingId) -> Option<HolderUses> {
        if self.uses_final {
            return Some(self.count_holder_uses(b));
        }
        let binding = self.binding(b);
        let prior = self.prior.holder_uses.as_ref()?;
        prior.get(&(binding.range, binding.kind)).cloned()
    }
}

/// What one reader/writer terminal call ends up configured with.
pub struct Chain<'e> {
    model: &'e SemanticModel<'e>,
    /// The terminal's receiver class (`DataFrameReader`, `DataStreamWriter` …).
    pub class: Ty,
    /// The terminal method (`load`, `csv`, `saveAsTable` …).
    pub method: &'e str,
    /// The terminal call.
    pub call: &'e ast::ExprCall,
    /// Builder calls between the source and the terminal, closest to the terminal
    /// first (`option`, `mode`, `partitionBy` …).
    calls: Vec<(&'e str, &'e ast::ExprCall)>,
    /// Writers: the DataFrame the writer came from (`df` in `df.write…` /
    /// `df.writeTo(..)` / `df.writeStream…`).
    pub df: Option<&'e Expr>,
    /// The writer is a `writeTo(..)` (DataFrameWriterV2) chain.
    pub v2: bool,
    /// The chain was followed through a variable.
    pub indirect: bool,
    format: Option<String>,
    /// lower-cased key → value and origin.
    options: FxHashMap<String, Setting<'e>>,
    schema: bool,
    /// The schema that counts, once met on the way back from the terminal.
    schema_met: Option<Schema<'e>>,
    /// A format that is not in view may be set closer to the terminal than any that is.
    format_open: bool,
    /// The same for the options ([`Setting::sure`] of those further back).
    options_open: bool,
    complete: bool,
    /// `writeTo(table)` argument.
    write_to: Option<&'e Expr>,
}

/// A dict literal behind `**e`: inline, or a name bound once to a dict literal and
/// used nowhere else (so nothing can have mutated it).
fn splat_dict<'e>(model: &SemanticModel<'e>, e: &'e Expr) -> Option<&'e ast::ExprDict> {
    match e {
        Expr::Dict(d) => Some(d),
        Expr::Name(_) => {
            let (reached, _) = model.hop(e, Hops::DEFAULT)?;
            let [r] = reached[..] else { return None };
            if model.holder_uses(r.binding)?.count != 1 {
                return None;
            }
            match r.value? {
                Expr::Dict(d) => Some(d),
                _ => None,
            }
        }
        _ => None,
    }
}

impl<'e> Chain<'e> {
    /// The chain of a reader/writer call (`sc` on a `DataFrameReader`,
    /// `DataStreamReader`, `DataFrameWriter(V2)` or `DataStreamWriter`).
    pub fn read(model: &'e SemanticModel<'e>, sc: &SparkCall<'e>) -> Option<Self> {
        let class = sc.class();
        if !is_reader(class) && !is_writer(class) {
            return None;
        }
        let fresh = model.ty_of(sc.receiver).facts.fresh_builder;
        Some(Self::gather(
            model,
            class,
            fresh,
            sc.receiver,
            sc.method,
            sc.call,
        ))
    }

    /// The chain of the reader terminal `call` (`<receiver>.method(..)`) while the
    /// oracle infers that very call: `receiver` is what it already knows about the
    /// receiver, so nothing is inferred twice. `None` inside the walk of another chain:
    /// `r = r.load().option(..)` in a loop reaches itself, and a walk only asks for
    /// types, which do not depend on the settings.
    pub(crate) fn inferring(
        model: &'e SemanticModel<'e>,
        receiver: TypeInfo,
        method: &'e str,
        call: &'e ast::ExprCall,
    ) -> Option<Self> {
        if model.walking_builder.get() || !is_reader(receiver.ty) {
            return None;
        }
        let Expr::Attribute(a) = &*call.func else {
            return None;
        };
        let fresh = receiver.facts.fresh_builder;
        Some(Self::gather(
            model,
            receiver.ty,
            fresh,
            &a.value,
            method,
            call,
        ))
    }

    fn gather(
        model: &'e SemanticModel<'e>,
        class: Ty,
        fresh: bool,
        receiver: &'e Expr,
        method: &'e str,
        call: &'e ast::ExprCall,
    ) -> Self {
        let mut s = Chain::blank(model, class, method, call);
        s.terminal();
        s.walk(receiver);
        // The origin comes from the oracle: a builder not rooted at `spark.read` /
        // `df.write…` on every path may carry options set where it was built.
        if !fresh {
            s.out_of_view();
        }
        s
    }

    /// Nothing gathered yet.
    fn blank(
        model: &'e SemanticModel<'e>,
        class: Ty,
        method: &'e str,
        call: &'e ast::ExprCall,
    ) -> Self {
        Chain {
            model,
            class,
            method,
            call,
            calls: Vec::new(),
            df: None,
            v2: false,
            indirect: false,
            format: None,
            options: FxHashMap::default(),
            schema: false,
            schema_met: None,
            format_open: false,
            options_open: false,
            complete: true,
            write_to: None,
        }
    }

    /// The model the chain was read with.
    pub fn model(&self) -> &'e SemanticModel<'e> {
        self.model
    }

    /// The source/sink format, lower-cased: the terminal's name (`csv(..)`), its
    /// `format=` argument, or the `.format()`/`.using()` call closest to it; older provider
    /// and class names resolve to the short name ([`format_name`]).
    pub fn format(&self) -> Option<&str> {
        self.format.as_deref()
    }

    /// What a streaming query written through the chain does with its output, from
    /// [`Self::format`] ([`SinkKind::Stored`] when unknown).
    pub fn sink_kind(&self) -> SinkKind {
        self.format().map_or(SinkKind::Stored, sink_kind)
    }

    /// What one partition written through the chain becomes, from [`Self::format`]'s
    /// row ([`Format::lands`]); `None` when the format is unknown or has no row.
    pub fn lands(&self) -> Option<Lands> {
        self.format().and_then(lands)
    }

    /// The format of the files scanned, lower-cased: [`Self::format`], or for Auto
    /// Loader ([`AUTO_LOADER`]) the [`AUTO_LOADER_FORMAT_OPTION`] option's text (`None`
    /// when not a constant).
    pub fn scan_format(&self) -> Option<String> {
        match self.format() {
            Some(AUTO_LOADER) => self
                .text(AUTO_LOADER_FORMAT_OPTION)
                .map(|f| f.to_ascii_lowercase()),
            f => f.map(str::to_string),
        }
    }

    /// Whether option `key` (lower-case) is set.
    pub fn has(&self, key: &str) -> bool {
        self.options.contains_key(key)
    }

    /// The value expression of option `key` (lower-case).
    pub fn option(&self, key: &str) -> Option<&'e Expr> {
        self.options.get(key).and_then(|s| s.value)
    }

    /// Where setting `key` (lower-case) was written; `None` when not set.
    pub fn origin(&self, key: &str) -> Option<Origin> {
        self.options.get(key).map(|s| s.origin)
    }

    /// The value of terminal parameter `key` (lower-case, a [`params`] key) when the
    /// terminal is given it as an argument (`jdbc(url, t, predicates=[..])`); not an
    /// option or `properties` key of that name.
    pub fn argument(&self, key: &str) -> Option<&'e Expr> {
        self.options
            .get(key)
            .filter(|s| s.origin == Origin::Argument)
            .and_then(|s| s.value)
    }

    /// Whether setting `key` (lower-case) is set where Spark reads it: an
    /// argument-only parameter ([`Param::argument_only`] for the terminal, or for the
    /// method named after the chain's format: `format("jdbc")...load()`) only as the
    /// terminal's argument, any other key however it is written.
    pub fn in_effect(&self, key: &str) -> bool {
        let Some(s) = self.options.get(key) else {
            return false;
        };
        let only = argument_only(self.class, self.method, key)
            || self
                .format()
                .is_some_and(|f| argument_only(self.class, f, key));
        s.origin == Origin::Argument || !only
    }

    /// Every option set: lower-case key and value expression (`None`: no value).
    pub fn options(&self) -> impl Iterator<Item = (&str, Option<&'e Expr>)> + '_ {
        self.options.iter().map(|(k, s)| (k.as_str(), s.value))
    }

    /// Constant text of option `key` (`True` → `"true"`, a name bound to a constant).
    pub fn text(&self, key: &str) -> Option<String> {
        self.model.option_text(self.option(key)?)
    }

    /// Boolean value of option `key` (`True` / `"true"`, a name bound to one).
    pub fn flag(&self, key: &str) -> Option<bool> {
        self.model.constant(self.option(key)?)?.as_flag()
    }

    /// An explicit schema is set (`.schema(..)`, `schema=`, a positional schema, a
    /// `schema` option).
    pub fn has_schema(&self) -> bool {
        self.schema || self.has("schema")
    }

    /// A schema is given by a call or argument (`.schema(..)`, `schema=`, positional),
    /// not counting a `schema` option.
    pub fn schema_given(&self) -> bool {
        self.schema
    }

    /// The schema given by a call or argument, on every path. An opaque `**kwargs` is
    /// taken for options, not for a hidden `schema=`.
    pub fn schema(&self) -> Schema<'e> {
        self.schema_met.clone().unwrap_or(Schema::Absent)
    }

    /// The value of option `key` (lower-case) when it is surely the one Spark uses.
    fn sure(&self, key: &str) -> Option<&'e Expr> {
        self.options.get(key).filter(|s| s.sure)?.value
    }

    /// A batch read of one named file that cannot be split because a record spans lines
    /// (`multiLine` JSON): one task loads the whole document into its memory, so its rows
    /// fit in memory too. How many they are is not known: a document can be a long list.
    pub fn one_document(&self) -> bool {
        self.class == Ty::DataFrameReader
            && self.format() == Some("json")
            && self
                .sure("multiline")
                .and_then(|v| self.model.constant(v))
                .is_some_and(|c| c.as_flag() == Some(true))
            && self
                .sure("path")
                .and_then(|p| self.model.exact_text(p))
                .is_some_and(|p| {
                    p.to_ascii_lowercase().ends_with(".json") && !p.contains(['*', '?', '[', '{'])
                })
    }

    /// The query a batch read has a database run, as SQL text: `SELECT * FROM <table>`
    /// for the table name or parenthesised subquery of `jdbc(url, table)` / the
    /// `dbtable` option, or the text of the `query` option (Spark refuses both together,
    /// so it does not matter which one is read then). `None` when it is not known.
    ///
    /// Any format counts except those known to be no database (`csv`, `kafka` …): the
    /// warehouse connectors (snowflake, redshift, synapse, bigquery) use the same two
    /// option names for the same thing.
    pub fn relation(&self) -> Option<String> {
        if self.class != Ty::DataFrameReader
            || !matches!(self.method, "load" | "jdbc")
            || self.lands().is_some_and(|l| l != Lands::Connections)
        {
            return None;
        }
        if self.has("query") {
            return self.model.resolve_text(self.sure("query")?);
        }
        let table = self.model.resolve_text(self.sure("dbtable")?)?;
        Some(format!("SELECT * FROM {table}"))
    }

    /// The columns a read without a schema always has, from its format
    /// ([`FIXED_COLUMNS`]): kafka's `includeHeaders` adds one, a `basePath` adds the
    /// partition columns of the paths below it. `None` when the format has no fixed
    /// list, or a setting out of view may change it.
    pub fn fixed_columns(&self) -> Option<Vec<&'static str>> {
        if self.format_open || self.method == "table" || self.has("schema") {
            return None;
        }
        let format = self.format()?;
        let (_, columns) = FIXED_COLUMNS.iter().find(|(f, _)| *f == format)?;
        let mut columns = columns.to_vec();
        if format == "kafka" {
            let headers = match self.has("includeheaders") {
                true => self.sure("includeheaders").and_then(|e| {
                    let c = self.model.constant(e)?;
                    c.as_flag()
                })?,
                false if self.complete => false,
                false => return None,
            };
            if headers {
                columns.push("headers");
            }
        } else if self.has("basepath") {
            return None;
        }
        Some(columns)
    }

    /// Every setting is visible (no `**kwargs`, opaque option dicts, non-constant keys
    /// or separate configuring statements).
    pub fn complete(&self) -> bool {
        self.complete
    }

    /// The builder calls between the source and the terminal, closest to the terminal
    /// first.
    pub fn calls(&self) -> &[(&'e str, &'e ast::ExprCall)] {
        &self.calls
    }

    /// The expression naming the target: the `writeTo(..)` table, the terminal's
    /// target argument (`saveAsTable(name)`, `jdbc(url, table)`, `text(paths)`,
    /// `load(path)` …), else the `path` option, else for a `jdbc` format the `dbtable`
    /// option.
    pub fn target(&self) -> Option<&'e Expr> {
        if self.v2 {
            return self.write_to;
        }
        let c = self.call;
        let direct = match self.method {
            "saveAsTable" => call_arg(c, 0, "name"),
            "insertInto" | "toTable" | "table" => call_arg(c, 0, "tableName"),
            "jdbc" => call_arg(c, 1, "table"),
            "text" if self.class == Ty::DataFrameReader => call_arg(c, 0, "paths"),
            _ => call_arg(c, 0, "path"),
        };
        direct.or_else(|| self.option("path")).or_else(|| {
            (self.method != "jdbc" && self.format() == Some("jdbc"))
                .then(|| self.option("dbtable"))
                .flatten()
        })
    }

    /// The expression that sets the write mode, as given: the terminal's `mode`
    /// argument (`save(p, mode="append")`, `save(p, "delta", "append")`), else the
    /// `.mode()` call closest to the terminal. A `None` mode is not given (pyspark
    /// keeps the mode set before).
    pub fn mode_arg(&self) -> Option<&'e Expr> {
        let model = self.model;
        let at = params(self.class, self.method)
            .iter()
            .position(|p| p.key == "mode");
        let arg = match at {
            Some(i) => call_arg(self.call, i, "mode"),
            None => self
                .call
                .arguments
                .keywords
                .iter()
                .find(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == "mode"))
                .map(|k| &k.value),
        };
        if let Some(v) = arg.and_then(|a| model.given(a)) {
            return Some(v);
        }
        self.calls
            .iter()
            .filter(|(m, _)| *m == "mode")
            .find_map(|(_, c)| model.given_arg(c, 0, "saveMode"))
    }

    // ---------------------------------------------------------------- building

    fn set(&mut self, key: &str, value: Option<&'e Expr>, origin: Origin) {
        // Walking from the terminal backwards: the first value seen is the one Spark
        // uses (a later `.option(k, ..)` overrides an earlier one).
        let sure = !self.options_open;
        self.options
            .entry(key.to_ascii_lowercase())
            .or_insert(Setting {
                value,
                origin,
                sure,
            });
    }

    /// A schema argument (nothing written: not readable). The first one met counts.
    fn set_schema(&mut self, e: Option<&'e Expr>) {
        self.schema = true;
        self.meet_schema(e.map_or(Schema::Unknown, |e| Schema::Given(vec![e])));
    }

    fn meet_schema(&mut self, s: Schema<'e>) {
        self.schema_met.get_or_insert(s);
    }

    /// Code that is not in view may have configured the builder from here on back.
    fn out_of_view(&mut self) {
        self.complete = false;
        self.options_open = true;
        self.meet_schema(Schema::Unknown);
        self.format_open |= self.format.is_none();
    }

    /// A format argument (a string constant; `None` is not given).
    fn set_format(&mut self, e: Option<&'e Expr>) {
        if self.format.is_some() {
            return;
        }
        match e.and_then(|e| self.model.const_str(e)) {
            Some(f) => self.format = Some(format_name(f)),
            None => self.format_open |= e.is_none_or(|e| self.model.given(e).is_some()),
        }
    }

    /// Keys of a dict literal (`options(**{..})`, jdbc `properties`).
    fn dict(&mut self, d: &'e ast::ExprDict, strict: bool, origin: Origin) {
        for it in &d.items {
            match it.key.as_ref().and_then(|k| self.model.const_str(k)) {
                Some(k) => self.set(k, Some(&it.value), origin),
                None if strict => self.complete = false,
                None => {}
            }
        }
    }

    /// `**e` in an `options()` call or the terminal.
    fn splat(&mut self, e: &'e Expr) {
        match splat_dict(self.model, e) {
            Some(d) => self.dict(d, true, Origin::Option),
            None => self.complete = false,
        }
    }

    fn terminal(&mut self) {
        let model = self.model;
        let (c, m, class) = (self.call, self.method, self.class);
        if let Some(f) = format_method(m) {
            self.format = Some(f.name.to_string());
        }
        let ps = params(class, m);
        let mut used: Vec<&str> = Vec::new();
        for (i, p) in ps.iter().enumerate() {
            let p = p.key;
            let kw = keyword(class, m, p);
            let Some(v) = call_arg(c, i, kw) else {
                continue;
            };
            used.push(kw);
            match p {
                "format" => self.set_format(Some(v)),
                "schema" => {
                    if model.given(v).is_some() {
                        self.set_schema(Some(v));
                    }
                }
                "target" | "mode" | "overwrite" | "partitionby" | "outputmode" | "queryname" => {}
                "properties" => {
                    // An opaque properties value (a parameter, a call) may hold any
                    // option.
                    let (values, complete) = model.known_values(v, Hops::DEFAULT);
                    self.complete &= complete;
                    for (p, _) in values {
                        match p {
                            Expr::Dict(d) => self.dict(d, true, Origin::Properties),
                            Expr::NoneLiteral(_) => {}
                            _ => self.complete = false,
                        }
                    }
                }
                // pyspark drops terminal arguments that are `None` (`_set_opts`;
                // `jdbc(column=None)` reads on one connection): not given.
                key => {
                    if model.given(v).is_some() {
                        self.set(key, Some(v), Origin::Argument);
                    }
                }
            }
        }
        for k in &c.arguments.keywords {
            match &k.arg {
                None => self.splat(&k.value),
                Some(a) if used.contains(&a.as_str()) => {}
                Some(a) => match a.as_str() {
                    "schema" => {
                        if model.given(&k.value).is_some() {
                            self.set_schema(Some(&k.value));
                        }
                    }
                    "format" => self.set_format(Some(&k.value)),
                    other => {
                        if model.given(&k.value).is_some() {
                            self.set(other, Some(&k.value), Origin::Option);
                        }
                    }
                },
            }
        }
    }

    /// One builder call on the chain.
    fn builder(&mut self, m: &'e str, c: &'e ast::ExprCall) {
        self.calls.push((m, c));
        match m {
            "format" | "using" => self.set_format(format_arg(self.class, m, c)),
            "schema" => self.set_schema(call_arg(c, 0, "schema")),
            "option" => match call_arg(c, 0, "key") {
                Some(k) => match self.model.const_str(k) {
                    Some(k) => self.set(k, call_arg(c, 1, "value"), Origin::Option),
                    None => self.complete = false,
                },
                None => self.complete = false,
            },
            "options" => {
                if !c.arguments.args.is_empty() {
                    self.complete = false;
                }
                for k in &c.arguments.keywords {
                    match &k.arg {
                        None => self.splat(&k.value),
                        Some(a) => self.set(a.as_str(), Some(&k.value), Origin::Option),
                    }
                }
            }
            _ => {}
        }
    }

    /// Walk the builder chain backwards from `e`, gathering its builder calls: the
    /// chain module's walk ([`SemanticModel::chain`], builder budget) with the builder
    /// calls as steps. A name is followed to every binding reaching it: one binding
    /// continues the chain, several are read one by one and merged ([`Chain::merge`]).
    /// Whether the chain starts at a fresh builder is the oracle's answer
    /// ([`Chain::read`]), not the walk's.
    fn walk(&mut self, e: &'e Expr) {
        let model = self.model;
        let writer = is_writer(self.class);
        let walk = Walk {
            budget: Budget::Bindings,
            if_arms: true,
            unknown: Unknown::EndAll,
        };
        let outer = model.walking_builder.replace(true);
        let tree = model.chain(e, walk, &mut |e| {
            if writer && model.handle_step(e, WRITER_HANDLES).is_some() {
                return None;
            }
            if let Expr::Attribute(a) = e
                && !writer
                && matches!(a.attr.as_str(), "read" | "readStream")
            {
                return None;
            }
            let (_, recv, _) = method_call(e)?;
            let rt = model.ty_of(recv).ty;
            (if writer { is_writer(rt) } else { is_reader(rt) }).then_some(recv)
        });
        model.walking_builder.set(outer);
        self.fold(&tree);
    }

    /// Read one walked chain: its builder calls, then where it ends.
    fn fold(&mut self, t: &Tree<'e>) {
        for &s in &t.steps {
            let (c, _, m) = method_call(s).expect("a builder step is a method call");
            self.builder(m, c);
        }
        match &t.end {
            End::Root(e) => self.root(e),
            // A cycle (`r = r.option(k, v)` in a loop), a parameter or loop target, an
            // unbound name or a chain too long to follow: the calls that configured it
            // are not in view.
            End::Unknown(_) => self.out_of_view(),
            End::Arms(arms) => {
                // `spark.read.format("csv") if c else spark.read.format("json")`
                self.indirect = true;
                let paths = arms.iter().map(|t| self.path_of(t)).collect();
                self.merge(paths);
            }
            End::Names(n, bs) => {
                self.indirect = true;
                // Builders mutate in place: `reader.option(k, v)` as a separate
                // statement also configures this reader.
                for &(b, _) in bs {
                    self.configured_apart(b, n);
                }
                if let [(_, t)] = &bs[..] {
                    self.fold(t);
                    return;
                }
                // Bound on several paths (`if a: r = spark.read.format("csv") else:
                // ...`): read each path on its own and keep what they agree on.
                let paths = bs.iter().map(|(_, t)| self.path_of(t)).collect();
                self.merge(paths);
            }
        }
    }

    /// Take in what separate statements do to the builder `b` holds, reached here
    /// through the name `n`.
    fn configured_apart(&mut self, b: BindingId, n: &ExprName) {
        let Some(uses) = self.model.holder_uses(b) else {
            return self.out_of_view();
        };
        for (at, method) in uses.configs {
            if at == n.range.start() {
                continue;
            }
            self.complete = false;
            match method {
                "schema" => self.meet_schema(Schema::Unknown),
                "format" => self.format_open |= self.format.is_none(),
                _ => self.options_open = true,
            }
        }
    }

    fn path_of(&self, t: &Tree<'e>) -> Chain<'e> {
        // One path of a name bound on several paths.
        let mut p = Chain::blank(self.model, self.class, self.method, self.call);
        p.fold(t);
        p
    }

    /// Where the builder calls start: the frame of a writer, a fresh reader, or
    /// something not in view.
    fn root(&mut self, e: &'e Expr) {
        let model = self.model;
        let writer = is_writer(self.class);
        if writer && let Some((kind, frame)) = model.handle_step(e, WRITER_HANDLES) {
            self.df = Some(frame);
            if kind == Kind::WriteTo
                && let Expr::Call(c) = e
            {
                self.v2 = true;
                self.write_to = call_arg(c, 0, "table");
            }
            return;
        }
        if let Expr::Attribute(a) = e
            && !writer
            && matches!(a.attr.as_str(), "read" | "readStream")
        {
            return; // `spark.read` / `spark.readStream`: a fresh reader
        }
        // Built by something we cannot see (a helper's return value, an attribute).
        self.out_of_view();
    }

    /// Merge the pictures of the paths reaching a name into this one (whose terminal
    /// side is already gathered and takes precedence): a format or option value
    /// counts only when every path agrees; an option set on some paths only is set
    /// with an unknown value; a schema on any path counts; complete only if every
    /// path is. Writers whose paths differ in anything but options / format /
    /// schema (mode, partitioning, the source DataFrame, `writeTo` table) stay
    /// unanalysed: incomplete, nothing gathered. Expressions agree when they are the
    /// same expression (layout, quoting and parentheses aside); an option's value must
    /// also read the same bindings (`q = ..; r = r.option("query", q)` in both arms).
    fn merge(&mut self, paths: Vec<Chain<'e>>) {
        let same = |a: Option<&Expr>, b: Option<&Expr>| {
            a.map(ComparableExpr::from) == b.map(ComparableExpr::from)
        };
        let model = self.model;
        let bindings = |e: Option<&'e Expr>| -> Vec<&'e [BindingId]> {
            let mut names = Vec::new();
            if let Some(e) = e {
                collect_names(e, &mut names);
            }
            names.into_iter().map(|n| model.reaching(n)).collect()
        };
        let shape = |p: &Chain<'e>| {
            let calls: Vec<_> = p
                .calls
                .iter()
                .filter(|(m, _)| {
                    !matches!(*m, "option" | "options" | "format" | "using" | "schema")
                })
                .map(|(m, c)| {
                    let args: Vec<ComparableExpr> =
                        c.arguments.args.iter().map(ComparableExpr::from).collect();
                    let kws: Vec<(Option<&str>, ComparableExpr)> = c
                        .arguments
                        .keywords
                        .iter()
                        .map(|k| (k.arg.as_ref().map(|a| a.as_str()), (&k.value).into()))
                        .collect();
                    (*m, args, kws)
                })
                .collect();
            (
                calls,
                p.df.map(ComparableExpr::from),
                p.v2,
                p.write_to.map(ComparableExpr::from),
            )
        };
        let first = &paths[0];
        if is_writer(self.class) && paths[1..].iter().any(|p| shape(p) != shape(first)) {
            self.out_of_view();
            return;
        }
        let agreed_format = paths[1..]
            .iter()
            .all(|p| p.format == first.format)
            .then(|| first.format.clone())
            .flatten();
        if self.format.is_none() {
            self.format_open |= paths
                .iter()
                .any(|p| p.format_open || p.format != first.format);
            self.format = agreed_format;
        }
        let mut keys: Vec<&String> = paths.iter().flat_map(|p| p.options.keys()).collect();
        keys.sort();
        keys.dedup();
        for k in keys {
            let s0 = paths.iter().find_map(|p| p.options.get(k)).copied();
            let v0 = first.options.get(k).and_then(|s| s.value);
            let agreed = paths.iter().all(|p| {
                p.options
                    .get(k)
                    .is_some_and(|s| same(s.value, v0) && bindings(s.value) == bindings(v0))
            });
            let sure = !self.options_open
                && paths
                    .iter()
                    .all(|p| p.options.get(k).is_some_and(|s| s.sure));
            // A path is builder calls only: every setting on it is an option.
            let origin = s0.map_or(Origin::Option, |s| s.origin);
            self.options.entry(k.clone()).or_insert(Setting {
                value: if agreed { v0 } else { None },
                origin,
                sure,
            });
        }
        self.schema |= paths.iter().any(|p| p.schema);
        // Every path gives one, or none does.
        if paths.iter().any(|p| p.schema_met.is_some()) {
            let mut given = Vec::new();
            let all = paths.iter().all(|p| match &p.schema_met {
                Some(Schema::Given(es)) => {
                    for e in es {
                        if !given.iter().any(|g: &&Expr| g.range() == e.range()) {
                            given.push(*e);
                        }
                    }
                    true
                }
                _ => false,
            });
            self.meet_schema(if all {
                Schema::Given(given)
            } else {
                Schema::Unknown
            });
        }
        self.complete &= paths.iter().all(|p| p.complete);
        self.calls.extend(first.calls.iter().copied());
        if self.df.is_none() {
            self.df = first.df;
            self.v2 = first.v2;
            self.write_to = first.write_to;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_python_ast::Stmt;
    use ruff_text_size::TextSize;

    #[test]
    fn format_table() {
        let names = |p: fn(&Format) -> bool| -> Vec<&str> {
            FORMATS.iter().filter(|f| p(f)).map(|f| f.name).collect()
        };
        assert_eq!(names(|f| f.costly), ["csv", "json", "xml", "jdbc"]);
        assert_eq!(
            names(|f| f.file_based),
            ["csv", "json", "parquet", "orc", "xml", "text", "avro"]
        );
        assert_eq!(
            names(|f| f.method),
            [
                "csv", "json", "parquet", "orc", "xml", "text", "jdbc", "avro"
            ]
        );
        assert!(costly_format("CSV") && !costly_format("delta") && !costly_format("parquet"));
        assert_eq!(names(|f| f.sink == SinkKind::Debug), ["console", "memory"]);
        assert_eq!(names(|f| f.sink == SinkKind::Benchmark), ["noop"]);
        assert!(
            FORMATS
                .iter()
                .all(|f| f.sink == SinkKind::Stored || !(f.method || f.file_based || f.costly))
        );
        assert_eq!(sink_kind("Console"), SinkKind::Debug);
        assert_eq!(sink_kind("delta"), SinkKind::Stored);
        assert_eq!(names(|f| f.lands == Lands::Connections), ["jdbc"]);
        assert_eq!(names(|f| f.lands == Lands::Producers), ["kafka"]);
        assert_eq!(
            names(|f| f.lands == Lands::Nothing),
            ["console", "memory", "noop"]
        );
        // (nothing is written to a source that keeps nothing)
        assert!(
            FORMATS
                .iter()
                .filter(|f| f.replays)
                .all(|f| (f.lands == Lands::Files) == f.file_based)
        );
        assert_eq!(
            names(|f| !f.replays),
            ["socket", "rate", "rate-micro-batch"]
        );
        assert!(!replays("Rate") && replays("kafka") && replays("delta"));
        for f in ["socket", "rate", "rate-micro-batch"] {
            assert_eq!(sink_kind(f), SinkKind::Stored);
            assert!(format_method(f).is_none() && !file_format(f) && !costly_format(f));
        }
        assert!(table_format("Delta") && table_format("iceberg") && !table_format("parquet"));
        assert!(
            FORMATS
                .iter()
                .all(|f| (f.lands == Lands::Nothing) == (f.sink != SinkKind::Stored))
        );
        assert_eq!(lands("KAFKA"), Some(Lands::Producers));
        assert_eq!(lands("delta"), None);
        // the kafka row answers every other question like a format without a row
        let kafka = format("kafka").unwrap();
        assert!(!kafka.method && !kafka.file_based && !kafka.costly);
        assert_eq!(kafka.sink, SinkKind::Stored);
        assert!(
            format_method("kafka").is_none() && !file_format("kafka") && !costly_format("kafka")
        );
        assert!(is_read_terminal("load") && is_read_terminal("table") && is_read_terminal("avro"));
        assert!(!is_read_terminal("format") && !is_read_terminal("save"));
    }

    /// Read the chain of the last statement's call (`f` of it).
    fn with_chain<T>(body: &str, f: impl FnOnce(&Chain) -> T) -> T {
        let src = format!(
            "from pyspark.sql import SparkSession\nspark = SparkSession.builder.getOrCreate()\ndf = spark.table('t')\nurl = 'jdbc:x'\nP = ['a=1']\n{body}\n"
        );
        let module = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &module,
            TextSize::of(src.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let Some(Stmt::Expr(last)) = module.body.last() else {
            panic!("{body}: last statement is no expression");
        };
        let sc = model.spark_call(&last.value).expect(body);
        let chain = Chain::read(&model, &sc).expect(body);
        f(&chain)
    }

    /// The params table marks the parameters Spark has no option for.
    #[test]
    fn argument_only_params() {
        let marked: Vec<(Ty, &str, &str)> = [
            (Ty::DataFrameReader, "jdbc"),
            (Ty::DataFrameWriter, "jdbc"),
            (Ty::DataFrameReader, "load"),
            (Ty::DataFrameWriter, "save"),
            (Ty::DataStreamWriter, "start"),
        ]
        .into_iter()
        .flat_map(|(t, m)| {
            params(t, m)
                .iter()
                .filter(|p| p.argument_only)
                .map(move |p| (t, m, p.key))
        })
        .collect();
        assert_eq!(marked, [(Ty::DataFrameReader, "jdbc", "predicates")]);
        let jdbc = params(Ty::DataFrameReader, "jdbc");
        assert_eq!(jdbc.iter().position(|p| p.key == "predicates"), Some(6));
        assert!(argument_only(Ty::DataFrameReader, "jdbc", "predicates"));
        assert!(!argument_only(
            Ty::DataFrameReader,
            "jdbc",
            "partitioncolumn"
        ));
    }

    /// (statement, key, origin, set where Spark reads it): where each setting was
    /// written, and whether an argument-only parameter takes effect.
    #[test]
    fn origins() {
        use Origin as O;
        type Row<'a> = (&'a str, &'a str, Option<Origin>, bool);
        let rows: &[Row] = &[
            // builder options, terminal parameters, a terminal keyword forwarded as an
            // option, the jdbc properties dict
            (
                "spark.read.option('header', True).csv('/p')",
                "header",
                Some(O::Option),
                true,
            ),
            (
                "spark.read.options(sep=';').csv('/p')",
                "sep",
                Some(O::Option),
                true,
            ),
            (
                "spark.read.options(**{'sep': ';'}).csv('/p')",
                "sep",
                Some(O::Option),
                true,
            ),
            ("spark.read.csv('/p')", "path", Some(O::Argument), true),
            (
                "spark.read.load('/p', header=True)",
                "header",
                Some(O::Option),
                true,
            ),
            (
                "spark.read.load('/p', **{'header': True})",
                "header",
                Some(O::Option),
                true,
            ),
            (
                "spark.read.jdbc(url, 't', column='id', lowerBound=0, upperBound=9, numPartitions=4)",
                "partitioncolumn",
                Some(O::Argument),
                true,
            ),
            (
                "spark.read.jdbc(url, 't', properties={'user': 'u'})",
                "user",
                Some(O::Properties),
                true,
            ),
            (
                "spark.read.format('jdbc').option('partitionColumn', 'id').load()",
                "partitioncolumn",
                Some(O::Option),
                true,
            ),
            // predicates: only the jdbc() argument takes effect (positional, keyword,
            // a constant); `None` is not given
            (
                "spark.read.jdbc(url, 't', predicates=P)",
                "predicates",
                Some(O::Argument),
                true,
            ),
            (
                "spark.read.jdbc(url, 't', None, None, None, None, ['a=1'])",
                "predicates",
                Some(O::Argument),
                true,
            ),
            (
                "spark.read.jdbc(url, 't', predicates=None)",
                "predicates",
                None,
                false,
            ),
            (
                "spark.read.option('predicates', 'a=1').jdbc(url, 't')",
                "predicates",
                Some(O::Option),
                false,
            ),
            (
                "spark.read.options(predicates=P).jdbc(url, 't', predicates=None)",
                "predicates",
                Some(O::Option),
                false,
            ),
            (
                "spark.read.jdbc(url, 't', properties={'predicates': 'a=1'})",
                "predicates",
                Some(O::Properties),
                false,
            ),
            (
                "spark.read.format('jdbc').option('predicates', 'a=1').load()",
                "predicates",
                Some(O::Option),
                false,
            ),
            (
                "spark.read.load(format='jdbc', url=url, dbtable='t', predicates='a=1')",
                "predicates",
                Some(O::Option),
                false,
            ),
            // the argument wins over an option set before it
            (
                "spark.read.option('predicates', 'x').jdbc(url, 't', predicates=P)",
                "predicates",
                Some(O::Argument),
                true,
            ),
            // a name bound on several paths: builder options
            (
                "if df:\n    r = spark.read.option('a', 1)\nelse:\n    r = spark.read\nr.csv('/p')",
                "a",
                Some(O::Option),
                true,
            ),
        ];
        let mut bad = Vec::new();
        for &(body, key, origin, effect) in rows {
            let got = with_chain(body, |c| {
                (c.origin(key), c.in_effect(key), c.argument(key).is_some())
            });
            let want = (origin, effect, origin == Some(O::Argument));
            if got != want {
                bad.push(format!("{body}: got {got:?}, want {want:?}"));
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    /// (statement, the query a database runs, the schemas given, the fixed columns), `?`
    /// when not known, `-` for no schema: what the oracle asks a chain.
    #[test]
    fn oracle_questions() {
        const KAFKA: &str = "key value topic partition offset timestamp timestampType";
        const HEADERS: &str = "key value topic partition offset timestamp timestampType headers";
        let rows: &[(&str, &str, &str, &str)] = &[
            // the relation: argument, options, a dict, any spelling of the key
            ("spark.read.jdbc(url, 't')", "SELECT * FROM t", "-", "?"),
            (
                "spark.read.jdbc(url, table=Q)",
                "SELECT * FROM (SELECT 1) q",
                "-",
                "?",
            ),
            (
                "spark.read.format('jdbc').option('DbTable', Q).load()",
                "SELECT * FROM (SELECT 1) q",
                "-",
                "?",
            ),
            (
                "spark.read.format('jdbc').option(KEY, 't').load()",
                "SELECT * FROM t",
                "-",
                "?",
            ),
            (
                "spark.read.format('jdbc').options(dbtable='t').load()",
                "SELECT * FROM t",
                "-",
                "?",
            ),
            (
                "spark.read.format('jdbc').options(**{'dbtable': 't'}).load()",
                "SELECT * FROM t",
                "-",
                "?",
            ),
            (
                "spark.read.format('jdbc').options(**OPTS).load()",
                "SELECT * FROM t",
                "-",
                "?",
            ),
            (
                "spark.read.format('jdbc').load(dbtable='t')",
                "SELECT * FROM t",
                "-",
                "?",
            ),
            (
                "spark.read.format('jdbc').option('query', 'SELECT 1').load()",
                "SELECT 1",
                "-",
                "?",
            ),
            // another connector, an unknown format; a format that is no database
            (
                "spark.read.format('snowflake').option('query', 'SELECT 1').load()",
                "SELECT 1",
                "-",
                "?",
            ),
            (
                "spark.read.format(url).option('dbtable', 't').load()",
                "SELECT * FROM t",
                "-",
                "?",
            ),
            (
                "spark.read.format('csv').option('dbtable', 't').load()",
                "?",
                "-",
                "?",
            ),
            (
                "spark.read.format('jdbc').option('dbtable', 't').csv('p')",
                "?",
                "-",
                "?",
            ),
            (
                "spark.readStream.format('x').option('dbtable', 't').load()",
                "?",
                "-",
                "?",
            ),
            // the last value wins, also when it cannot be read
            (
                "spark.read.format('jdbc').option('dbtable', 'a').option('dbtable', 't').load()",
                "SELECT * FROM t",
                "-",
                "?",
            ),
            (
                "spark.read.format('jdbc').option('dbtable', 't').option('dbtable', f()).load()",
                "?",
                "-",
                "?",
            ),
            (
                "spark.read.format('jdbc').option('dbtable', 't').option('query', 'SELECT 1').load()",
                "SELECT 1",
                "-",
                "?",
            ),
            // options that cannot be read do not repeat one that is written out
            (
                "spark.read.format('jdbc').options(**f()).option('dbtable', 't').load()",
                "SELECT * FROM t",
                "-",
                "?",
            ),
            (
                "spark.read.format('jdbc').option('dbtable', 't').options(**f()).load()",
                "SELECT * FROM t",
                "-",
                "?",
            ),
            (
                "spark.read.format('jdbc').option('dbtable', 't').option(f(), 1).load()",
                "SELECT * FROM t",
                "-",
                "?",
            ),
            (
                "spark.read.format('jdbc').option('dbtable', 't').load(**f())",
                "SELECT * FROM t",
                "-",
                "?",
            ),
            (
                "spark.read.jdbc(url, 't', properties=f())",
                "SELECT * FROM t",
                "-",
                "?",
            ),
            // through a name
            (
                "r = spark.read.format('jdbc').option('dbtable', 't')\nr.load()",
                "SELECT * FROM t",
                "-",
                "?",
            ),
            (
                "r = spark.read.format('jdbc').option('dbtable', 't')\nr.option('dbtable', 'u')\nr.load()",
                "?",
                "-",
                "?",
            ),
            (
                "r = spark.read.format('jdbc')\nr.option('url', url)\nr.option('dbtable', 't').load()",
                "SELECT * FROM t",
                "-",
                "?",
            ),
            // several paths
            (
                "r = spark.read.option('dbtable', 't') if df else spark.read.option('dbtable', 't')\nr.load()",
                "SELECT * FROM t",
                "-",
                "?",
            ),
            (
                "r = spark.read.option('dbtable', 't')\nif df:\n    r = r.option('dbtable', 'u')\nr.load()",
                "?",
                "-",
                "?",
            ),
            (
                "r = spark.read\nif df:\n    r = r.option('dbtable', 't')\nr.load()",
                "?",
                "-",
                "?",
            ),
            (
                "if df:\n    q = 't'\n    r = spark.read.option('dbtable', q)\nelse:\n    q = 'u'\n    r = spark.read.option('dbtable', q)\nr.load()",
                "?",
                "-",
                "?",
            ),
            (
                "r = spark.read.option('dbtable', 't')\nfor k in P:\n    r = r.option(k, 1)\nr.load()",
                "?",
                "?",
                "?",
            ),
            // the schema: argument or call, by position or keyword; the closest one
            ("spark.read.schema(S).csv('p')", "?", "S", "?"),
            ("spark.read.csv('p', S)", "?", "S", "?"),
            ("spark.read.load('p', 'csv', S)", "?", "S", "?"),
            (
                "spark.read.load('p', format='csv', schema=S)",
                "?",
                "S",
                "?",
            ),
            ("spark.read.schema(S).json('p', schema=T)", "?", "T", "?"),
            ("spark.read.schema(S).json('p', schema=None)", "?", "S", "?"),
            (
                "spark.read.schema(S).options(**f()).csv('p')",
                "?",
                "S",
                "?",
            ),
            ("r = spark.read.schema(S)\nr.csv('p')", "?", "S", "?"),
            (
                "r = spark.read.schema(S)\nr.option('sep', ';')\nr.csv('p')",
                "?",
                "S",
                "?",
            ),
            (
                "r = spark.read.schema(S)\nr.schema(T)\nr.csv('p')",
                "?",
                "?",
                "?",
            ),
            (
                "r = spark.read.schema(S) if df else spark.read.schema(T)\nr.csv('p')",
                "?",
                "S T",
                "?",
            ),
            (
                "r = spark.read.schema(S) if df else spark.read\nr.csv('p')",
                "?",
                "?",
                "?",
            ),
            // fixed columns
            ("spark.read.text('p')", "?", "-", "value"),
            ("spark.read.load('p', 'text')", "?", "-", "value"),
            (
                "spark.read.format('org.apache.spark.sql.execution.datasources.text.TextFileFormat').load('p')",
                "?",
                "-",
                "value",
            ),
            ("spark.read.options(**f()).text('p')", "?", "-", "value"),
            (
                "spark.read.option('basePath', '/d').text('/d/k=1')",
                "?",
                "-",
                "?",
            ),
            (
                "spark.read.format('binaryFile').load('p')",
                "?",
                "-",
                "path modificationTime length content",
            ),
            (
                "spark.readStream.format('rate').load()",
                "?",
                "-",
                "timestamp value",
            ),
            ("spark.read.csv('p')", "?", "-", "?"),
            (
                "spark.read.format('text').format(f()).load('p')",
                "?",
                "-",
                "?",
            ),
            (
                "r = spark.read.format('text')\nr.format('csv')\nr.load('p')",
                "?",
                "-",
                "?",
            ),
            ("spark.readStream.format('kafka').load()", "?", "-", KAFKA),
            (
                "spark.read.format('kafka').option(HEAD, 'true').load()",
                "?",
                "-",
                HEADERS,
            ),
            (
                "spark.read.format('kafka').options(includeHeaders=False).load()",
                "?",
                "-",
                KAFKA,
            ),
            (
                "spark.read.format('kafka').option('includeHeaders', f()).load()",
                "?",
                "-",
                "?",
            ),
            (
                "spark.read.format('kafka').option(HEAD, True).options(**f()).load()",
                "?",
                "-",
                HEADERS,
            ),
            (
                "spark.read.format('kafka').options(**f()).load()",
                "?",
                "-",
                "?",
            ),
            (
                "r = spark.read.format('kafka')\nr.option('includeHeaders', 'true')\nr.load()",
                "?",
                "-",
                "?",
            ),
        ];
        let setup = "Q = '(SELECT 1) q'\nKEY = 'dbtable'\nHEAD = 'includeHeaders'\nOPTS = {'url': url, 'dbtable': 't'}\nS = 'a int'\nT = 'b int'";
        let mut bad = Vec::new();
        for (body, relation, schema, columns) in rows {
            let got = with_chain(&format!("{setup}\n{body}"), |c| {
                let schema = match c.schema() {
                    Schema::Absent => "-".to_string(),
                    Schema::Unknown => "?".to_string(),
                    Schema::Given(es) => es
                        .iter()
                        .map(|e| e.as_name_expr().expect("a name").id.as_str())
                        .collect::<Vec<_>>()
                        .join(" "),
                };
                let columns = c.fixed_columns().map(|c| c.join(" "));
                (
                    c.relation().unwrap_or("?".to_string()),
                    schema,
                    columns.unwrap_or("?".to_string()),
                )
            });
            if (got.0.as_str(), got.1.as_str(), got.2.as_str()) != (*relation, *schema, *columns) {
                bad.push(format!("{body}: got {got:?}"));
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    /// Chains that reach themselves, and a builder configured under many `if`s (twice
    /// as many paths after each): read in bounded time and depth, nothing guessed.
    #[test]
    fn bounded() {
        for body in [
            "r = spark.read\nfor i in P:\n    r = r.load().option('dbtable', 't')\n    r.load()\nr.load()",
            "from pyspark.sql.functions import broadcast\nr = spark.read\nwhile df:\n    r = broadcast(r.load()).option('dbtable', 't')\nr.load()",
            "r = spark.read\nwhile df:\n    r = r.schema(r.load('p').schema)\nr.load()",
        ] {
            assert_eq!(with_chain(body, |c| c.relation()), None, "{body}");
        }
        let ifs: String = (0..40)
            .map(|i| format!("if df:\n    r = r.option('k{i}', {i})\n"))
            .collect();
        let body = format!("r = spark.read.format('jdbc').option('dbtable', 't')\n{ifs}r.load()");
        with_chain(&body, |c| {
            assert!(!c.complete());
            assert_eq!(c.relation(), None);
        });
    }

    /// (statement, chain format, scanned format, plan behind it expensive): every way
    /// a reader/writer chain names its format, read by [`Chain::read`] and asked by the
    /// plan cost ([`SemanticModel::rerun`], readers only).
    #[test]
    fn spellings() {
        type Row<'a> = (&'a str, Option<&'a str>, Option<&'a str>, Option<bool>);
        let rows: &[Row] = &[
            // format-named terminals
            ("spark.read.csv('/p')", Some("csv"), Some("csv"), Some(true)),
            (
                "spark.read.parquet('/p')",
                Some("parquet"),
                Some("parquet"),
                Some(false),
            ),
            (
                "spark.read.jdbc(url, 't')",
                Some("jdbc"),
                Some("jdbc"),
                Some(true),
            ),
            // format(..) builder: positional, any case, a constant name
            (
                "spark.read.format('CSV').load('/p')",
                Some("csv"),
                Some("csv"),
                Some(true),
            ),
            (
                "spark.read.format(FMT).load('/p')",
                Some("csv"),
                Some("csv"),
                Some(true),
            ),
            (
                "spark.read.format('delta').load('/p')",
                Some("delta"),
                Some("delta"),
                Some(false),
            ),
            // older provider and class names resolve to the short name
            (
                "spark.read.format('com.databricks.spark.csv').load('/p')",
                Some("csv"),
                Some("csv"),
                Some(true),
            ),
            (
                "spark.read.format('org.apache.spark.sql.json').load('/p')",
                Some("json"),
                Some("json"),
                Some(true),
            ),
            (
                "spark.read.format('com.databricks.spark.xml').load('/p')",
                Some("xml"),
                Some("xml"),
                Some(true),
            ),
            (
                "spark.read.format('org.apache.spark.sql.execution.datasources.parquet.ParquetFileFormat').load('/p')",
                Some("parquet"),
                Some("parquet"),
                Some(false),
            ),
            (
                "spark.read.load('/p', format='com.databricks.spark.avro')",
                Some("avro"),
                Some("avro"),
                Some(false),
            ),
            // a third-party provider keeps its name
            (
                "spark.read.format('com.example.Source').load('/p')",
                Some("com.example.source"),
                Some("com.example.source"),
                Some(false),
            ),
            // format(source=..): the keyword spelling
            (
                "spark.read.format(source='csv').load('/p')",
                Some("csv"),
                Some("csv"),
                Some(true),
            ),
            // the terminal's format argument, keyword or positional; `None` is not given
            (
                "spark.read.load('/p', format='csv')",
                Some("csv"),
                Some("csv"),
                Some(true),
            ),
            (
                "spark.read.load('/p', 'json')",
                Some("json"),
                Some("json"),
                Some(true),
            ),
            (
                "spark.read.load('/p', format=None)",
                None,
                None,
                Some(false),
            ),
            // the terminal's argument wins over the builder for the chain; the plan cost
            // is asked per step, so the costly builder step still counts
            (
                "spark.read.format('json').load('/p', format='parquet')",
                Some("parquet"),
                Some("parquet"),
                Some(true),
            ),
            // a format-named terminal wins over every other spelling
            (
                "spark.read.format('json').csv('/p')",
                Some("csv"),
                Some("csv"),
                Some(true),
            ),
            // through a name
            (
                "r = spark.read.format('csv')\nr.load('/p')",
                Some("csv"),
                Some("csv"),
                Some(true),
            ),
            // Auto Loader: the files' format is an option
            (
                "spark.readStream.format('cloudFiles').option('cloudFiles.format', 'JSON').load('/p')",
                Some("cloudfiles"),
                Some("json"),
                None,
            ),
            (
                "spark.readStream.format('cloudFiles').load('/p')",
                Some("cloudfiles"),
                None,
                None,
            ),
            (
                "spark.readStream.format(source='csv').load('/p')",
                Some("csv"),
                Some("csv"),
                None,
            ),
            // writers
            (
                "df.write.format('delta').save('/p')",
                Some("delta"),
                Some("delta"),
                None,
            ),
            (
                "df.write.format(source='delta').save('/p')",
                Some("delta"),
                Some("delta"),
                None,
            ),
            (
                "df.write.save('/p', format='parquet')",
                Some("parquet"),
                Some("parquet"),
                None,
            ),
            (
                "df.write.saveAsTable('t', 'delta')",
                Some("delta"),
                Some("delta"),
                None,
            ),
            (
                "df.write.parquet('/p')",
                Some("parquet"),
                Some("parquet"),
                None,
            ),
            (
                "df.writeTo('t').using('delta').create()",
                Some("delta"),
                Some("delta"),
                None,
            ),
            (
                "df.writeTo('t').using(provider='delta').create()",
                Some("delta"),
                Some("delta"),
                None,
            ),
            (
                "df.writeStream.start('/p', format='parquet')",
                Some("parquet"),
                Some("parquet"),
                None,
            ),
        ];
        let mut bad = Vec::new();
        for &(body, format, scan, expensive) in rows {
            let src = format!(
                "from pyspark.sql import SparkSession\nspark = SparkSession.builder.getOrCreate()\ndf = spark.table('t')\nurl = 'jdbc:x'\nFMT = 'csv'\n{body}\n"
            );
            let module = ruff_python_parser::parse_module(&src)
                .expect("valid test source")
                .into_syntax();
            let model = build_model(
                &module,
                TextSize::of(src.as_str()),
                SemanticOptions::default(),
                &NoSummaries,
            );
            let Some(Stmt::Expr(last)) = module.body.last() else {
                panic!("{body}: last statement is no expression");
            };
            let e = &*last.value;
            let sc = model.spark_call(e).expect(body);
            let chain = Chain::read(&model, &sc).expect(body);
            let got = (
                chain.format().map(str::to_string),
                chain.scan_format(),
                matches!(sc.class(), Ty::DataFrameReader | Ty::DataStreamReader)
                    .then(|| model.rerun(e).is_some())
                    .filter(|_| sc.class() == Ty::DataFrameReader),
            );
            let want = (
                format.map(str::to_string),
                scan.map(str::to_string),
                expensive,
            );
            if got != want {
                bad.push(format!("{body}: got {got:?}, want {want:?}"));
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }
}
