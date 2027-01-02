//! Where data comes from: ONE table from an origin call (a session or context
//! method, a pandas-on-Spark function or class, another library's builder) to how its
//! rows are known ([`Rows`]), and the starting facts that follow from it.
//!
//! The oracle's origin arms and the project extractor's local-source and rebuild
//! decisions read this table. A new origin is one [`ORIGINS`] row + a `table` test case.

use ruff_python_ast::{self as ast, Expr};

use crate::facts::{Facts, Local};
use crate::infer::call_arg;
use crate::model::SemanticModel;
use crate::sql::{QueryRows, SqlText};
use crate::types::Ty;
use crate::values::Hops;

/// The largest `range(..)` with a row bound.
pub(crate) const SMALL_RANGE: i64 = 10_000;

/// Who makes the data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Maker {
    /// A `SparkSession` / `SQLContext` method.
    Session,
    /// A `SparkContext` method.
    Context,
    /// A `pyspark.pandas` function or class (the name after `pyspark.pandas.`; a
    /// trailing `*` matches a prefix).
    PandasOnSpark,
    /// A method of another library's class ([`crate::library`]) that returns a
    /// DataFrame.
    Library,
    /// A pipeline-module function ([`crate::pipeline::MODULES`]: `dlt.read(..)`,
    /// `dp.read_stream(..)`).
    Pipeline,
}

/// How the rows of an origin are known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rows {
    /// Driver-side data in argument `pos` / keyword `kw`: as many rows as it holds
    /// ([`SemanticModel::item_count`]; a dict's items are columns, not rows), local
    /// when the count is known or the data is driver data by type
    /// ([`Local::of_data`]). `lazy_range`: the argument is always a Python collection the
    /// driver holds, of a known type or not (`sc.parallelize(resp.json())`), except a
    /// builtin `range(..)`, which is sliced lazily per partition.
    Data {
        pos: usize,
        kw: &'static str,
        lazy_range: bool,
    },
    /// `range(n)` / `range(start, end[, step])`: a constant span is a row bound.
    Range,
    /// SQL text in argument `pos` / keyword `kw`.
    Sql { pos: usize, kw: &'static str },
    /// Read by Spark (a table or file read, a concat, a query not read here): no
    /// starting facts.
    Read,
    /// Read by Spark as a stream (`dlt.read_stream(name)`): the streaming fact set.
    Stream,
    /// A builder whose keyword `kw` set to `True` makes a streaming frame
    /// (`spec.build(withStreaming=True)`).
    StreamingFlag(&'static str),
}

/// One origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OriginRow {
    pub maker: Maker,
    pub name: &'static str,
    pub rows: Rows,
    /// Builds a Spark frame from driver-side data (`createDataFrame(rows)`,
    /// `ps.from_pandas(pdf)`): a place where collected rows can come back.
    pub rebuild: bool,
}

const fn row(maker: Maker, name: &'static str, rows: Rows, rebuild: bool) -> OriginRow {
    OriginRow {
        maker,
        name,
        rows,
        rebuild,
    }
}

const fn data(pos: usize, kw: &'static str) -> Rows {
    Rows::Data {
        pos,
        kw,
        lazy_range: false,
    }
}

use Maker::{Context, Library, PandasOnSpark, Pipeline, Session};

/// Every origin.
pub const ORIGINS: &[OriginRow] = &[
    row(Session, "createDataFrame", data(0, "data"), true),
    row(Session, "range", Rows::Range, false),
    row(
        Session,
        "sql",
        Rows::Sql {
            pos: 0,
            kw: "sqlQuery",
        },
        false,
    ),
    row(
        Context,
        "parallelize",
        Rows::Data {
            pos: 0,
            kw: "c",
            lazy_range: true,
        },
        false,
    ),
    row(Context, "range", Rows::Range, false),
    row(PandasOnSpark, "DataFrame", data(0, "data"), true),
    row(PandasOnSpark, "Series", data(0, "data"), true),
    row(PandasOnSpark, "from_pandas", data(0, "pobj"), true),
    row(PandasOnSpark, "range", Rows::Range, false),
    row(
        PandasOnSpark,
        "sql",
        Rows::Sql {
            pos: 0,
            kw: "query",
        },
        false,
    ),
    row(PandasOnSpark, "concat", Rows::Read, false),
    row(PandasOnSpark, "read_*", Rows::Read, false),
    row(
        Library,
        "build",
        Rows::StreamingFlag("withStreaming"),
        false,
    ),
    // Pipeline reads of a dataset or table by name (`dlt` names; `dp.read*` is the
    // Databricks re-export). `readStream` is an older `dlt` spelling of `read_stream`.
    row(Pipeline, "read", Rows::Read, false),
    row(Pipeline, "read_stream", Rows::Stream, false),
    row(Pipeline, "readStream", Rows::Stream, false),
];

impl OriginRow {
    fn named(&self, n: &str) -> bool {
        match self.name.strip_suffix('*') {
            Some(prefix) => n.starts_with(prefix),
            None => self.name == n,
        }
    }

    /// The method / function / class name (`read_*` for the reader family).
    pub fn label(&self) -> &'static str {
        self.name
    }

    /// Where its driver-side data comes from: argument (position, keyword).
    pub fn data_arg(&self) -> Option<(usize, &'static str)> {
        match self.rows {
            Rows::Data { pos, kw, .. } => Some((pos, kw)),
            _ => None,
        }
    }

    /// Makes its rows from the call's own arguments (driver data, a range) rather
    /// than reading them: whether they fit the driver is the value's size verdict.
    pub fn makes_rows(&self) -> bool {
        matches!(self.rows, Rows::Data { .. } | Rows::Range)
    }
}

/// The origin `maker.name(..)` makes, if it is one.
pub fn origin(maker: Maker, name: &str) -> Option<&'static OriginRow> {
    ORIGINS.iter().find(|o| o.maker == maker && o.named(name))
}

/// The pandas-on-Spark origin a qualified name calls (`pyspark.pandas.range`; the
/// model's qualified names are canonical, so `pyspark.pandas.frame.DataFrame` arrives
/// as `pyspark.pandas.DataFrame`).
pub fn pandas_on_spark(q: &str) -> Option<&'static OriginRow> {
    origin(PandasOnSpark, q.strip_prefix("pyspark.pandas.")?)
}

/// The pipeline read a qualified name calls (`dlt.read_stream`,
/// `pyspark.pipelines.read`).
pub fn pipeline(q: &str) -> Option<&'static OriginRow> {
    origin(Pipeline, crate::pipeline::function(q)?)
}

impl<'a> SemanticModel<'a> {
    /// The origin the call `e` makes: a session / context method on a typed receiver,
    /// a pandas-on-Spark function or class, or a pipeline read.
    pub fn origin(&self, e: &Expr) -> Option<&'static OriginRow> {
        let Expr::Call(c) = e else { return None };
        if let Some(sc) = self.spark_call(e) {
            let maker = match sc.class() {
                Ty::SparkSession | Ty::SqlContext => Session,
                Ty::SparkContext => Context,
                _ => return None,
            };
            if let Some(o) = origin(maker, sc.method) {
                return Some(o);
            }
        }
        let q = self.qualified_name(&c.func)?;
        pandas_on_spark(&q).or_else(|| pipeline(&q))
    }

    /// The facts the origin `o`, called as `c`, gives its result, starting from `base`
    /// (what the result had before: the API model's answer).
    pub(crate) fn origin_facts(&self, o: &OriginRow, c: &ast::ExprCall, base: Facts) -> Facts {
        let mut f = base;
        match o.rows {
            Rows::Data {
                pos,
                kw,
                lazy_range,
            } => {
                let Some(data) = call_arg(c, pos, kw) else {
                    return f;
                };
                let d = self.ty_of(data).ty;
                // As many rows as the data holds (names, spreads, later stores); a
                // dict's items are the columns.
                f.bounded = match d {
                    Ty::Dict => None,
                    // `createDataFrame(sc.parallelize(rows))`: the RDD's rows.
                    Ty::Rdd => self.ty_of(data).facts.bounded,
                    _ => self.item_count(data, Hops::DEFAULT).at_most(),
                };
                f.row_limited = f.bounded.is_some();
                f.local = f.bounded.is_some()
                    || (d == Ty::Rdd && self.ty_of(data).facts.local)
                    || if lazy_range {
                        !self.builtin_range(data)
                    } else {
                        Local::of_data(d)
                    };
            }
            Rows::Range => {
                if let Some(n) = self.range_rows(c) {
                    f.bounded = Some(n);
                    f.row_limited = true;
                }
            }
            Rows::Sql { pos, kw } => {
                // The query's steps, folded like DataFrame steps. A text that differs per
                // path (`q = "SHOW TABLES"`, else `q = f"SHOW TABLES IN {db}"`): what
                // every one of them says.
                let rows = |e: &Expr| {
                    let text = SqlText::new(&self.resolve_text(e)?);
                    Some(self.query_facts(&text.row_steps(), base))
                };
                if let Some(q) = call_arg(c, pos, kw) {
                    let each = || {
                        self.values_of(q, Hops::DEFAULT)?
                            .into_iter()
                            .map(rows)
                            .collect::<Option<Vec<_>>>()?
                            .into_iter()
                            .reduce(Facts::meet)
                    };
                    // A text grown on some path (`q += " AND s = 'x'"`): what every
                    // finished text says.
                    let grown = || {
                        self.grown_texts(q, Hops::DEFAULT)?
                            .iter()
                            .map(|t| self.query_facts(&SqlText::new(t).row_steps(), base))
                            .reduce(Facts::meet)
                    };
                    f = rows(q).or_else(each).or_else(grown).unwrap_or(f);
                }
            }
            Rows::StreamingFlag(kw) => {
                f.streaming = c
                    .arguments
                    .find_keyword(kw)
                    .is_some_and(|k| matches!(&k.value, Expr::BooleanLiteral(b) if b.value));
            }
            Rows::Stream => f.streaming = true,
            Rows::Read => {}
        }
        f
    }

    /// The facts of a query's rows ([`crate::sql::QueryRows`]) starting from `base`: of
    /// the temp view it reads, when the file makes that view ([`Self::view_facts`]), or
    /// catalog metadata ([`catalog_relation`]).
    pub fn query_facts(&self, q: &QueryRows, base: Facts) -> Facts {
        let mut f = base;
        if let Some(t) = &q.source {
            if catalog_relation(t) {
                f.local = true;
            } else if let Some(v) = self.view_facts(t) {
                f = v;
            }
        }
        q.facts(f)
    }

    /// The row-count facts of the temp view `name` (lower-case), when this file
    /// registers one: what every registration under that name agrees on. A name with an
    /// unread part (`CREATE TEMP VIEW {name}`, `FROM {tbl}`: both read `{}`) is no name.
    pub(crate) fn view_facts(&self, name: &str) -> Option<Facts> {
        if name.contains('{') {
            return None;
        }
        let views = if self.uses_final {
            &self.views
        } else {
            // Mid-walk: the previous pass saw every registration.
            &self.prior.views
        };
        let name = name.strip_prefix("global_temp.").unwrap_or(name);
        let f = views
            .get(name)?
            .iter()
            .map(|(_, f)| *f)
            .reduce(Facts::meet)?;
        Some(f.row_counts())
    }

    /// Whether `e` = `<session or reader>.table(name)` names a temp view this file
    /// registers.
    pub(crate) fn reads_own_view(&self, e: &Expr) -> bool {
        let Expr::Call(c) = e else { return false };
        matches!(&*c.func, Expr::Attribute(a) if a.attr.as_str() == "table")
            && crate::call_arg(c, 0, "tableName")
                .and_then(|n| self.exact_text(n))
                .is_some_and(|n| {
                    let n = n.to_lowercase();
                    self.views
                        .contains_key(n.strip_prefix("global_temp.").unwrap_or(&n))
                })
    }

    /// The temp view the call `c` registers, if any: `df.createOrReplaceTempView("v")`,
    /// `spark.sql("CREATE TEMP VIEW v AS SELECT ..")`.
    pub fn registered_view(&self, c: &ast::ExprCall) -> Option<(String, Facts)> {
        let Expr::Attribute(a) = &*c.func else {
            return None;
        };
        let m = a.attr.as_str();
        if crate::transform::frame_row(m)
            .is_some_and(|r| r.effect == Some(crate::transform::Effect::View))
        {
            let name = call_arg(c, 0, "name").and_then(|n| self.exact_text(n))?;
            let t = self.ty_of(&a.value);
            let known = t.is_dataframe();
            return Some((
                name.to_ascii_lowercase(),
                if known { t.facts } else { Facts::NONE },
            ));
        }
        if m == "sql" && self.ty_of(&a.value).ty.is_session() {
            let (name, rows) = self.sql_statement(c)?.temp_view()?;
            return Some((name, self.query_facts(&rows, Facts::NONE)));
        }
        None
    }

    /// `range(..)` on some path (the builtin).
    fn builtin_range(&self, e: &Expr) -> bool {
        self.known_values(e, Hops::DEFAULT).0.iter().any(|(v, _)| {
            matches!(v, Expr::Call(c)
                if self.qualified_name(&c.func).as_deref() == Some("builtins.range"))
        })
    }

    /// Row count of `range(..)` (`range(n)`, `range(start, end[, step])`, also as
    /// `start=` / `end=` / `step=` keywords) when it is a constant of at most
    /// [`SMALL_RANGE`] rows. A step that is not a positive constant keeps
    /// `end - start` (an upper bound for any step).
    pub(crate) fn range_rows(&self, c: &ast::ExprCall) -> Option<u64> {
        let start = call_arg(c, 0, "start").and_then(|a| self.const_int(a));
        let end = call_arg(c, 1, "end");
        let span = match (start, end) {
            (Some(s), Some(e)) => self.const_int(e)?.checked_sub(s)?,
            // `range(n)`: rows 0..n.
            (Some(n), None) => n,
            _ => return None,
        };
        let rows = match call_arg(c, 2, "step").and_then(|a| self.const_int(a)) {
            Some(step) if step > 0 && span > 0 => (span - 1) / step + 1,
            _ => span,
        };
        (0..=i128::from(SMALL_RANGE))
            .contains(&rows)
            .then_some(rows as u64)
    }
}

/// Whether the relation `name` (lower-case) is a database's own catalog, sized by the
/// number of tables and columns, not by table data: `information_schema.tables`,
/// `system.information_schema.columns`, `pg_catalog.pg_tables`, `sys.tables`.
pub fn catalog_relation(name: &str) -> bool {
    let mut parts = name.rsplit('.');
    parts.next();
    matches!(
        parts.next(),
        Some("information_schema" | "pg_catalog" | "sys")
    )
}

/// Whether `name` (lower-case) is one of Oracle's dictionary views of tables and columns
/// (`user_tables`, `all_tab_columns`, `tabs`): only a JDBC read can mean those.
pub(crate) fn oracle_catalog(name: &str) -> bool {
    let name = name.strip_prefix("sys.").unwrap_or(name);
    name == "tabs"
        || ["user_", "all_", "dba_"].iter().any(|p| {
            name.strip_prefix(p).is_some_and(|n| {
                matches!(
                    n,
                    "tables" | "tab_columns" | "tab_cols" | "views" | "objects" | "constraints"
                )
            })
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_python_ast::visitor::{self, Visitor};
    use ruff_text_size::{Ranged, TextSize};

    const HEAD: &str = "from pyspark.sql import SparkSession\nimport pyspark.pandas as ps\n\
        import pyspark.pandas.frame as psf\nimport pandas as pd\nimport dbldatagen as dg\n\
        import dlt\nfrom pyspark import pipelines as dp\n\
        spark = SparkSession.builder.getOrCreate()\nsc = spark.sparkContext\n\
        spec = dg.DataGenerator(spark)\nrows = [(1,), (2,)]\npdf = pd.DataFrame()\n";

    struct Find<'s> {
        src: &'s str,
        needle: &'s str,
        found: Option<&'s Expr>,
    }
    impl<'s> Visitor<'s> for Find<'s> {
        fn visit_expr(&mut self, e: &'s Expr) {
            if self.found.is_none() && &self.src[e.range()] == self.needle {
                self.found = Some(e);
            }
            visitor::walk_expr(self, e);
        }
    }

    /// (origin name, bounded, row_limited, local, reduced, streaming) of `call`.
    type Answer = (Option<&'static str>, Option<u64>, bool, bool, bool, bool);

    fn answer(call: &str) -> Answer {
        let src = format!("{HEAD}x = {call}\n");
        let m = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(src.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let mut f = Find {
            src: &src,
            needle: call,
            found: None,
        };
        for s in &m.body {
            f.visit_stmt(s);
        }
        let e = f.found.expect("call found");
        let t = model.ty_of(e).facts;
        (
            model.origin(e).map(|o| o.name),
            t.bounded,
            t.row_limited,
            t.local,
            t.reduced,
            t.streaming,
        )
    }

    const T: bool = true;
    const F: bool = false;

    #[test]
    fn table() {
        let cases: &[(&str, Answer)] = &[
            ("spark.range(5)", (Some("range"), Some(5), T, F, F, F)),
            (
                "spark.range(0, 10, 2)",
                (Some("range"), Some(5), T, F, F, F),
            ),
            ("spark.range(10**10)", (Some("range"), None, F, F, F, F)),
            ("ps.range(5)", (Some("range"), Some(5), T, F, F, F)),
            ("sc.range(5)", (Some("range"), Some(5), T, F, F, F)),
            ("sc.range(1, end=4)", (Some("range"), Some(3), T, F, F, F)),
            (
                "spark.createDataFrame(rows)",
                (Some("createDataFrame"), Some(2), T, T, F, F),
            ),
            (
                "spark.createDataFrame(pdf)",
                (Some("createDataFrame"), None, F, T, F, F),
            ),
            (
                "spark.createDataFrame(data=x)",
                (Some("createDataFrame"), None, F, F, F, F),
            ),
            (
                "sc.parallelize(rows)",
                (Some("parallelize"), Some(2), T, T, F, F),
            ),
            (
                "sc.parallelize(pdf)",
                (Some("parallelize"), None, F, T, F, F),
            ),
            (
                "sc.parallelize(load())",
                (Some("parallelize"), None, F, T, F, F),
            ),
            (
                "sc.parallelize(range(10))",
                (Some("parallelize"), None, F, F, F, F),
            ),
            (
                "spark.createDataFrame(range(3))",
                (Some("createDataFrame"), None, F, T, F, F),
            ),
            (
                "ps.DataFrame({'a': [1, 2]})",
                (Some("DataFrame"), None, F, T, F, F),
            ),
            (
                "ps.DataFrame([[1, 2], [3, 4]])",
                (Some("DataFrame"), Some(2), T, T, F, F),
            ),
            ("ps.Series([1, 2])", (Some("Series"), Some(2), T, T, F, F)),
            (
                "ps.from_pandas(pdf)",
                (Some("from_pandas"), None, F, T, F, F),
            ),
            (
                "psf.DataFrame({'a': [1, 2]})",
                (Some("DataFrame"), None, F, T, F, F),
            ),
            (
                "spark.sql('SELECT * FROM t LIMIT 5')",
                (Some("sql"), Some(5), T, F, F, F),
            ),
            (
                "spark.sql('SELECT count(*) FROM t')",
                (Some("sql"), Some(1), F, F, F, F),
            ),
            ("spark.sql('SHOW TABLES')", (Some("sql"), None, F, T, F, F)),
            (
                "spark.sql('SELECT * FROM t WHERE a > 1')",
                (Some("sql"), None, F, F, T, F),
            ),
            (
                "ps.sql('SELECT * FROM t LIMIT 5')",
                (Some("sql"), Some(5), T, F, F, F),
            ),
            (
                "ps.sql(query='SHOW TABLES')",
                (Some("sql"), None, F, T, F, F),
            ),
            ("ps.read_table('t')", (Some("read_*"), None, F, F, F, F)),
            ("spark.table('t')", (None, None, F, F, F, F)),
            ("spec.build(withStreaming=True)", (None, None, F, F, F, T)),
            ("spec.build()", (None, None, F, F, F, F)),
            ("dlt.read('t')", (Some("read"), None, F, F, F, F)),
            ("dp.read('t')", (Some("read"), None, F, F, F, F)),
            (
                "dlt.read_stream('t')",
                (Some("read_stream"), None, F, F, F, T),
            ),
            (
                "dp.read_stream(name='t')",
                (Some("read_stream"), None, F, F, F, T),
            ),
            (
                "dlt.readStream('t')",
                (Some("readStream"), None, F, F, F, T),
            ),
            ("dlt.expect('a', 'b')", (None, None, F, F, F, F)),
        ];
        for (call, want) in cases {
            assert_eq!(answer(call), *want, "{call}");
        }
    }

    #[test]
    fn rows() {
        assert!(pandas_on_spark("pyspark.pandas.DataFrame").is_some_and(|o| o.rebuild));
        assert!(pandas_on_spark("pyspark.pandas.read_csv").is_some_and(|o| o.label() == "read_*"));
        assert!(origin(Session, "table").is_none());
        assert!(origin(Library, "build").is_some());
        assert!(pipeline("dlt.read").is_some_and(|o| !o.makes_rows() && !o.rebuild));
        assert!(pipeline("pyspark.pipelines.read_stream").is_some_and(|o| o.rows == Rows::Stream));
        assert!(pipeline("dlt.table").is_none());
        assert!(pipeline("foo.read").is_none());
        let rebuilds: Vec<_> = ORIGINS
            .iter()
            .filter(|o| o.rebuild)
            .map(|o| o.name)
            .collect();
        assert_eq!(
            rebuilds,
            ["createDataFrame", "DataFrame", "Series", "from_pandas"]
        );
    }
}
