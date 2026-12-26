//! "Is this Spark at all?": libraries that copy Spark's class and method names and run on
//! another engine (Polars, DuckDB, a warehouse). ONLY this module names them.
//!
//! A frame of theirs has `collect()`, `filter()` and `withColumn()` too, so names and uses
//! prove nothing in a file that works with one ([`names_mean_spark`]): the oracle then
//! types only what is imported from `pyspark`.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{ModModule, Stmt};
use rustc_hash::FxHashSet;

/// Packages whose `DataFrame` / `SparkSession` are not Spark's.
const LIBRARIES: &[&str] = &[
    "snowflake.snowpark",
    "polars",
    "polarspark",
    "sqlframe",
    "duckdb.experimental.spark",
];

/// Whether the qualified name or module `q` belongs to one of [`LIBRARIES`].
pub(crate) fn is(q: &str) -> bool {
    LIBRARIES.iter().any(|l| {
        q.strip_prefix(l)
            .is_some_and(|r| r.is_empty() || r.starts_with('.'))
    })
}

/// What a file says about whose frames it handles.
#[derive(Default)]
struct Seen {
    /// Real Spark is imported, in a function too.
    pyspark: bool,
    /// A library that has a `SparkSession` of its own; polars alone is often used next to
    /// Spark frames that come in as arguments.
    engine: bool,
    classes: FxHashSet<String>,
}

/// Whether `m` says that the file works with real Spark: pyspark, or a package that
/// needs it.
fn is_spark(m: &str) -> bool {
    ["pyspark", "delta", "databricks.connect"].iter().any(|p| {
        m.strip_prefix(p)
            .is_some_and(|r| r.is_empty() || r.starts_with('.'))
    })
}

/// Any import of real Spark, also one in a function.
struct Imports(bool);

impl<'a> Visitor<'a> for Imports {
    fn visit_stmt(&mut self, s: &'a Stmt) {
        self.0 |= match s {
            Stmt::Import(i) => i.names.iter().any(|a| is_spark(&a.name)),
            Stmt::ImportFrom(i) => i.level == 0 && i.module.as_ref().is_some_and(|m| is_spark(m)),
            _ => false,
        };
        visitor::walk_stmt(self, s);
    }
}

fn seen(module: &ModModule) -> Seen {
    let mut spark = Imports(false);
    spark.visit_body(&module.body);
    let mut seen = Seen {
        pyspark: spark.0,
        ..Seen::default()
    };
    read(&module.body, &mut seen);
    seen
}

fn read(body: &[Stmt], seen: &mut Seen) {
    let module = |m: &str, seen: &mut Seen| {
        seen.engine |= is(m) && m != "polars" && !m.starts_with("polars.");
    };
    for s in body {
        match s {
            Stmt::Import(i) => i.names.iter().for_each(|a| module(&a.name, seen)),
            Stmt::ImportFrom(i) if i.level == 0 => {
                if let Some(m) = &i.module {
                    module(m, seen);
                }
            }
            Stmt::ClassDef(c) => {
                seen.classes.insert(c.name.to_string());
            }
            Stmt::If(i) => {
                read(&i.body, seen);
                i.elif_else_clauses.iter().for_each(|c| read(&c.body, seen));
            }
            Stmt::Try(t) => {
                read(&t.body, seen);
                for h in &t.handlers {
                    let ruff_python_ast::ExceptHandler::ExceptHandler(h) = h;
                    read(&h.body, seen);
                }
            }
            _ => {}
        }
    }
}

/// Whether names (`df`, `spark`) and method names may be taken for Spark in this file: not
/// when it imports a look-alike, or defines a `DataFrame` class of its own, and no pyspark.
pub(crate) fn names_mean_spark(module: &ModModule) -> bool {
    let seen = seen(module);
    seen.pyspark || !(seen.engine || seen.classes.contains("DataFrame"))
}

/// The classes a file defines that a bare annotation means (`-> "DataFrame"` in the class
/// itself). None when the file imports pyspark: its own class may well be a Spark one.
pub(crate) fn own_classes(module: &ModModule) -> FxHashSet<String> {
    let seen = seen(module);
    if seen.pyspark {
        FxHashSet::default()
    } else {
        seen.classes
    }
}

#[cfg(test)]
mod tests {
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_python_ast::Expr;
    use ruff_python_ast::visitor::{self, Visitor};
    use ruff_text_size::TextSize;

    /// Whether `x.collect()` in `src` is a call on a Spark frame.
    fn spark(src: &str) -> bool {
        let module = ruff_python_parser::parse_module(src).unwrap().into_syntax();
        let opts = SemanticOptions::default();
        let model = build_model(&module, TextSize::of(src), opts, &NoSummaries);
        struct V<'m, 'a>(&'m crate::SemanticModel<'a>, bool);
        impl<'b> Visitor<'b> for V<'_, '_> {
            fn visit_expr(&mut self, e: &'b Expr) {
                self.1 |= self.0.spark_call_named(e, &["collect"]).is_some();
                visitor::walk_expr(self, e);
            }
        }
        let mut v = V(&model, false);
        v.visit_body(&module.body);
        v.1
    }

    #[test]
    fn frames_of_other_engines() {
        let own = "class DataFrame:\n    def limit(self, n) -> \"DataFrame\":\n        return self\n    def take(self, n):\n        return self.limit(n).collect()\n";
        for (src, want) in [
            (
                "def f(df):\n    return df.withColumn('a', x).collect()\n",
                true,
            ),
            (
                "from polarspark.sql import DataFrame\ndef f(df: DataFrame):\n    return df.filter('a').collect()\n",
                false,
            ),
            (
                "from sqlframe.duckdb import DuckDBSession\nspark = DuckDBSession()\ndf = spark.table('t')\nrows = df.collect()\n",
                false,
            ),
            (
                "from snowflake.snowpark import Session\ndf = session.table('t')\nrows = df.collect()\n",
                false,
            ),
            // Next to pyspark the names keep their meaning, an annotation says otherwise.
            (
                "import sqlframe\nfrom pyspark.sql import SparkSession\ndef f(df):\n    return df.collect()\n",
                true,
            ),
            (
                "from sqlframe.duckdb import DataFrame\nfrom pyspark.sql import SparkSession\ndef f(df: DataFrame):\n    return df.collect()\n",
                false,
            ),
            // Polars beside frames that come in: only what is annotated is polars'.
            (
                "import polars as pl\ndef f(df):\n    return df.withColumn('a', x).collect()\n",
                true,
            ),
            (
                "import polars as pl\ndef f(df: pl.LazyFrame):\n    return df.collect()\n",
                false,
            ),
            (own, false),
            // A wrapper class of the firm's own; pyspark comes in where it is needed.
            (
                "class DataFrame:\n    pass\ndef f(spark):\n    from pyspark.sql import functions as F\n    df = spark.table('t')\n    return df.collect()\n",
                true,
            ),
            (
                "import sqlframe\nfrom delta.tables import DeltaTable\ndef f(df):\n    return df.collect()\n",
                true,
            ),
            (
                "import polarspark_utils\ndef f(df):\n    return df.collect()\n",
                true,
            ),
        ] {
            assert_eq!(spark(src), want, "{src}");
        }
    }
}
