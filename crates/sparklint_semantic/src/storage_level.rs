//! "Which storage level does this call cache with?": the one reader of
//! `pyspark.StorageLevel` values and of the places a cache takes one.
//!
//! ```text
//! model.cache_levels(call)    // the level argument of a caching call, read
//! model.storage_levels(e)     // a level expression, read
//! ```
//!
//! [`SemanticModel::cache_levels`] knows every spelling that takes a level: DataFrame /
//! RDD `persist(level)`, `spark.catalog.cacheTable(t, level)`, the pandas-on-Spark
//! accessor `psdf.spark.persist(level)` and SQL `CACHE TABLE .. OPTIONS ('storageLevel'
//! '..')`. It is wider than [`SemanticModel::cache_site`] on purpose: a cache site is a
//! step whose receiver is a cached DataFrame / RDD that rules follow, a table or a
//! pandas-on-Spark frame is not. A new spelling that takes a level goes here.

use ruff_python_ast::{self as ast, Expr};

use crate::infer::call_arg;
use crate::model::SemanticModel;
use crate::sql::SqlText;
use crate::types::Ty;
use crate::values::Hops;

/// One storage level: how it is written and how many copies of a block it keeps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StorageLevel {
    /// The level's name (`MEMORY_AND_DISK_2`), or `StorageLevel(..., replication=2)` for
    /// a constructor.
    pub name: String,
    /// Copies kept of each cached block (1: not replicated).
    pub replication: i64,
}

impl StorageLevel {
    /// A level by its name: `MEMORY_AND_DISK_2` keeps 2 copies, `DISK_ONLY_3` 3, a name
    /// without such a suffix 1.
    fn named(name: &str) -> Self {
        let replication = match name.rsplit_once('_') {
            Some((head, "2")) if !head.is_empty() => 2,
            Some((head, "3")) if !head.is_empty() => 3,
            _ => 1,
        };
        StorageLevel {
            name: name.to_string(),
            replication,
        }
    }

    /// Every block is stored more than once.
    pub fn replicated(&self) -> bool {
        self.replication > 1
    }

    /// The named level that stores the same way without the copies (`MEMORY_ONLY` for
    /// `MEMORY_ONLY_2`); `None` for a level that is not replicated or a constructor.
    pub fn unreplicated_name(&self) -> Option<&str> {
        self.name
            .strip_suffix("_2")
            .or_else(|| self.name.strip_suffix("_3"))
            .filter(|b| !b.is_empty())
    }
}

impl<'a> SemanticModel<'a> {
    /// The storage levels the call `e` may cache with, read from the level it is given
    /// (see [`Self::storage_levels`]). `None` when `e` is no caching call, when it is
    /// given no level (the default applies) or when the level is not known on some path.
    pub fn cache_levels(&self, e: &Expr) -> Option<Vec<StorageLevel>> {
        let Expr::Call(c) = e else { return None };
        let Some(sc) = self.spark_call_named(e, &["persist", "cacheTable", "sql"]) else {
            return self.storage_levels(self.pandas_on_spark_level(c)?);
        };
        match sc.method {
            "persist" if sc.is_dataframe() || sc.class() == Ty::Rdd => {
                self.storage_levels(sc.arg(0, "storageLevel")?)
            }
            "cacheTable" if sc.class() == Ty::Catalog => {
                self.storage_levels(sc.arg(1, "storageLevel")?)
            }
            "sql" if sc.class().is_session() => Some(vec![sql_cache_level(&self.sql_query(c)?)?]),
            _ => None,
        }
    }

    /// The level argument of `psdf.spark.persist(level)` / `persist(storage_level=level)`
    /// on a pandas-on-Spark frame (the oracle leaves the `.spark` accessor untyped).
    fn pandas_on_spark_level<'e>(&self, c: &'e ast::ExprCall) -> Option<&'e Expr> {
        let Expr::Attribute(m) = &*c.func else {
            return None;
        };
        let Expr::Attribute(acc) = &*m.value else {
            return None;
        };
        if m.attr.as_str() != "persist"
            || acc.attr.as_str() != "spark"
            || self.ty_of(&acc.value).ty != Ty::PandasOnSparkFrame
        {
            return None;
        }
        call_arg(c, 0, "storage_level")
    }

    /// The `pyspark.StorageLevel` value(s) `e` may be: a class attribute
    /// (`StorageLevel.DISK_ONLY_2`) or a constructor whose replication is a constant, on
    /// every path: each binding that reaches a name and both arms of an if-expression.
    /// Different levels only, in path order; `None` when some path is not known.
    pub fn storage_levels(&self, e: &Expr) -> Option<Vec<StorageLevel>> {
        let mut out = Vec::new();
        self.levels_into(e, Hops::DEFAULT, &mut out)?;
        Some(out)
    }

    fn levels_into(&self, e: &Expr, h: Hops, out: &mut Vec<StorageLevel>) -> Option<()> {
        let (values, complete) = self.known_values(e, h);
        if !complete {
            return None;
        }
        for (v, h) in values {
            if let Expr::If(i) = v {
                self.levels_into(&i.body, h, out)?;
                self.levels_into(&i.orelse, h, out)?;
                continue;
            }
            let level = self.written_level(v)?;
            if !out.contains(&level) {
                out.push(level);
            }
        }
        Some(())
    }

    /// A level written out: a class attribute or a constructor call.
    fn written_level(&self, e: &Expr) -> Option<StorageLevel> {
        match e {
            Expr::Attribute(a) => {
                let q = self.qualified_name(e)?;
                let (cls, attr) = q.rsplit_once('.')?;
                (is_storage_level_class(cls) && attr == a.attr.as_str())
                    .then(|| StorageLevel::named(attr))
            }
            Expr::Call(c) => {
                if !is_storage_level_class(&self.qualified_name(&c.func)?) {
                    return None;
                }
                let replication = match call_arg(c, 4, "replication") {
                    Some(n) => i64::try_from(self.const_int(n)?).ok()?,
                    // `*args` / `**kwargs` may hold it.
                    None if spreads(c) => return None,
                    None => 1,
                };
                Some(StorageLevel {
                    name: format!("StorageLevel(..., replication={replication})"),
                    replication,
                })
            }
            _ => None,
        }
    }
}

fn spreads(c: &ast::ExprCall) -> bool {
    c.arguments.args.iter().any(Expr::is_starred_expr)
        || c.arguments.keywords.iter().any(|k| k.arg.is_none())
}

fn is_storage_level_class(q: &str) -> bool {
    matches!(
        q,
        "pyspark.StorageLevel" | "pyspark.storagelevel.StorageLevel"
    )
}

/// `CACHE [LAZY] TABLE t OPTIONS ('storageLevel' 'MEMORY_AND_DISK_2')` → the level.
fn sql_cache_level(q: &SqlText) -> Option<StorageLevel> {
    if q.keyword() != Some("CACHE") {
        return None;
    }
    let (_, level) = q
        .properties("OPTIONS")
        .into_iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("storageLevel"))?;
    Some(StorageLevel::named(&level.to_ascii_uppercase()))
}

#[cfg(test)]
mod tests {
    use ruff_python_ast::Expr;
    use ruff_text_size::TextSize;

    use super::{StorageLevel, sql_cache_level};
    use crate::sql::SqlText;
    use crate::{NoSummaries, SemanticOptions, build_model};

    #[test]
    fn named_levels() {
        for (name, copies, base) in [
            ("MEMORY_AND_DISK_2", 2, Some("MEMORY_AND_DISK")),
            ("DISK_ONLY_3", 3, Some("DISK_ONLY")),
            ("MEMORY_AND_DISK", 1, None),
            ("_2", 1, None),
            ("OFF_HEAP", 1, None),
        ] {
            let l = StorageLevel::named(name);
            assert_eq!(l.replication, copies, "{name}");
            assert_eq!(l.unreplicated_name(), base, "{name}");
        }
    }

    #[test]
    fn sql_cache_options() {
        let l = |s: &str| sql_cache_level(&SqlText::new(s)).map(|l| (l.name, l.replication));
        let level = |n: &str, r| Some((n.to_string(), r));
        assert_eq!(
            l("CACHE TABLE t OPTIONS ('storageLevel' 'MEMORY_AND_DISK_2')"),
            level("MEMORY_AND_DISK_2", 2)
        );
        assert_eq!(
            l("cache lazy table t options ('storagelevel'='disk_only_3') select * from s"),
            level("DISK_ONLY_3", 3)
        );
        assert_eq!(
            l("  CACHE TABLE t OPTIONS (\"storageLevel\" \"MEMORY_ONLY_2\")"),
            level("MEMORY_ONLY_2", 2)
        );
        assert_eq!(
            l("CACHE TABLE t OPTIONS ('storageLevel' 'MEMORY_AND_DISK')"),
            level("MEMORY_AND_DISK", 1)
        );
        assert_eq!(l("CACHE TABLE t"), None);
        assert_eq!(l("SELECT 'storageLevel' AS k, 'MEMORY_ONLY_2' AS v"), None);
        assert_eq!(l("UNCACHE TABLE t"), None);
    }

    const HEAD: &str = "\
import pyspark.pandas as ps
from pyspark import StorageLevel as SL
from pyspark.sql import SparkSession
spark = SparkSession.builder.getOrCreate()
df = spark.table('t')
psdf = ps.read_table('t')
fast = input() == 'fast'
held = SL.DISK_ONLY_2
if fast:
    both = SL.MEMORY_ONLY_2
else:
    both = SL.DISK_ONLY_3
one = SL.MEMORY_ONLY
if fast:
    one = SL.MEMORY_ONLY_2
if fast:
    unknown = SL.MEMORY_ONLY_2
else:
    unknown = make()
n = int(input())
";

    /// The levels of the last statement's call: `NAME*copies`, `None` = not known.
    fn read(call: &str) -> Option<String> {
        let src = format!("{HEAD}{call}\n");
        let module = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &module,
            TextSize::of(src.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let last = module.body.last().and_then(|s| s.as_expr_stmt()).unwrap();
        let e: &Expr = &last.value;
        let levels = model.cache_levels(e)?;
        let shown = levels
            .iter()
            .map(|l| format!("{}*{}", l.name, l.replication));
        Some(shown.collect::<Vec<_>>().join(" "))
    }

    /// Where a call takes its level, and how the level is read.
    #[test]
    fn cache_levels() {
        for (call, want) in [
            // the calls
            ("df.persist(SL.DISK_ONLY_2)", Some("DISK_ONLY_2*2")),
            ("df.persist(storageLevel=SL.OFF_HEAP)", Some("OFF_HEAP*1")),
            ("df.rdd.persist(SL.DISK_ONLY_3)", Some("DISK_ONLY_3*3")),
            (
                "spark.catalog.cacheTable('t', SL.DISK_ONLY_2)",
                Some("DISK_ONLY_2*2"),
            ),
            (
                "psdf.spark.persist(storage_level=SL.DISK_ONLY_2)",
                Some("DISK_ONLY_2*2"),
            ),
            (
                "spark.sql(\"CACHE TABLE t OPTIONS ('storageLevel' 'disk_only_2')\")",
                Some("DISK_ONLY_2*2"),
            ),
            ("df.persist()", None),
            ("df.cache()", None),
            ("psdf.spark.cache()", None),
            ("df.spark.persist(SL.DISK_ONLY_2)", None),
            ("other.persist(SL.DISK_ONLY_2)", None),
            ("spark.catalog.cacheTable('t')", None),
            // the constructor
            (
                "df.persist(SL(True, True, False, False, 2))",
                Some("StorageLevel(..., replication=2)*2"),
            ),
            (
                "df.persist(SL(True, True, False, False))",
                Some("StorageLevel(..., replication=1)*1"),
            ),
            ("df.persist(SL(True, True, False, False, n))", None),
            ("df.persist(SL(*flags))", None),
            ("df.persist(SL(**flags))", None),
            // names
            ("df.persist(held)", Some("DISK_ONLY_2*2")),
            ("df.persist(both)", Some("MEMORY_ONLY_2*2 DISK_ONLY_3*3")),
            (
                "psdf.spark.persist(both)",
                Some("MEMORY_ONLY_2*2 DISK_ONLY_3*3"),
            ),
            (
                "spark.catalog.cacheTable('t', both)",
                Some("MEMORY_ONLY_2*2 DISK_ONLY_3*3"),
            ),
            ("df.persist(one)", Some("MEMORY_ONLY*1 MEMORY_ONLY_2*2")),
            ("df.persist(unknown)", None),
            ("df.persist(undefined)", None),
            // if-expressions, also behind and around names
            (
                "df.persist(SL.DISK_ONLY_2 if fast else SL.DISK_ONLY)",
                Some("DISK_ONLY_2*2 DISK_ONLY*1"),
            ),
            (
                "df.persist(held if fast else SL.DISK_ONLY_2)",
                Some("DISK_ONLY_2*2"),
            ),
            (
                "df.persist(SL.OFF_HEAP if n else both if fast else held)",
                Some("OFF_HEAP*1 MEMORY_ONLY_2*2 DISK_ONLY_3*3 DISK_ONLY_2*2"),
            ),
            ("df.persist(held if fast else None)", None),
            ("df.persist(held if fast else make())", None),
        ] {
            assert_eq!(read(call).as_deref(), want, "{call}");
        }
    }
}
