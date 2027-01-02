# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/) (0.x: minor versions may change rules and
output).

## [Unreleased]

## [0.9.0] - 2027-01-02

- `serde_json` is updated to 1.0.157, because three security advisories were published for the older version.
- ACT006 is info where `isEmpty()` saves nothing. A check that expects no rows (`assert bad.count() == 0`, `if bad.count() > 0: raise ..`) has to read all the input either way; it no longer gets a fix, and the help says how to put several such checks in one aggregate. A count of a plain table, Delta, Iceberg, Parquet or ORC read comes from file metadata. A count that fills a cache (`batch.persist()`, then `if batch.count() == 0`) is not reported. In public code this is half of the ACT006 warnings.
- ACT007 no longer says that the count of a Delta change feed (`readChangeFeed`) comes from file metadata.
- ACT005 gives advice that fits the loop. For a loop over columns (`for c in df.columns: df.filter(F.col(c).isNull()).count()`) it now says to put one expression per column in one `select`, not to `groupBy` the loop key. A loop whose turns build on each other (k-means, gradient descent, PageRank) is info, with advice to cache what every turn reads: its jobs cannot be merged.
- ACT005 is info, as for `spark.table(t)`, when each turn reads another source through the method of a module or an object (`tools.load(spark, t)`) or through the `SparkContext` (`sc.textFile(path)`).
- All rules know the names that `%run ./setup` brings into a notebook: `F`, `Window`, functions, classes, sessions and frames of the other notebook, also names with a leading `_` and what that notebook got from its own `%run` and `import *` lines. The path is followed from the folder of the running notebook, with or without extension, quotes and `$name="x"` arguments. A workspace path (`/Repos/me/proj/setup`) is followed when exactly one file of the check fits. Both notebooks have to be part of the check. Code at the top level above the `%run` line does not see its names. Example data made in a setup notebook now counts as small, so many notes on `show()` and `display()` in course notebooks go away.
- All rules know what a name means that another file of the project brings in, in more ways: `from common.tools import *` (functions, classes, sessions, frames, `F`, `Window`), a session, frame, window or UDF made at the top of another file and imported by name (`from common.tools import orders`) or read as `tools.orders`, and names handed on by a file in between (`from common import load`, where `common/__init__.py` has `from .tools import load`). `__all__` and names with a leading `_` are read as Python does. Where several files could be meant and disagree, or a function changes the value through `global`, nothing is assumed.
- The star imports of Spark are read in full: `from pyspark.sql import *`, `pyspark.sql.window`, `pyspark.sql.types`, `pyspark.sql.session` and others bring `SparkSession`, `DataFrame`, `Window`, `StructType` and so on. Until now only those of `pyspark.sql.functions` and `delta.tables` counted.
- UDF002 also reports a UDF imported from another file of the project.
- A function that returns a pandas frame or a value of unknown type, depending on an argument (`return DataFrame(jdf, ctx).toPandas() if pandas else DataFrame(jdf, ctx)`), no longer hides the Spark frame: where the result is used as one (`.show()`, `.select(..)`, `.write`), its name decides as for any other value. The same holds for a function of the same file.
- One `collect()` or `toPandas()` now gives one finding, also when a name holds the rows. ACT004 reports the first loop over them (`rows = df.collect()`, then `for r in rows`), and no longer the later loops over the same rows or, as ACT002 / ACT003, the pull itself. A loop that runs a Spark action per row is always reported, and then the plain loops over the same rows are not. A loop over the rows of two pulls (`zip(a, b)`, a name set in two branches) stands for both. With ACT004 switched off, ACT002 and ACT003 report the pull as before. A `# noqa: ACT004` at the reported loop hides the one finding of that pull.
- ACT004 is a warning for a loop over two pulls of which only one is grouped or distinct; it was info when the grouped one came first.
- ACT002, ACT003 and IOD003 are info for a join or union in which every frame has one row per group or distinct value (`totals.join(counts, "user_id").toPandas()`), as they are for one grouped frame, and for `crosstab(..)`. A join with a frame that has all its rows is still a warning.
- ACT002, ACT003, ACT004, ACT008 and ACT009 leave rows alone when the code itself says there are few: an assert that compares them with rows written out in the code (`assert df.collect() == [Row(id=1)]`, `assert [r.id for r in df.collect()] == [1, 2]`), with their number (`rows = df.collect()`, then `assert len(rows) == 3`) or with a small hand-made frame, also as `self.assertEqual(..)`. `assert df.count() == n` counts for every `n` up to 1,000, not only for 1, also after the pull, as `self.assertEqual(df.count(), len(rows))`, and for what is made of `df` without adding rows (`df.select("id").collect()`). ACT006 leaves `df.filter(..).count() == 0` alone after such an assert. Emptiness checks (`== []`, `len(rows) == 0`) and sets of values are still reported. In public code this removes about a third of the ACT002 and ACT004 warnings, nearly all in tests.
- All rules know more of what a class holds, so sessions and frames kept in one are seen in more places: an attribute or method of a base class in the same file, `super().load()`, a value or an annotation in the class body (`spark = ...`, `df: DataFrame`, dataclass fields), `cls.spark = ...` in `setUpClass` and other class methods, `Job.df`, `Job.load()`, and a `@property` or `@cached_property`. What a class sets or defines itself comes before its base. Where a class derived from it in the file holds something else under that name, nothing is reported for `self` in the base class. Most of the new findings are in test classes.
- The UDF rules, and the rules that follow a frame into a method, do so for methods of a base class too.
- The base class may be in another file of the project: `class Load(Job)` with `from jobs.base import Job` has the session, frames, properties and methods of `Job`, also through several files and through what a package imports in its `__init__.py`. An object of an imported class (`Load(spark).read()`, `job = Load(spark)`) has them too. Where two files define the class under the same module name, only what both say counts. Relative imports inside an `__init__.py` are resolved from the package itself.
- The UDF rules (UDF001, UDF003, UDF006, UDF007, UDF011, UDF012, UDF013) also read a function given as a method of a class in the file (`F.udf(self.clean)`, `F.udf(Tools.clean)`), as `functools.partial(clean, ..)`, or made by a function of the file (`F.udf(make_clean(..))`). Parameters that are filled already (`self`, the arguments of `partial`) do not count as values of the row: a model loaded from `self.path` is the same one for every row.
- UDF011 and UDF012 leave set-up alone that is kept for the next call in more ways: through a local name first (`if _model is None: m = load(); _model = m`), in a tuple, with `setdefault`, on a class or on the object. A global that every call fills again, without a test, is reported now, and so is a load two helper functions down.
- DBX001, DBX002 and CFG003 read the master of a session in every spelling of a setting: a dict (`config(map={"spark.master": "local[*]"})`), `SparkConf().setAll([..])`, a loop over the items, a `match` with a `case _`, and a value that is local whatever it is filled with (`f"local[{cores}]"`). DBX001 and DBX002 are a warning again where a way that returns early starts a session without a master (`if env == "prod": return builder.getOrCreate()`), and where a `SparkContext` without a master starts beside the local one. `master=` or `.set("spark.master", ..)` of something that is not Spark's no longer counts. `setIfMissing("spark.master", "local")` does not make a file local: it is meant for `spark-submit --master yarn` too.
- COR010 is info for two stored tables however they are read: also `spark.sql("SELECT * FROM t")` with clauses that only pick or order rows, `DeltaTable.forName(..).toDF()`, a Delta or Iceberg path beside a table, a stream from a table, and a read that a function of the same file returns. A temp view the file registers, or a dataset its pipeline makes, is no stored table: a warning again, unless it is the same one on both sides.
- COR010 is a warning again where the code compares the two column lists and then gives one frame other columns before the `union`: any step between the two counts (`b.select(..).filter(..)`), and `crossJoin`, `unpivot`, `mapInPandas`, `to(schema)`, `groupBy(..).count()` and `df[["b", "a"]]` too.
- STM001 leaves a query alone when every stream in it is a socket or made-up rows (`rate`): also behind a union, a join with a table, or a function of the same file. One stream that can be read again, or is not known, keeps the error.
- New rule UDF007 `udf-return-type-mismatch` (warning, on by default): a plain Python UDF declared `IntegerType`, `DoubleType`, `DecimalType`, `BooleanType` or another number type that returns a value of another type on some path (`return 0` for `DoubleType`, `x / 2` for `IntegerType`, `1` for `BooleanType`). Spark does not cast it, so those rows are NULL without an error. UDFs that use Arrow (`useArrow=True`, the session setting, `spark-version` 4.2 and later) cast the value and are left alone.
- UDF012 also reports a model, tokenizer or metric that a plain UDF, `foreach` or an RDD function loads again for every row (`SentenceTransformer(..)`, `from_pretrained(..)`, `joblib.load(..)`, `mlflow.*.load_model(..)`). A file named by the row itself is data and is left alone.
- UDF011 leaves a function alone that runs per group and loads the model of that group (`load_model(f"/models/{keys[0]}")`). It also knows `SentenceTransformer`, `onnxruntime.InferenceSession`, `evaluate.load`, `spacy.load` and `boto3.Session`.
- UDF013 leaves a UDF alone that computes on every column of the row (`len([x for x in row if x is not None])`, `np.array(row)`, `max(xs)`): there is no unread column to leave out. A UDF that hashes the row or turns it into text or JSON is still reported, because built-ins do that.
- PRF006 counts a frame only on the ways through the code that still read it. `if keep: df = df.cache()` followed by one write is one run on each way, and no longer reported; the same for a frame that one branch, a `match` case, an `except` or every turn of a loop replaces. The number in the message is the most on one way. After a step the rule cannot follow (`df = clean(df)`, a query of a temp view) it counts as before.
- PRF008 reports a cache that is read once on every way when one branch replaces the frame after reading it, and leaves `kept = df.cache()` alone when `df` itself is read again before the cache is released.
- PRF009 counts `spark.catalog.clearCache()` and `spark.sql("CLEAR CACHE")` only for the caches they can run after, also through functions and methods of the file. One such call anywhere used to turn the rule off for the whole file, even at the top of a cell that then caches a frame.
- UDF014 says what really happens in two cases. A UDF that reads one side of the join (`a.value > scaled(b.total)`) runs once per row of that side, not once per pair: the message now names the missing equality. A UDF that reads both sides of a join that is not an inner join (`how="left"`) makes the query fail, which is now reported next to an equality key too.
- STM001 says what happens without a checkpoint. A query that writes to a format (Delta, Parquet, Kafka) or `toTable()` does not start at all, also when it reads a socket or made-up rows. One with `foreach` / `foreachBatch` starts on a temporary folder and repeats or skips rows after a restart. A `foreachBatch` function that only prints, logs or shows the batch is left alone, like the console sink.
- A parameter without an annotation is known to be a DataFrame (session, RDD, Column) when a call in the file hands it one, in more spellings: by keyword (`show_top(d=sales)`), as a method (`self.save(df)`, `Job.save(df)`, `job.save(df)`), through another name for the function, to `Class(d=sales)`, and handed on from one function to the next. Actions, pulls to the driver, `.rdd` and joins inside such functions are now reported. Left alone: a method that a class in the file overrides or that has a decorator, a function Spark runs, a parameter that is given a frame here and something else there.
- ACT005, IOD006, PRF001 and PRF002 are info for a loop over a parameter that every call in the file gives a short list, also when the function is a method or the list is given by keyword. DBX017 counts the calls of a method that makes a dataset.
- PRF008 and PRF009 follow a cached frame into the functions and methods of the same file it is handed to. A cache that only one `save(df)` reads is reported as read once, one that several functions read and nobody releases as never unpersisted, and `release(df)` counts as the release. As before nothing is said when the function returns or stores the frame, or does something with it that is not followed.
- STM002: `--fix` no longer changes `trigger(once=True)` to `availableNow=True` in a query with `foreachBatch`, or where the query is not written in one piece. The function can then run several times in one start, and one that overwrites a table would keep only the last part. The change is still there with `--unsafe-fixes`, and the finding says what to check. With `spark-version` below 3.3, which has no `availableNow`, STM002 is silent.
- STM010 also reports a Kafka stream read from a session parameter without a type (`def read(spark): return spark.readStream.format("kafka")..`). It is silent in a file whose queries all run with `trigger(realTime=..)`, where Spark refuses `maxOffsetsPerTrigger`, or `trigger(continuous=..)`. `maxBytesPerTrigger` no longer counts as a cap, because Kafka ignores it. The help now says that `trigger(once=True)` ignores the cap.
- `sc.parallelize(rows)` counts as data the driver holds also when the file does not show what `rows` is (`response.json()`, a parameter). IOD016 no longer reports `spark.read.json(sc.parallelize(rows))` for an API answer, and the rules on `collect()`, `show()`, `count()` and loops over collected rows treat such an RDD like one made from a list. `sc.parallelize(range(n))` is judged as before.
- STM011: the help says to start on a new checkpoint, because Spark goes on with the provider an existing one recorded, and that removing the setting is not enough on open-source Spark, where the heap store is the default.
- COR002 no longer takes a field of a schema for a Column when its name starts with `df_` (`for df_field in df.schema: if not df_field.dataType == x`). Its fix wrote `~(..)` there, which is always true in Python, so the test always passed.
- STY001 also renames the alias in a `case` pattern (`case t.StructType():`), and has no fix when the name is read above its import. The old name was left there, and the code failed with a `NameError`. An import in the body of a class has no fix either: the class and those derived from it read the name as `self.f`.
- A name that holds `x.loc[..]` or `x.iloc[..]` is a pandas frame: its `join` is no cartesian product (PRF003).
- `--fix` no longer changes what a job writes. The fixes of COR001 (`== None` to `.isNull()`), of COR003 on a single comparison and of STY001 at the top of a file now need `--unsafe-fixes`: the first two can change which rows come out, and another file can use the old alias (`%run`, `import *`).

## [0.8.0] - 2026-12-26

- UDF006 knows more functions that return a string and leaves them alone: `x.split(",")[0]`, `x.strip()[:3]`, `re.sub(..)`, `html.unescape(..)`, a string held in a name, and a call of a function in the same file that returns one. A number found the same way is now a warning instead of a note. A decorated function passed to `spark.udf.register` by name is no longer taken for the plain function (it may be a pandas UDF whose import is in another notebook).
- Libraries that copy Spark's API and run on another engine (Snowpark, Polars, polarspark, sqlframe, DuckDB's Spark API) are not Spark to any rule. A file that imports one with a `SparkSession` of its own and no pyspark, or that defines its own `DataFrame` class, no longer has frames guessed from names such as `df`.
- CFG003 is info for a builder or `SparkConf` in a file that brings its own Spark (`import findspark`, `!pip install pyspark`) or has its driver on `localhost` only, whichever way it runs: where it was written, that call starts the session. A file that uses `dbutils` runs on Databricks, whatever it installs. A notebook with nothing of the kind is reported as before.
- DBX001 and DBX002 leave AWS Glue jobs (`import awsglue`) alone, but not a file that runs without Glue too (`except ImportError`, an import in one function, `dbutils`), and the help of DBX001 says to delete `setLogLevel`.
- COR010 is quiet where the same function compares the two column lists in order (`a.columns == b.columns`) and acts on the answer (not where it is only printed), and info when both sides are read as they are stored (two tables, or files of one format) or were made by the same code in the rounds of a loop.
- STM001 no longer asks for a checkpoint on a stream that reads only a socket or made-up rows (`rate`): nothing could be read again.
- PRF006 says how often a frame is computed (`is computed 2 times`), not that it feeds that many writes: one write runs it twice when a cached branch of it joins back.
- PRF006 no longer counts an action twice because a loop before it built the frame up (`for c in cols: df = df.withColumnRenamed(..)`). A loop step that reads the frame twice (`df = df.join(df.groupBy(c).agg(..), c)`) still counts.
- ACT007 is info, with its own message, for a discarded `collect()` of a SQL statement whose text is not in sight, and quiet for `CALL ..`. ACT002 no longer reports such a `collect()`, or one that runs only to be timed, except where a notebook cell shows the rows.
- ACT005 knows that `frames[name]` is another frame for every item of the loop.
- PRF005's help no longer tells you to partition a number that has to run over all rows.
- SYN001 is info in a copy of an open-source project's file (its licence is at the top and it lies in a folder of installed or copied code, such as `site-packages` or `pyspark`; the licence alone, or a firm's own, changes nothing), and for a template whose placeholder stands alone on its line (`(spark` / `<FILL-IN>` / `.load(p)`), and in every cell with a `<FILL_IN>`, whatever else is wrong in it.
- PRF003 is a warning for `crossJoin()`, which is asked for by name, and info when the other side is marked with `F.broadcast(..)`. `join()` without a condition stays an error.
- New rule PRF054 `repeated-get-json-object`, off by default (`--extend-select PRF054`): four or more different paths read out of one JSON column with `get_json_object` in one chain of projections and filters. Each call parses the whole string again; `from_json` or `json_tuple` parses it once.
- PRF006 follows the steps between a frame and its `count()`: over a CSV or JDBC source `df.select("a").count()` parses no rows, like `df.count()`, so the finding is info; with an `explode(..)` or a filter on the way the rows are parsed and it is a warning. The same answer tells ACT007 and ACT005 whether a count comes from file metadata.
- What a `select`, `selectExpr`, `withColumn`, `withColumns` or `agg` call computes is now read the same way for every rule, however it is spelled: a list or dict held in a name, one filled with `append` / `extend` / `d[k] = v`, a list or dict comprehension, `dict(n=..)`, `F.expr(..)` and SQL items. A `row_number()` over the whole frame filtered to 1 is one row in all these spellings and in SQL (`QUALIFY row_number() OVER (ORDER BY t) = 1`, `WHERE n = 1` over a subquery or common table expression), so ACT002, ACT003 and the other size rules leave it alone; `rank()` has ties and is still reported. Rows exploded from one row of collected values are reported in all of them too. PRF012 sees an `explode` and PRF026 the distinct aggregates in such lists; when the list differs by branch, every branch has to have them.
- CFG001 (adaptive execution off) and CFG002 (automatic broadcast joins off) are info, with a note, in a file that compares runs or query plans: it writes to the `noop` sink at least as often as it stores anything (not to fill a cache of what it stores), or it stores nothing and prints two or more plans or times two runs with different values of a setting. Handing a frame or its rows to code of another module counts as storing it. A job that sets them, also one that logs plans or its own running time, and a helper module are reported as before.
- ACT007 has its own message, as info, for a discarded action that runs only to be timed: the clock is read right before and after it (or by a decorator of the same file), nothing is stored in between, and the frame does not go on further down (a write, a function of another module, `toPandas()`, `return`).
- PRF005 is info, with its own message, over at most 1,000 rows written in the code. Rows of an unknown number (`createDataFrame(load())`, `spark.range(n)`), exploded rows, `rdd.flatMap(..).toDF()` and a join with a real table are still warnings.
- COR010 knows the columns of `sc.parallelize([{..}, ..]).toDF()` and reads the keys of dict rows in the order Spark gives them (sorted), so two sides with the same keys are no longer reported.
- COR016 no longer suggests an `r` prefix for a string whose other escapes have to stay (a line break, an escaped quote, a line that goes on): it says to double the backslash.
- COR007 says what is wrong (the line changes nothing and starts no job) and no longer advises `df = df.<transformation>(...)`, which can be the wrong fix for a filter.
- SYN001 is info for a template nobody filled in yet: the text parses once its placeholders (`<FILL_IN>`, `<your-catalog>`) stand for a name. With any other mistake in the same cell or file it stays an error.
- CFG003 knows a notebook in Databricks source form that was made from a Jupyter notebook by its last line, `# sparklint: saved by jupyter`: its builder starts the session, as in the `.ipynb`.
- SYN001 is only reported for code a notebook cannot run: a cell indented as a whole, a cell that is one bare `pip install x` / `mkdir -p x`, a cell whose metadata says SQL, Scala or R, and a Databricks cell that opens with `# MAGIC %sql` where a later line lost its `# MAGIC` are read the way the notebook reads them.
- PRF006 names what is repeated (`its full lineage (join, groupBy) is recomputed`), and has a message of its own when only a CSV / JSON / XML / JDBC source is read again (info when at most one consumer parses the rows, or for one `multiLine` JSON document). `show()` and `first()` right on such a read no longer count: they stop after a few rows.
- ACT007 no longer reports a count that fills a cache something reads later, `rdd.getNumPartitions()` on a plan without a shuffle, or `head()` on a frame known only by its name. A logged count that a table, Delta, Iceberg, Parquet or ORC answers from file metadata, and a `take(n)` / `first()` that stops after a few rows (a Python UDF in a filter before it changes nothing), are info with their own messages.
- ACT002 and ACT004 leave the rules of pipeline expectations alone (`@dlt.expect_all(get_rules(..))` needs a Python dict). ACT009 and the other size rules take a `multiLine` JSON file for data that fits in memory (ACT010 does not: showing it parses all of it), and rows passed through `sc.parallelize(rows)` to `createDataFrame` count like rows passed directly.
- ACT003 is info, with its own message, when the pulled rows go into a model library that runs on one machine (scikit-learn, xgboost, lightgbm, catboost, statsmodels, prophet): there is no Spark call to use instead (scores alone, `sklearn.metrics`, stay a warning). `df.stat.freqItems(..)` / `df.freqItems(..)` is one row for every size rule, `df.ai.stats` (AI functions of Microsoft Fabric) a few, and `explainer.transform(few)` has as many as `few` also where `few` came out of an untyped model.
- `df.cache().count()` caches `df` for every rule, as `df.cache()` on a line of its own does (PRF006 and ACT007 took the later reads for uncached ones).
- ACT005 follows the items a function is called with in its own file (`encode(df, [0, 1])`): a loop over two items is info.
- DBX001, DBX002 and CFG003 are info when the file sets its own master (DBX rules: a local one, whichever way the file runs), DBX001 and DBX002 also when the value goes to a library that only takes RDDs (`pyspark.mllib`, DStreams), and DBX002 on a few rows written in the code. A file that brings its own Spark (`import findspark`, `!pip install pyspark`) and names no master counts as local. ACT011 is info, with its own message, for `take(n)` / `first()` on `df.rdd` or after per-row steps (`df.rdd.map(f).take(5)`): they stop after a few rows.
- PRF001 no longer reports `withColumn(c, F.explode(c))` in a loop (one projection holds one generator), PRF023 no longer reports a pivot over a few rows written in the code, COR016 is info in text that is only printed or logged, and COR001 leaves `k in df and df[k] is not None` alone: `in` says it is a dict.
- More places are now known to hold only a few rows, for every rule that asks how big a frame is (ACT002, ACT003, ACT004, ACT006, ACT007, ACT009, ACT010, IOD003, PRF003, PRF004, PRF027, PRF032 and others): the frame a function or method annotated `-> DataFrame` returns, read from its body in this file or another file of the same check (`return df.limit(5)`, `return df.agg(..)`, `return spark.createDataFrame(rows)`; every `return` has to agree); one numbered row (`F.row_number().over(w)`, then `.filter("rn = 1")`), which is one row in all without a partition key and one row per key with one (ACT004 then says it as info; `rank()` is not counted, ties share a number); `createDataFrame` on a session kept in another module (`ExecEnv.SESSION.createDataFrame(..)`); Delta `history(n)` when the `DeltaTable` class is imported late; a SQL union whose branches are all small (`SELECT 1 UNION ALL SELECT 2`); SQL `range(10)`; and the other side of a join when only its own chain says how many rows it has (`df.crossJoin(self.spark.sql("SELECT 1 AS n").alias("n"))`).
- ACT002, ACT003, ACT004, ACT007 and ACT009 no longer report `collect()` on the answer of a SQL statement that is no query (`spark.sql(f"REFRESH TABLE {t}").collect()`, also `USE`, `INSERT`, `CREATE`): the statement is the work, its answer is a few rows at most. ACT005 still reports such a statement in a loop.
- `SELECT explode(sequence(1, n))` without a `FROM` is no longer taken for one row, so a cross join with it, or a `collect()` of it, is reported. A written-out array, at most 10,000 numbers and a calendar (`sequence(to_date(..), to_date(..), interval 1 day)`) still count as a few rows.
- The size of a helper's result is now also read from the frames it is given: `def tidy(df: DataFrame) -> DataFrame: return df.withColumn(..)` and `return summary.union(line.limit(1))` give few rows when the arguments are few (or `None`), and are reported when they are not. Only for functions and methods of the same file, also in `df.transform(tidy)`.
- Fewer places are wrongly taken for a few rows: a SQL union with a branch in parentheses, a `TABLE t` branch or a placeholder (`SELECT 1 UNION ALL (SELECT id FROM t)`); rows exploded from an aggregate (`df.agg(F.collect_list("id").alias("ids")).select(F.explode("ids"))`, also in SQL) or counted out (`explode(sequence(1, 100000000))` over one row); a frame doubled or cross joined with itself in a loop; a name that holds a small frame on one path and an unknown value on the other; a method that a subclass in the file overrides, or of an abstract class; `history(limit)` where `limit` is `None` unless given.
- A file that changes one frame on many branches (`if op == ..: df = df.withColumn(..)`, 35 times in a loop) is checked in well under a second; it took minutes.
- PRF031 no longer reports a growing array (`F.collect_list("x").over(w)` with an ordered window) over rows the query itself cut down to at most 1,000: `df.limit(10)`, a one-row aggregate, a grouped result filtered on every group key, the same in SQL subqueries, CTEs and temp views. A larger `limit(n)`, one row per group and rows exploded after the limit are still reported.
- PRF005 and PRF031 now follow a window held in a name (`rn = F.row_number().over(w)`, then `df.limit(10).withColumn("n", rn)`), also in a written-out list (`df.select(*cols)`): they are quiet when every use of the name is over a few rows, and PRF005 is info when the most any use reads is one row per group. A name that is returned, appended to a list or passed to another function is reported as before. A window inside a step of another frame (`few.withColumn("n", F.lit(df.agg(..).first()[0]))`) or inside a subquery in `selectExpr` text is no longer judged by the outer frame.
- PRF027 now also follows a random sort held in an annotated name (`s: DataFrame = df.orderBy(F.rand())`), in a `:=` or in an if-expression that sorts on one arm: when a `limit(n)`, `show()` or another row cap reaches every use, it is not reported.
- A grouped result filtered on every group key (`df.groupBy("k").count().filter(F.col("k") == "x")`) is now one row for every rule that asks how big a frame is, not only for ACT002, ACT003, ACT004, ACT009 and UDF002: PRF003, PRF005, PRF024, PRF027, PRF035, ACT006, ACT008 and ACT011 are quiet on it and PRF004, PRF032 and UDF014 say it as info, as they do after `limit(1)`. The same rules (PRF005 aside) now also take `assert df.count() == 1` into account. More steps may stand between the grouping and the filter (`drop`, `alias`, `dropna`, `limit`, `withColumnRenamed` or a `select` that leaves the key alone, `pivot`); an `explode`, a renamed or rewritten key, a join or a union still ends it. The aggregate reads all of its input, so ACT005, ACT007, ACT010 and PRF006 report such a frame as before. An aggregate that explodes its result (`df.groupBy().agg(F.explode(F.collect_set("x")))`) no longer counts as one row.
- Every rule now reads a grouping the same way, however it is spelled: `groupBy([])`, `groupBy(*[])`, `groupBy(F.lit(1))`, keys held in a list (`groupBy(KEYS)`, `groupBy(*KEYS)`), and a grouping held in a name or chosen in a branch (`g = df.groupBy(); g.agg(..)`). An aggregate of such a one-group grouping holds one row, so ACT002, ACT003, ACT004, ACT009 and the other rules that ask for the size are quiet on it. PRF035 and PRF005 also see an empty key list or a constant `F.lit(..)` key behind a name, a spread or a constant (`groupBy(*[])`, `F.lit(N)`).
- New rule UDF003 `udf-loop-over-array` (warning, on by default): a Python UDF that only loops over an array column (`any(x < 0 for x in xs)`, `[x + 1 for x in xs]`, `[t for t in tokens if len(t) > 2]`, `sum(xs)`, `list(set(xs))`) is reported with the array functions that do the same inside Spark (`F.exists()`, `F.transform()`, `F.filter()`, `F.aggregate()`, `F.array_distinct()`). It stays quiet when the body calls a helper or library, looks something up in a Python object, or loops over the characters of a string.
- COR001 and COR002 no longer take a UDF's parameters for Columns because the UDF is called with Columns: the body of a function Spark runs on the executors (`@udf`, `F.udf(f)`, `spark.udf.register`, `rdd.map(f)`) works on Python values, so `if x == None` or `not x` there is plain Python. They are also quiet on a name the code has tested to be not None or fills through `global`, on another library's DataFrame (`isinstance(df, pl.DataFrame)`), and on a streaming query returned by a decorated function (`query.isActive`). A value known only by its name (`df`, `*_df`) needs Spark code around it: `df.filter(df.a > 1 and df.b < 2)` is still reported, `assert df["lat"][0] == 1 and ..` or `if not df.ready:` is not. A field called `alias` that is read, not called (`entry.alias`), no longer makes `entry` a DataFrame.
- COR001 no longer reports `p = NULL` in a partition spec (`INSERT OVERWRITE t PARTITION (p = NULL)`, `SHOW PARTITIONS t PARTITION (p = NULL)`): it names the NULL partition.
- COR010 no longer reports a union or set operation of two frames whose column names are written out and agree in order, however each frame was built: `createDataFrame` with the same schema (a `StructType`, a DDL string, a list of names, `Row(..)` rows), `spark.range`, a reader with a schema, a `select` / `selectExpr` with aliases, `groupBy(..).agg(..)`, also after `withColumn`, `drop`, `toDF` or a join on names. It also reads frames gathered in a loop (`out = None`, then `out = out.union(part)`; `parts.append(..)`, then `reduce(DataFrame.union, parts)`) when every round names the same columns, and leaves two known name lists alone when no name is at two places. The same names in another order are still reported.
- A database read is now followed the same way everywhere: a `dbtable` subquery or `query` with a `LIMIT` is a few rows (ACT002, ACT003, ACT004, ACT009 and others are quiet) also when the option comes from a dict (`options(**OPTS)`), an argument of `load(dbtable=..)` or a reader held in a name. The last value wins, so a table name set after the subquery is reported, and so is a read whose reader a separate statement (`r.option(..)`) configures.
- COR010 now reads a reader's columns from `load(path, "csv", schema)`, `load(path, "text")`, a reader held in a name and Spark's older format names, and it knows that Kafka's `includeHeaders` adds a column: a union of a stream with headers and one without is now reported.
- A reader or writer configured step by step under many `if`s (`if a: r = r.option(..)`, 20 times or more) no longer makes a check hang.
- CFG003 now follows the sessions a notebook starts and stops, in running order: a builder or `SparkConf` after `spark.stop()` / `sc.stop()`, behind a "no session yet" test (`if SparkSession.getActiveSession() is None:`, `if "spark" not in globals():`, `except NameError:`) or in a function that starts and stops its own session is not reported, a `spark` used only after the builder no longer counts as an earlier session, `ssc.stop()` counts as a stop, and a static `spark.sql.*` setting for the first session on a running `SparkContext` is left alone. Settings the driver JVM reads when it starts (`spark.driver.memory`, `spark.jars.packages`) stay reported after `stop()`, as a warning with their own message: `stop()` does not end that JVM. The other config rules read the same answer.
- STM010 no longer reports a Kafka stream starting at the latest offsets when no query of the file has a checkpoint: each restart skips the backlog. The message for `latest` now says when a large batch happens (resuming from a checkpoint, or after a slow micro-batch).
- PRF027 now follows a row cap through the steps Spark plans as one top-K: `df.orderBy(F.rand()).show(5)`, a `select` / `withColumn` / `filter` between the sort and the `limit(n)`, a sort held in a name whose every use is capped, and a SQL subquery or CTE with an outer `LIMIT` are no longer reported. A window, a generator, a Python UDF, a cache or a repartition between the two still is. A seed held in a name (`F.rand(seed)`) is now read as a random order.
- PRF005 no longer reports a window without a partition key over rows the query itself cut down (`df.limit(5000)`, a one-row aggregate, the same in SQL). Over a grouped result (`df.groupBy("k").agg(..)`) it is now an info finding with its own message: all groups go to one partition, which is fine for a few groups.
- ACT004 no longer reports a loop over rows with a known bound that it could not see before: a temp view, subquery or CTE with a `LIMIT`, Delta `history(n)` behind a helper, and a database's own catalog read over JDBC or `information_schema`. A loop over one row per group or distinct value is now an info finding with its own message; with a Spark action per row it stays a warning.
- ACT009 no longer reports `collect()[0]` on a frame that holds one row: aggregates built in a list or comprehension (`df.select([F.sum(c) for c in df.columns])`, also a list grown with `append` / `extend`), arithmetic over aggregates, a one-row temp view or subquery, a model applied to one row, Delta `detail()`, and a grouped result filtered on every group key (`df.groupBy("k").count().filter(F.col("k") == "x")`).
- ACT009 sees more frames that hold one row: `min(c)` / `max(c)` from `from pyspark.sql.functions import *` over `for c in df.columns`, a list of aggregates filled after the `select` was typed (`exprs.extend([..])`), SQL with a scalar subquery or a date part next to an aggregate (`timestampdiff(HOUR, max(t), now())`), SQL text grown with `+=`, and a frame the code has just checked with `assert df.count() == 1`. A Snowpark frame or a Polars `LazyFrame` named in an annotation is no longer taken for a Spark DataFrame.
- ACT009 is info instead of warning in test files (`test_*.py`, `*_test.py`, `conftest.py`, a `tests` / `test` folder): a test usually pulls a few rows it made itself.
- ACT002, ACT003 and ACT004 are quiet on the same frames, and on a grouped result filtered on every group key: a line ACT009 leaves alone is no longer reported by ACT002 instead.
- Rules that ask whether a frame is small (ACT002, ACT003, ACT007, ACT010 and others) now see the same row bounds: a `limit(n)` inside a helper, a temp view or a SQL subquery no longer hides from them.
- UDF001 no longer reports a UDF that calls a helper or library inside a slice bound, a digest or an `in` list (`s[:find_cut(s)]`, `hashlib.md5((s + salt_of(s)).encode()).hexdigest()`, `hashlib.sha256(json.dumps(r).encode())`), nor `s.replace(a, b, 1)`: no built-in does the same. It also names the right built-in for `int(s, 16)` (`F.conv()`), `str(b, "utf-8")` (`F.decode()`), `math.log10` / `math.log2` (`F.log10()` / `F.log2()`) and `a + b` on two parameters (`F.concat()` when they are strings).
- UDF rules now read a UDF made in two steps, `udf("string")(fn)` / `pandas_udf("double")(fn)`, and a factory held in a name (`string_udf = F.udf(returnType="string")`, then `string_udf(fn)` or `@string_udf`): UDF001, UDF006, UDF011, UDF012 and UDF013 report them like `F.udf(fn, "string")`, and the UDF002 / UDF014 messages name the UDF (`UDF clean()`) instead of the factory (`UDF udf("string")()`). A function passed through another name (`alias = fn; F.udf(alias)`) is followed too.
- UDF006 no longer takes a first argument for a return type because its name ends in `Type` or is all capitals: `DOUBLE = lambda x: x * 2; F.udf(DOUBLE)` is now reported.
- UDF002 no longer reports a UDF filter on a frame that is known to hold few rows or was built from rows in the code (`df.limit(20).filter(ok("x"))`, `spark.createDataFrame([(1,), (2,)], ["x"]).filter(..)`): there are no files to skip. SQL text calling `schema.name(..)` is no longer taken for the UDF registered as `name`, and UDF002 / UDF014 name a UDF made in place by its factory (`UDF F.udf(…)`, was `UDF F…()`).
- UDF002, UDF013 and UDF014 now also see a function decorated with `@arrow_udf(..)`, and UDF013 leaves grouped-aggregate Arrow UDFs alone, as it does for pandas ones.
- UDF001 now reads function bodies of several statements, not only a single `return`: a None guard before the built-in (`if s is None: return None` then `return s.upper()`, also `if not s:`, `if s is not None:` with nothing after it), a value named first (`out = s.upper(); return out`), `if` / `elif` / `else` with simple tests and values (`F.when().otherwise()`) and a default for None written as statements (`F.coalesce()`). The same logic as an if-expression was already reported; `None if not s else s.lower()` and nested simple if-expressions now are too. Bodies with side effects, loops, `try`, `raise`, helper or library calls stay unreported.
- PRF029 now also reports a storage level chosen in an if / else or an if-expression when every choice is replicated (`df.persist(StorageLevel.MEMORY_ONLY_2 if fast else StorageLevel.DISK_ONLY_2)`); the message names each level. A choice with an unreplicated or unknown level stays quiet.
- PRF029 now also reports a replicated storage level passed to the pandas-on-Spark cache, `psdf.spark.persist(StorageLevel.MEMORY_AND_DISK_2)` (also `storage_level=` and `df.pandas_api().spark.persist(..)`): it stores every cached block twice like `df.persist(..)` does.
- PRF027 no longer reports a random sort capped right away (`df.orderBy(F.rand()).limit(100)`, `.first()`, `.head(n)`, `.take(n)`, SQL `ORDER BY rand() LIMIT 10` in the same query): Spark runs that as a top-K where each task keeps only n rows, not a global sort. The help now suggests putting the `limit(n)` right after the sort.
- PRF012 now also reports a column made with a random or nondeterministic function (`F.rand()`, `F.uuid()`, `F.monotonically_increasing_id()`, `F.expr("uuid()")`, a name holding one) between the explode and a filter that does not read the exploded values, with its own message: Spark does not push a filter through such a column, so every exploded row is made before the filter. A deterministic column there (`F.year("ts")`) stays quiet, and so does a filter that reads the random column.
- PRF027 now also reports a random sort spelled through a name (`key = F.rand(seed=7); df.orderBy(key)`), arithmetic (`F.rand() * 100`), `F.uuid()` / SQL `ORDER BY uuid()`, an alias (`F.rand().alias("r")`) or other random-value functions (`uniform`, `randstr`): Spark plans each as the same sampling job plus a full shuffle. A random value mixed with a column (`F.col("ts") + F.rand()`, `ORDER BY ts + rand()`) is no longer reported: that is a real sort key.
- PRF025 now also reports a `NOT IN` over the other query spellings, `NOT IN (FROM b SELECT k)` and `NOT IN (TABLE b)`, and the `!(k IN (SELECT ..))` negation: Spark plans them as the same null-aware anti join. `!(k NOT IN (SELECT ..))` (the negations cancel) is no longer reported. `CREATE TABLE t2 AS TABLE t1`, `.. AS FROM t1 SELECT ..` and `.. AS VALUES ..` now read as writes of `t2`, like `.. AS SELECT ..`.
- PRF023 now also reports a `pivot` whose `values` is a name bound only to `None` (`NO_VALUES = None; df.groupBy("k").pivot("c", NO_VALUES)`): like a missing list, Spark runs the extra job to find the values.
- PRF024 no longer reports `cube(..)` / `rollup(..)` on a DataFrame built from a few literal rows on the driver (`spark.createDataFrame([(1, 2, 3, 4, 5)], cols).cube(..)`): copying those rows costs nothing. The `spark.sql` form is unchanged.
- PRF026 now reads `spark.sql` distinct aggregates per query block: a scalar subquery in the select list (`SELECT count(DISTINCT a), (SELECT max(x) FROM u), count(DISTINCT b), count(DISTINCT c) FROM t`) no longer splits the outer SELECT's count, so that query is reported. `DISTINCT` inside a function that is not an aggregate (`my_udf(DISTINCT c)`) no longer counts as a distinct aggregate.
- PRF026 no longer counts `DISTINCT` on an aggregate that ignores duplicates (`MAX(DISTINCT a)`, `MIN(DISTINCT b)`, `COLLECT_SET(DISTINCT c)`, `first(distinct d)`): Spark drops that `DISTINCT` before planning, so it adds no copy of the input.
- Config rules: a later write of a value the setting can't take no longer marks an earlier finding as "set back later" (or "set again") and lowers it to info, whatever the key and however it is written: `spark.conf.set("spark.databricks.io.cache.enabled", "nope")`, `SparkConf().set("spark.driver.maxResultSize", "abc")`, a builder `config(..)` with such a value. The value fails when it is read, so it never undoes the earlier setting.

## [0.7.0] - 2026-12-19

- PRF022 (off by default) no longer reports a `SELECT *` query whose result is assigned through a projection that is not the chain's last step (`y = x.select("a").filter("a > 1")`, then `y.write..`): the select already pruned the columns.
- PRF010 no longer reports a `repartition(n)` before a Kafka write without a `topic` option (`df.repartition(8).write.format("kafka").option("kafka.bootstrap.servers", s).save()`, each row naming its topic): the partition count sets the number of producers there, not files, as it already did with a `topic` option.
- PRF022 (off by default) now also reports a `SELECT *` query cached and then run right away (`spark.sql("SELECT * FROM t").cache().count()`): the cache still stores every column. It no longer reports a cache that comes after a `select(..)` of some columns (`spark.sql("SELECT * FROM t").select("a").cache()`): that cache holds only those columns.
- PRF006, PRF008 and PRF009 now follow a frame through the unbound spelling of a join or union (`DataFrame.union(c, other)`, `DataFrame.join(a, c, "k")`, `DataFrame.intersect(self=c, other=a)`, also through a name holding the method) the same as `c.union(other)`: a cache handed on this way and never unpersisted is reported, and the call's result is typed as a DataFrame.
- PRF012 now reports an explode followed by a filter on other columns only when a `cache()` / `persist()` sits between them: without one, Spark's optimizer already moves the filter below the explode, so the plain `df.withColumn("i", F.explode(..)).filter(..)` is no longer reported.
- PRF012 now also reports a `checkpoint()` or `localCheckpoint()` between the explode and the filter (`df.withColumn("i", F.explode("items")).localCheckpoint().filter(F.col("country") == "ZA")`): a checkpoint stores every exploded row and stops Spark moving the filter below the explode, like a cache.
- PRF010 no longer reports a `repartition(n)` before a write to a topic (`format("kafka").option("topic", t)`, any topic option) or to a sink that stores nothing (`noop`, `console`, `memory`): only file and table writes, where the partition count sets the number of files, are reported.
- PRF010 no longer reports a `repartition(n)` before a JDBC write (`.jdbc(..)`, `format("jdbc")...save()`): there the partition count sets the number of database connections, not the number of files.
- COR010 no longer reports two sides that each keep exactly one column: `ids.union(pairs)` where `ids = df.select(row_id)` and `pairs = ...select(F.explode(..).alias(row_id))`, or `a.select(F.col("id")).subtract(b.select("other_id"))`. One column on each side always lines up by position. A `select` of a Column or of text built from string literals counts as one column; a star, a list or a parameter does not.
- COR010 again reports sides whose one `select` argument expands to several columns: a struct star (`F.col("addr.*")`, `"addr.*"`), `F.json_tuple(js, "a", "b")`, `F.inline(..)`, `F.posexplode(..)` or a generator aliased to two or more names (`.alias("p", "v")`). Only an argument that makes exactly one column (a plain Column, `F.json_tuple(js, "a")`, `F.explode(..).alias("x")`) counts as one column.
- COR010 now also reports the DataFrame set operations `intersect`, `intersectAll`, `subtract` and `exceptAll` (and `reduce(DataFrame.intersect, ..)` and the other fold spellings): Spark compares their columns by position like `union`, so a different column order silently keeps or removes the wrong rows. The message names the operation and offers no `unionByName` fix (there is no by-name variant); the same "same columns by construction" exemptions apply.
- COR010 no longer reports two sides that select the same references in the same order (`a.select(self.user_col, self.item_col).intersect(b.select(self.user_col, self.item_col))`, `select(k1, k2)` on both sides), and `intersectAll` / `exceptAll` now count as DataFrame-only method names when typing an unknown value (like `unionAll`).
- PRF008 now counts a cached frame read as a join or union side (`a.join(c, "k")`, `F.broadcast(c)`, `other=c`, `a.unionByName(c)`) or by `display(c)` as one read, by the action ending that chain, so such a cache read once is reported (it was treated as reused). A cache used twice in one chain counts once; a streaming query over the cache, or a temp view of a frame derived from it, counts as reuse.
- Code after an `if` / `match` arm that ends in `return`, `raise`, `continue` or `break` now counts as a separate path from that arm, and the two arms of an if-expression (`a if t else b`) are separate paths too. PRF006 no longer reports a frame used once before an early return and once after it (or once per if-expression arm, or once before `continue` and once after it in a loop body); PRF008 now reports a cache read once on each such path.
- PRF006 now follows a frame used as a join or union side written as `F.broadcast(df)` (any import spelling) or by keyword (`a.join(other=df, on="k")`), the same as `a.join(df, "k")` or `a.join(df.hint("broadcast"), "k")`: an expensive frame joined into two writes this way is reported. The same reading feeds PRF008 and PRF009.
- PRF009: `spark.sql("CLEAR CACHE")` now counts as clearing every cache, like `spark.catalog.clearCache()`.
- PRF008 counts reads in exclusive `if` / `else` or `match` arms once (`if f: c.count() else: c.collect()` is one read, now reported), counts `(c := df.cache()).count()` as a read (no longer reported when `c` is read once more), and the never-read message no longer claims the cache costs a materialisation.
- PRF006 no longer counts a frame used twice in one chain as two actions: `j.union(j).count()` or `j.join(j, "k").write...` runs one job.
- PRF003, PRF004 and PRF032 now read a join condition list held in a name (`conds = [a.x < b.y]; a.join(b, conds)`, also when filled later with `conds.append(..)` / `extend([..])`) and `functools.reduce(operator.and_, [..])` / `reduce(operator.or_, ..)` (or `lambda x, y: x & y`) as the AND / OR of the items, the same as writing them inline. A name bound on several paths, a list filled with items that are not written out, or a mix of column names and Columns stays unread.
- PRF002: the unsafe fix no longer turns `for c in cols: df = df.withColumnRenamed("value", f"value_{c}")` (a constant old name) into a `withColumnsRenamed` dict, which renamed to the last item instead of the first.
- PRF003 now reports a join whose condition is a name holding `None`, `True` or `F.lit(True)` on every path (`cond = None; a.join(b, cond)`), the same as writing it inline.
- PRF004 and PRF032 now read a negation the way Spark simplifies it: `~(a.id != b.id)`, `~~(a.id == b.id)` and SQL `NOT (a.id <> b.id)` are join keys, so such joins are no longer reported as having no equality.
- Pipeline reads are now typed DataFrames like `spark.read.table(..)` / `spark.readStream.table(..)`: `dlt.read(..)` / `dp.read(..)` give a batch frame, `dlt.read_stream(..)` / `dp.read_stream(..)` / `dlt.readStream(..)` a streaming one. Rules that need a known Spark frame (ACT001, ACT002, ACT003, ...) now check code on them, and DBX017 counts `dlt.readStream(..)` as a stream read.
- A batch action on a streaming frame (`spark.readStream…` or a pipeline stream read, and frames derived from them) is no longer reported as a job or a driver pull: `count()`, `collect()`, `first()`, `toPandas()`, `show()` and the like are rejected by Spark on a streaming frame ("Queries with streaming sources must be executed with writeStream.start()"), so ACT001, ACT002, ACT003, ACT007, ACT010 and the loop/pull rules stay silent there. `display(stream_df)` (a Databricks streaming display) is still reported.
- PRF001 / PRF002: the unsafe fix no longer rewrites a loop whose iterations chain through a list or a built name into one dict call: `for i in range(1, 4): df = df.withColumn(cols[i], F.col(cols[i - 1]) + 1)` (each iteration reads the previous one's column) and `for i in range(3): df = df.withColumnRenamed(f"v{i}", f"v{i + 1}")` (chained renames) gave a different frame after the rewrite. The findings are still reported.
- PRF003 now reports a join whose condition Spark folds to `true`, whatever its spelling: SQL text (`a.join(b, F.expr("true"))`, `F.expr("1 = 1")`), a comparison of two literals (`F.lit(1) == F.lit(1)`, previously reported by PRF004 as a join without an equality) and AND / OR / NOT over such literals. PRF004 no longer reports a comparison of two literals.
- IOD015 now reports a compressed csv / json / text read whose path is held in a name (`p = f"/raw/{day}.csv.gz"; spark.read.csv(p)`), when every binding of the name ends with the same extension; the finding shows the name's template (`/raw/{}.csv.gz`).

- ACT005, IOD006, PRF001 and PRF002 now count every loop around the code when deciding whether a loop is small (info): a literal pair inside a loop over a parameter (`for d in days: for t in ["a", "b"]: ...`) runs N x 2 times and is a warning like the single loop; nested literal loops are small only while their item counts multiply to at most `driver-loop-small-max`.
- PRF001 and PRF002 now see a loop that rebuilds the frame through `df.transform(..)` with a lambda or a same-file function returning a step chain (`df = df.transform(lambda d: d.withColumn(c, ..))`, `df = df.transform(add_flag, c)`) or through one temp name in the loop body (`tmp = df.withColumn(c, ..); df = tmp`). These shapes get no fix.

- PRF005 now reports windows without a partition in SQL text too: `F.expr("row_number() OVER (ORDER BY ts)")`, `selectExpr("sum(x) OVER ()")` and `spark.sql(..)` with such an `OVER` clause. A window in a query with `GROUP BY` (it runs over the grouped rows) is not reported.
- PRF005 and PRF031 now read SQL named windows (`OVER w` / `OVER (w)` with `WINDOW w AS (..)`, also `WINDOW w2 AS w1`) and treat literal `PARTITION BY` keys (`PARTITION BY 1`, `'x'`, `NULL`) as one partition: `row_number() OVER w .. WINDOW w AS (ORDER BY ts)` and `OVER (PARTITION BY 1 ORDER BY ts)` are reported by PRF005, and `collect_list(v) OVER w` over a running named window by PRF031. A window spec written `CLUSTER BY k` counts as partitioned.

## [0.6.0] - 2026-12-13

- PRF001's unsafe fix no longer rewrites a loop whose iterations build on each other into one `withColumns(..)`: an accumulating column (`for c in cols: df = df.withColumn("total", F.col("total") + F.col(c))`) or a value read from another iteration's column (`F.col(f"c{i - 1}")`) gave a different result after the rewrite. The finding is still reported.
- PRF005 now reports a window whose last `partitionBy` has only constant keys (`Window.partitionBy(F.lit(1)).orderBy("ts")`, also aliased or in a list): every row lands in the one partition, as with no `partitionBy()` at all. PRF031 gives such a window its unpartitioned wording.
- DataFrame `.hint(..)` and SQL `/*+ .. */` hint names are now read the way Spark reads them, the same for every rule: case-insensitive and not trimmed. A padded name (`hint(" shuffle_replicate_nl ")`) is an unrecognised hint Spark ignores, so PRF036 and the write-partitioning checks no longer count it; a broadcast hint name built from constants (`hint("broad" + "cast")`) or passed as `name=` now marks a small join side (PRF004, PRF032, UDF014), and a built-up partitioning hint name now counts in the write-partitioning checks.
- ACT009 now reports `frozenset(..)` of rows pulled from a DataFrame like `set(..)` (`frozenset(df.collect())`), and loops over a `frozenset({..})` literal count its items like a `set` literal: one table now says what each Python builtin does with a container's items.
- PDS006 now also reports `ffill()`, `bfill()`, `pad()`, `backfill()`, `interpolate()` and `autocorr()` on an un-grouped pandas-on-Spark frame: pyspark.pandas runs them over a window with no partition too, so every row goes through one task.
- PDS005 no longer reports setting `compute.ops_on_diff_frames` to true when `spark-version` is 4.0 or later: Spark 4.0 turned the option on by default, so the setting changes nothing.
- IOD019 now counts a write through a writer held in a name on an unannotated frame (`w = frame.write.mode("overwrite")` then `w.parquet(p)`) and a Spark 4 `df.mergeInto(..)….merge()` as writes without their own `maxRecordsPerFile`: a small session cap is no longer left unreported when the file's other writes set their own cap.
- PRF012 now sees every generator that multiplies rows, not only the explode family: `F.stack(..)`, `variant_explode`, and explode written as SQL text (`F.expr("explode(items) AS item")`, `selectExpr("posexplode(items) AS (p, item)")`), with the SQL alias read as the new column. `json_tuple` (one row per input row) is not reported.
- IOD015 now reports `.zstd` CSV / JSON / text reads (`spark.read.csv("x.csv.zstd")`): Spark 4.1 decodes that spelling as zstd, which cannot be split.
- Functions Spark calls back now get what Spark passes them, wherever they are written: an inline lambda or a name bound to a lambda passed to `writeStream.foreachBatch(..)`, a `@dp.foreach_batch_sink` / `@dlt.foreach_batch_sink` handler (the micro-batch DataFrame and batch id), the function `df.transform(f)` / `df.transform(lambda d: ..)` runs (the DataFrame itself; `df.transform(f, x)` passes `x` too), `df.foreach` / `writeStream.foreach` functions (a Row) and `applyInPandas` functions (pandas DataFrames, the group key first when the function takes one). Rules now check the code inside them: e.g. `batch.count() > 0` in a foreach_batch_sink handler gets ACT006 and `b.toPandas()` in a foreachBatch lambda gets ACT003. `df.transform(lambda d: d.limit(5))` keeps the lambda's row bound, so collecting it is no longer reported (ACT002 / ACT004).
- Loop-sensitive rules now share one reading of how often code runs. Code followed by an unconditional `break` (retry and first-match loops) or `return` runs once everywhere: PRF008 now reports a cache consumed once inside such a loop (`for t in tables: if ..: cached.write..; break`) as consumed only once. DBX017 counts datasets through every level of same-file helper calls (`make(t)` called from a loop in a helper that is itself called in a loop multiplies both counts), counts a helper defined and called inside one loop once (it was counted twice), counts a dataset def followed by `break` once, and treats a `while` loop around a dataset def as a loop of unknown length.
- A function passed to `writeStream.foreachBatch(..)` now has its first parameter read as a DataFrame (the micro-batch), so every rule checks the code inside it: e.g. IOD003 now reports `batch.coalesce(1).write...` in a foreachBatch function.
- IOD002: a `predicates` option (`.option("predicates", ..)`, `options(predicates=..)`, a key in `properties=`) no longer hides an unpartitioned JDBC read; only the `predicates=` argument of `jdbc()` splits it.

- Readers and writers named with Spark's older provider or class names now count as the built-in format: `format("com.databricks.spark.csv")`, `"com.databricks.spark.xml"`, `"org.apache.spark.sql.json"`, `"org.apache.spark.sql.parquet"`, `"com.databricks.spark.avro"` and the `...FileFormat` class names. IOD001 now reports a schema-inferring CSV / JSON / XML read written that way, and every other rule that asks for a read's format sees it too.
- DBX017 now counts pipeline datasets made by a helper function the file calls several times (`def make(name): @dp.table(name=name) ...` then `for n in NAMES: make(n)`, a comprehension or repeated calls). It no longer counts a temporary view (`@dp.temporary_view`, `@dlt.view`: it runs inside each reader's query), a one-time backfill flow (`@dp.append_flow(.., once=True)`), or the same dataset name defined twice on `if` / `else` arms.
- DBX016 no longer reports a `for` loop over a table listing that does work for every table besides testing one name (`if t.name == x: continue` followed by more statements, an `else` branch, a branch testing another field), nor a listing held in a name and then looked up for many names inside a loop (listed once). Loops that only test names, or only skip rows (`if t.isTemporary: continue`), are still reported.
- Fixes that insert a `pyspark.sql.functions` name (DBX003, PRF015) now use the closest module import: `F.col(..)` from `import pyspark.sql.functions as F` instead of `pyspark.sql.functions.col(..)` when the file also has `import pyspark`.
- SQL text, reader paths and option / conf values are now read however the string is built: `+` (also with a prefix held in a name), `.format(..)`, `%` formatting, f-string fields holding a constant, `str(..)` and agreeing if-expression arms. `spark.sql("MSCK REPAIR TABLE " + t)`, `spark.sql("OPTIMIZE {} ZORDER BY (..)".format(t))` and `spark.sql("... %s" % t)` now get the same findings as the literal (ACT001 eager-sql, IOD018, IOD020, SQL `SET` / `RESET` settings), and `spark.read.csv("/raw/" + day + ".csv.gz")` / `.format` / `%` paths get IOD015.
- COR002 (`and` / `or` / `not` on Columns) and COR001 (`== None`, `isin(.., None)`) now count Columns typed only by their use (`frame.a` on a parameter used as a DataFrame), the same as COR002's chained-comparison check: `(frame.a > 1) and (frame.b < 3)`, `not (frame.a > 1)`, `frame.a == None` and `frame.a.isin("x", None)` are now reported. Join conditions on such frames are read too, so PRF004 (no equality predicate) and PRF032 (ORed equalities) now report them. A pandas attribute read on a name only guessed to be a DataFrame (`not data_df.empty`) is still not a Column.
- DBX002's fix for `df.rdd.isEmpty()` (→ `df.isEmpty()`, Spark 3.3+) is now safe, like ACT006's fix for the same call: it applies with plain `--fix`.
- Fixes now spell the names they insert by what reaches the edited line: DBX001 no longer rewrites `sc.version` / `sc.appName` onto a `spark` that holds something else there (a parameter of unknown type, `spark = {..}` earlier in the notebook) and uses another name holding the session when there is one; DBX003 and PRF015 now also fix directly imported `input_file_name()` / `collect_list(..)` (→ `col("_metadata.file_path")` / `F.collect_set(..)`, through `F`, `sf`, `pyspark.sql.functions` or a direct import of `col` / `collect_set`), and offer no fix when no such name reaches the line.
- COR010 no longer reports a union of frames that add, drop or rename the same constant-named columns on the same frame (`df.withColumn("fold", F.lit(0)).union(df.withColumn("fold", F.lit(1)))`, `df.drop("t").union(df.filter(..).drop("t"))`), nor a fold over such frames (`reduce(DataFrame.union, [df.withColumn("fold", F.lit(i)) for i in range(3)])`, also as a literal list); a column name read from the comprehension variable is still reported.
- COR010 no longer reports a fold over a comprehension whose items keep one frame's columns through a `left_semi` / `left_anti` join or a `unionByName` (`reduce(DataFrame.union, [df.join(d, "id", "left_semi") for d in dims])`, `[df.unionByName(d) for d in dims]`), as it already did for the same frames written as a literal list.
- DBX002 now offers fixes (with `--unsafe-fixes`) for `df.rdd.count()` (→ `df.count()`) and `df.rdd.map(lambda r: (k, v)).collectAsMap()` (→ `dict((k, v) for r in df.collect())`).
- DBX001 now offers fixes (with `--unsafe-fixes`) for `spark.sparkContext.version` (→ `spark.version`) and `spark.sparkContext.appName` (→ `spark.conf.get("spark.app.name")`), and for `sc.version` / `sc.appName` in notebooks.
- COR016 now reads a regex built in other ways: a pattern or replacement held in a name (`WORD = "\bword\b"` then `re.compile(WORD)`, reported where the literal is written, no fix), joined with `+`, `%` or `.format(..)`, picked by an if-expression or inserted into an f-string. It also reads the replacement of a compiled pattern's `sub` / `subn` (`re.compile("(a)b").sub("\1", s)`) and the third-party `regex` module.
- COR001 reads one NULL answer for Python and SQL: a name bound to `F.lit(None)` (`NULL = F.lit(None)` then `F.col("x") == NULL`), `.alias(..)` / `.name(..)` around a NULL literal, and SQL `CAST(NULL AS t)` / `NULL::t` (`x = CAST(NULL AS INT)`, `x IN (1, CAST(NULL AS INT))`) are now reported. `isin(..)` items are read through a list held in a name (`isin(VALS)`), a `*spread` (`isin(*["a", None])`) and later `append`s. A test held in a name and only read negated (`cond = F.col("x").isin("a", None)` then `filter(~cond)`) and SQL `NOT (x IN (1, NULL))` now get the "never true" message (`~isin()` / `NOT IN`) instead of "never matches a NULL value"; `~(a & col.isin(.., None))` keeps the plain message (it can be true).
- COR007 now reports a discarded query or source (`spark.sql("SELECT ..")` as a bare statement, `spark.table(t)`, `spark.read.parquet(p)`, `spark.range(n)`, `spark.createDataFrame(..)`) and a discarded RDD step (`rdd.map(f)`, `sc.textFile(p)`); `spark.sql(..)` with any other statement (`INSERT`, `CREATE`, `SET`, ...) is not reported. The last statement of a notebook cell is no longer reported (the notebook displays it); a writer chain that never runs still is.
- COR003 now fixes partly parenthesised conditions (`F.col("a") > 1 & (F.col("b") < 2) | (F.col("c") == 3)` becomes `(F.col("a") > 1) & (F.col("b") < 2) | (F.col("c") == 3)`); it no longer offers a fix for an `in` / `is` comparison, where the parenthesised result still fails.
- COR002 now reports a chained comparison on a Column (`1 < F.col("a") < 5`, which Python runs as `(1 < F.col("a")) and (F.col("a") < 5)` and which raises "Cannot convert column into bool"), with a fix to `(1 < F.col("a")) & (F.col("a") < 5)`. A Column's item, field or slice (`F.col("m")["k"]`) is now known to be a Column.
- COR001 now reports `None` in a Column `isin(..)` list (`F.col("s").isin("a", None)` never matches a NULL value; under `~` the test is never true) and `NULL` in a literal SQL `IN (..)` / `NOT IN (..)` list. A name bound only to `None` now counts as `None` (`F.col("a") == MISSING`).
- CFG022 now also reports Delta's OPTIMIZE / auto compaction target sizes (`spark.databricks.delta.optimize.maxFileSize`, `spark.databricks.delta.autoCompact.maxFileSize`) set below 16 MB.
- CFG020 no longer reports a session default `spark.databricks.delta.properties.defaults.dataSkippingNumIndexedCols` = 0 / -1 while a non-empty `...defaults.dataSkippingStatsColumns` is in force (the column list wins on every new table, as it already did inside one `TBLPROPERTIES` statement). Lakeflow pipeline table properties are also read from `create_table`, `create_target_table` and `create_streaming_live_table` under both `dlt` and `pyspark.pipelines`; DBX017 counts `@dp.update_flow` / `@dp.replace_flow` flows and no longer recognises a `streaming_table` decorator (no pipeline API has one).
- Config-value rules treat every spelling of a setting as one setting when deciding "set back later": a later write under the older name Spark still reads (`spark.sql.adaptive.shuffle.targetPostShuffleInputSize` then `spark.sql.adaptive.advisoryPartitionSizeInBytes`) or under the Databricks spelling (`spark.databricks.optimizer.adaptive.enabled` after `spark.sql.adaptive.enabled`) now makes the earlier finding info with the "Set back later" note. A `spark.conf.set` / SQL `SET` value a `spark.sql.*` setting cannot take (`spark.sql.adaptive.enabled = "nope"`, which Spark refuses) no longer sets an earlier write back, and IOD001 / STM001 no longer read it as the value in force (Databricks-only keys and Databricks' `auto` shuffle partitions still count). A bare `spark.sql("RESET")` now sets back every earlier runtime setting: the config-value finding becomes info, and STM001 reports a streaming query started after it when only the reset session default gave it a checkpoint.
- CFG021 now says when an excluded-rules list changes nothing (short rule names, or rules Spark never excludes) and names only the rules really excluded.
- CFG020 no longer reports `delta.dataSkippingNumIndexedCols = 0` / `-1` when the same statement also sets a non-empty `delta.dataSkippingStatsColumns` (the column list wins), and now reports an empty `spark.databricks.delta.properties.defaults.dataSkippingStatsColumns` session default.
- Config-value messages show a setting's value and its default in the same unit: CFG016 says `raised to 1 h (default 5 min)` (was `default 300 s`) and CFG017 `raised to 32 GB (default 1 GB)` (was `default 1g`). Settings are read by the kind of value Spark expects (switch, size, duration, number, fixed choice, free text, name list), so a quoted SQL `SET` value of a free-text or list setting (`spark.sql.optimizer.excludedRules`, the state store class) now counts as set, like a quoted checkpoint path.
- IOD001 and STM001 skip a `spark.sql("SET k = 'v'")` write that Spark rejects (a quoted value on a boolean, numeric or enum key) when they read the session setting in force at a call, as the config-value rules already did for "set back later": `SET spark.sql.streaming.schemaInference = 'true'` before a streaming read no longer turns the schema inference on. A quoted `spark.sql.streaming.checkpointLocation` path still counts as set.
- Config-value rules read `spark.sql("RESET k")` like `spark.conf.unset(k)`: an earlier write of `k` in the file now counts as set back (reported as info with the "Set back later" note), and `RESET k` of a launch-time key on a running session is reported by CFG003 like `conf.unset(k)`. Values in force at a call (IOD001, STM001) also go back to the default after it.
- CFG009, CFG019, CFG020 and CFG022 also read the table properties of Lakeflow pipeline datasets (`@dlt.table(table_properties={..})`, `@dp.materialized_view(..)`, `create_streaming_table(..)`).
- IOD019 reads a writer's `maxRecordsPerFile` option as Spark does: text Spark refuses (`"10_000"`) is no longer reported as a 10000-row cap. A small session `spark.sql.files.maxRecordsPerFile` is no longer reported when every write in the file sets its own `maxRecordsPerFile` option (it is still reported in a file without writes, such as a shared setup notebook).
- ACT007 now reports a discarded RDD action (`rdd.collect()`, `rdd.count()` as a statement) with the same message as for a DataFrame. ACT007 and COR007 now also read values thrown away inside a statement: either arm of a conditional expression (`df.count() if flag else None`), a comprehension's element (`[spark.table(t).count() for t in tables]`) and the items of a tuple / list / set (`(df.select("a"), df.select("b"))`); in a notebook, a cell-final statement of those shapes stays displayed, not discarded.
- COR010 now reports every spelling of a union by position: `reduce(lambda x, y: x.union(y), frames)` over DataFrames and the unbound `DataFrame.union(a, b)` (also through a name holding it), not only `a.union(b)` and `reduce(DataFrame.union, frames)`.
- COR010 no longer reports `reduce(DataFrame.union, ..)` / `reduce(lambda x, y: x.union(y), ..)` over a list whose frames all have the same columns by construction (a comprehension of filters of one frame, a slice of it, a literal list of agreeing frames).
- COR002 reports a chained comparison (`1 < frame.a < 5`) on a Column typed from its use (a parameter used as a DataFrame), as COR003 already did for the same Column with `& frame.b` appended; both rules share one reading of the comparison. A join / filter condition that is such a chain (it raises before Spark sees it) no longer gives join-key verdicts.
- IOD001 now reports a Parquet / ORC read without an explicit schema that runs under a session-wide `spark.sql.parquet.mergeSchema` / `spark.sql.orc.mergeSchema` = true (`spark.conf.set` or SQL `SET` earlier in the file), at each such read with the same message as the `mergeSchema` reader option; a read's own `mergeSchema` option still wins over the session setting.

## [0.5.0] - 2026-12-05

- Config-value rules (CFG017, CFG018 and other launch-time settings) no longer treat a write to a second `SparkSession.builder` or another `SparkConf` as setting an earlier one back: those configure a different (or an already running) session, so the earlier finding keeps its severity. A later write to the same builder chain or `SparkConf` object still downgrades it to info, now with a note that the value is replaced before the session starts.
- Config-value rules read `spark.sql("SET k = v")` values the way Spark stores them: a `'..'` / `".."` string keeps its quotes, so `SET spark.sql.adaptive.enabled = 'false'` (which Spark rejects as not a boolean) is no longer reported and no longer counts as setting an earlier write back; a backquoted value (`` SET k = `false` ``) still is read. CFG016's documentation lists the values Spark rejects.
- CFG015 also reports `spark.sql.exchange.reuse` set to `false`: Spark's dynamic partition pruning reuses the join's broadcast by default, so it stops working too, and a subplan used twice in one query runs its shuffle again.
- IOD001 and STM001 read the session setting in force at the call: the last write before it in the file. IOD001 now reports the error variant ("fails at runtime") when `spark.sql.streaming.schemaInference` is set to `false`, set only after the read, or unset again; STM001 no longer accepts a session `spark.sql.streaming.checkpointLocation` set after the query's `start()` / `toTable()` (or unset before it).
- IOD001 no longer reports a read that is only asked for its plan or status (`spark.read.json(p).explain()`, `.isStreaming`, `.storageLevel`, `.is_cached`), as it already did for `.schema` / `.columns` / `.dtypes` / `.printSchema()`: no job reads the rows. IOD001 and PRF008 now share one list of uses that do not consume a frame.
- CFG014 help notes that on Photon compute the cost falls on the parts of a query that run in the Spark engine.
- CFG013 no longer reports `minPartitionNum` values that do no harm (`1`) or that Spark rejects (0, negatives, text); the Spark 2.x key `spark.sql.adaptive.minNumPostShufflePartitions` gets its own message (Spark 3.0 and later ignore it), and the main message describes what the setting does in Apache Spark.
- Config size messages (CFG007, CFG012, CFG017, CFG022) show the size exactly: a value just past a threshold reads `1025 MB` instead of a rounded `1.0 GB`.
- Config-value rules (CFG001-CFG022, STM011, IOD019, PDS005) no longer judge a setting that cannot take effect: a launch-time key (`spark.driver.maxResultSize`, `spark.shuffle.compress`, ...) set by `SparkSession.builder.config(..)` / `SparkConf()` in a notebook whose session already runs now gets only CFG003 (no CFG017 / CFG018 next to it), and such writes, or runtime `spark.conf.set` / SQL `SET` of a launch-time key, no longer count as "set back later in this file": the earlier finding keeps its severity.
- IOD020 follows a Delta OPTIMIZE builder held in a name (`opt = dt.optimize().where(..)` then `opt.executeZOrderBy(..)`), like the inline chain. Delta OPTIMIZE / merge / create builders picked in an if-expression (`b = dt.optimize() if full else dt.optimize().where(..)`) now count as run by their `execute*()` call (ACT001).
- PRF022 no longer reports a `SELECT *` frame whose result is cut down by `rollup(..)` / `cube(..)` and a grouped aggregate (`.sum()`, `.max()`, ...) before the collect or write.
- CFG009, CFG019 and CFG020 now also read Delta table properties set with `df.writeTo(t).tableProperty(k, v)` and `DeltaTable.create(spark)...property(k, v)`.
- CFG008 also reports the CSV, JSON and Avro filter-pushdown switches (`spark.sql.csv.filterPushdown.enabled`, `spark.sql.json.filterPushdown.enabled`, `spark.sql.avro.filterPushdown.enabled`) set to false, at info level with its own message: those readers then convert every row before the filter drops it.
- CFG003 now covers Spark core's own config families set on a running session (`spark.shuffle.*`, `spark.task.*`, `spark.speculation*`, `spark.network.*`, `spark.rpc.*`, `spark.kryo*`, `spark.python.*`, `spark.ui.*`, `spark.eventLog.*`, `spark.io.*`, `spark.rdd.*`, `spark.broadcast.*`, `spark.files.*`, `spark.checkpoint.*`, `spark.executorEnv.*`, `spark.scheduler.mode`, ...): Spark rejects or ignores them after start-up, as it does for `spark.executor.*`. `spark.storage.*` stays unreported (Azure Synapse reads `spark.storage.synapse.*` at runtime).
- CFG001 also reports Databricks' own AQE switch `spark.databricks.optimizer.adaptive.enabled` set to false (any form the config matcher reads); the message names the key that was written.
- ACT015 reports exact quantiles on receivers typed only by name or usage (an unannotated `def f(df): df.approxQuantile(.., 0.0)`, also through `df.stat`): `approxQuantile` exists only on DataFrames, so the call is the evidence (one Spark-call verdict shared with COR007).
- ACT006 and ACT011 agree on `.rdd`: ACT006 now reports `r = df.rdd` then `r.isEmpty()` (without a fix) and no longer reports `small.rdd.isEmpty()` on a frame that fits the driver. ACT015 reads the frame under a `df.stat` handle held in a name; PRF035 also reports `cube()` / `rollup()` with no columns before `applyInPandas` and friends.
- DBX016 follows listings held in names and if-expression arms: `shown = spark.sql("SHOW TABLES IN db")` then `shown.filter(..)` (or `.collect()` and an existence check over the rows), and `tabs = spark.catalog.listTables(db)` read only by `any(t.name == x for t in tabs)`, are now reported like the inline forms. ACT011 follows every binding of a held RDD (each must start at `<frame>.rdd` of a frame that does not fit the driver) and PRF035 every binding of a held grouping.
- ACT010 now reads a streaming query's debug sink from the format the query ends up with, once per query at its `start()` / `toTable()`: `format("Console")` and `start(format="MEMORY")` are reported in any case, and `.format("console").format("delta").start(p)` (a later format wins) no longer is. No unsafe delete fix is offered on a debug sink any more (as documented). The sink kinds (console / memory: debug, noop: benchmark) live in the shared format table, which STM001 reads too.
- ACT015 no longer reports exact quantiles of a frame that fits the driver (a literal `createDataFrame`, a small `range`, `limit(n)`, a one-row aggregate), where the exact pass is cheap.
- ACT011 follows RDDs held in a name bound once: `pairs = df.rdd.map(..)` then `pairs.collectAsMap()` (and `r = df.rdd; r.collect()`, without a fix) is now reported like the inline chain.
- ACT010 now reports a console / memory streaming sink given as the format of `start(..)` (`writeStream.start(format="console")`), not only through `.format(..)`.
- ACT009 reads the index and slice bounds of `collect()[..]` through constants: `df.collect()[:TOP_N]` with `TOP_N = 5` (and `[LAST]`, `[FIRST:TOP_N]`) is now reported like `[:5]`, with the `take(TOP_N)` fix.
- ACT004, ACT008 and ACT009 agree on "a few of the pulled rows": a slice bounded from either end (`rows[:5]`, `rows[-3:]`) or one row is no longer reported by ACT008 (`isin([r.id for r in rows[:5]])`, a joined `IN (..)` list of them) or ACT009 (`sum(r.v for r in rows[:5])`), as ACT004 already did for the loop; `for r in rows[:-1]` (all rows but one) is now reported by ACT004 and `rows[-3:]` no longer. ACT008 also reports collected values built inline in an f-string hole of SQL text (`spark.sql(f"... IN {tuple(r.id for r in df.collect())}")`, `({','.join(str(r.id) for r in df.collect())})`), and no longer reports one row's field interpolated (`{rows[0].id}`).
- ACT008 now also reports collected values joined into one string first (`ids_sql = ",".join(map(str, ids))`, then `spark.sql(f"... IN ({ids_sql})")`) and `.tolist()` of a held pandas `unique()` array.
- A `spark.sql` inline table (`SELECT * FROM VALUES (1), (2) AS t(a)`) now counts as driver data: collecting, counting, converting or displaying it is no longer reported (ACT002, ACT003, ACT007, ACT010).
- ACT004 follows pandas frames derived from a pulled frame: `df.toPandas().sort_values("a").iterrows()`, `pdf.dropna().itertuples()`, `pdf[pdf.a > 1].itertuples()`, `pdf.fillna(0).to_dict("records")` (any method that returns a frame of the same kind, and boolean row masks) are now reported like `pdf.iterrows()`, and so is `for r in iter(df.collect())`. `head(n)` results stay quiet.
- IOD017 reads the partition count at a JDBC write the way IOD003 does: a `coalesce(8)` / `repartition(16)` below `sample`, `mapInPandas`, `sortWithinPartitions` or `checkpoint`, a partitioning hint (`hint("coalesce", 4)`), `repartitionByRange(8, ..)`, and a frame bound on several paths (`if ..: out = df.coalesce(8) else: out = df.coalesce(4)`) now count as a capped connection count, so those writes are no longer reported.
- IOD003, PRF010 and IOD017 read each arm of an if-expression as a way the written frame is built: `(df.coalesce(1) if x else df.select("a").coalesce(1)).write...` is now reported by IOD003 (every arm ends in one partition), `df.repartition(4) if x else df.repartition(4)` by PRF010 (the step both arms share), and `df.coalesce(8) if x else df.coalesce(4)` no longer by IOD017.
- ACT004 no longer reports a loop over a pandas frame's `items()` (`for name, column in df.toPandas().items()`): it yields one `(label, column)` pair per column, not one per row. ACT003 still reports the `toPandas()`.
- The type checker reads every data origin from one table: `ps.sql("... LIMIT 5")` now gets the same row bound as `spark.sql` (ACT003 no longer reports its `to_pandas()`), `sc.range(5)` is bounded like `spark.range(5)`, `ps.DataFrame([[..], ..])` / `ps.Series([..])` get a row bound from their data, and `sc.parallelize(rows)` of a Python list of unknown length counts as driver data like `createDataFrame(rows)` (IOD016 no longer reports `spark.read.json(sc.parallelize(rows))` over such a list; `sc.parallelize(range(n))` stays unbounded).
- PRF002 reads a frame rebuilt once per item the way PRF001 does: `functools.reduce(lambda acc, c: acc.withColumnRenamed(c, ..), cols, df)` (and `reduce(DataFrame.drop, cols, df)`) is now reported like the `for` loop, and the loop step is read from the transformation table, so `fillna` / `replace` / `dropna` called on the frame (not only through `df.na`) and `withMetadata` are reported too. The reduce forms of PRF001 and PRF002 are info over a few literal items, like the loop.
- Row facts (a small row bound, driver-built data, a limit, a reducing step) now survive every call that changes the type but not the rows: `to_spark()`, `pandas_api()`, `rdd.toDF()`, `df.toJSON()`, `groupBy(..)` and its aggregate, writers, `list(..)` / `sorted(..)`, and the pulls `collect()` / `toPandas()` / `to_pandas()`. ACT002 no longer reports `ps.range(5).to_spark().collect()` or `ps.DataFrame({..}).to_spark().collect()`, and ACT003 no longer reports `spark.range(5).pandas_api().to_pandas()` or `spark.createDataFrame([..]).pandas_api().to_pandas()`.
- Aggregate selects get the same one-row answer however they are spelled: one function catalogue and one "one value per group" reading serve Column expressions and SQL select items. ACT002 (and the other driver-pull rules) no longer report `selectExpr("round(avg(x), 2)")`, `SELECT round(avg(x), 2) FROM t`, `SELECT 1 + sum(x) FROM t`, `SELECT product(x) FROM t`, `F.array_agg("x")`, `try_sum` / `try_avg` in either form, `F.expr("count(*)")`, `select(F.sum("x"), F.lit(1))` or `SELECT 'all' AS k, count(*) FROM t`; `SELECT sum(x) + y FROM t` (a column next to the aggregate) is now reported.
- PRF004, PRF032, UDF014 and DBX016 read join / filter conditions through one condition tree, the same for Column expressions and `F.expr` text. An equality inside an OR or under `~` / `NOT` is no join key: PRF004 now reports `(a.k == b.k) | (a.x < b.y)` and `~(a.k == b.k)` (PRF032 wins over PRF004 at a join whose OR holds an equality, so presets still show one finding). Column variables are followed anywhere in a condition (`~cond`, `key & cond`; four names in a row for the whole condition, was three for PRF004), a key shared by every OR branch through a variable no longer gets PRF032, `F.col("tableName") == x` held in a variable now gets DBX016, and a chained comparison `a == b == c` reads as two equalities everywhere.
- `spark.sql` / `ps.sql` queries get their row facts the way a DataFrame chain does, step by step: a top-level `EXCEPT` / `INTERSECT` keeps a subset of its first branch like `subtract()` / `intersect()` (IOD003 now notes `coalesce(1)` before writing such a query at info, as for `df.subtract(..)`), `DISTINCT` / `WHERE` survive a trailing `LIMIT`, an aggregate-only query over a join or a CTE counts as one row (a `LIMIT` after it no longer makes it a cheap preview), and a select list of plain names or `AS` aliases is the frame's column list (COR010 no longer reports `spark.sql("SELECT a, b FROM t").union(other.select("a", "b"))`).
- pandas-on-Spark methods that bring the data to the driver now count as pulls of every row: `psdf.to_dict(..)`, `psdf["a"].to_list()` / `tolist()` get ACT003, a loop over `psdf.iterrows()` / `itertuples()` / `to_dict("records")` gets ACT004, and their values fed into `isin(..)` get ACT008. Selecting columns of a pandas-on-Spark frame (`psdf["a"]`, `psdf[["a", "b"]]`, `psdf[mask]`) keeps the frame's row facts, so a small frame's column (`ps.DataFrame({..})["a"].to_pandas()`) is no longer reported.
- ACT006 (count-for-emptiness) now also reports a count compared with a name holding 0 or 1 (`if df.count() == ZERO:`) or with a float zero.
- UDF013 reads a pandas UDF's evaluation kind the way pyspark does: grouped aggregates written as a decorator (`@pandas_udf("double", PandasUDFType.GROUPED_AGG)`, `functionType=` keyword), as type hints (`def f(v: pd.Series) -> float`), with `PythonEvalType.SQL_*` names or the number, or called inline are no longer reported for taking the whole row. A UDF registered with `spark.udf.register("n", f, "string")` is now reported (its return type was read as a function type). UDF011 picks its message the same way (a given `functionType` wins over hints).
- `spark.sql(..)` statements are read once and classified like Python actions: a DML statement after common table expressions (`WITH s AS (..) INSERT INTO t ..`, `.. MERGE INTO`, `.. DELETE FROM`) is a write. ACT005 now reports SQL writes (`INSERT`, `MERGE`, `DELETE`, `UPDATE`, `CREATE TABLE .. AS`, `COPY INTO`) and table maintenance (`OPTIMIZE`, `VACUUM`, `ANALYZE`, `REPAIR TABLE`, ...) run inside a loop, like `DeltaTable.forName(..).optimize()` (IOD018 wins over ACT005 at a `REPAIR TABLE` in a loop); ACT004 counts such a statement in a row loop as a job per row (a `DROP TABLE` / `ALTER` is no job). ACT001 also lists `WITH .. INSERT`, `UNCACHE`, `REPAIR TABLE`, `RESTORE`, `REORG`, `FSCK`, `CONVERT TO DELTA`, `COMMENT ON`, `GRANT` / `REVOKE` as eager SQL. ACT010 (and ACT001) no longer report showing a statement's own result (`display(spark.sql("OPTIMIZE t"))`, `spark.sql("ALTER TABLE ..").show()`): it is computed when the statement runs.
- Readers and writers name their format the same way for every rule: `format(source="csv")` (and `using(provider=..)` on `writeTo`) is now read like `format("csv")` (IOD001, IOD015 and the other reader/writer rules see it), and PRF006 now counts `spark.read.load(p, format="csv")` / `load(p, "json")` and `format(source="csv")` as a costly read, like `format("csv")`.

- Config values are read exactly as Spark reads them, through one shared parser: sizes accept Spark's `ki`/`kib`-style suffixes (`"4GiB"`, `"2048mi"`) and no longer read values beyond Spark's range (`"8192p"`); durations accept only Spark's suffixes (`us`, `ms`, `s`, `m`, `min`, `h`, `d`) and count whole seconds, so CFG016 no longer reports `"600secs"`, `"2hours"` or `"300999ms"` (300 s, the default); booleans may carry surrounding whitespace (`"FALSE\n"`).

## [0.4.0] - 2026-11-29

- ACT003 no longer reports `to_pandas()` / `to_numpy()` on pandas-on-Spark data with a small constant row count (`ps.range(10)`) or built from driver data (`ps.DataFrame({..})`, `ps.Series([..])`, `ps.from_pandas(pdf)`); `spark.range` now also reads `start=` / `end=` / `step=`.
- Config rules (CFG*, STM011, PDS005, ...) now read keys and values built from constants with `+` or f-strings (`PKG + ".HDFSBackedStateStoreProvider"`, `f"{PREFIX}.enabled"`).
- IOD006 now reads the table of a `format("jdbc")` write from its `dbtable` option, and JDBC appends in a loop get their own message (connections and insert batches, not small files).
- DBX017 groups streamed sources by the same address as the IO rules: a table or topic name held in a constant, backticked table names (`` `bronze`.`clicks` ``), a path with a trailing `/` and a path given as a `path` option now count as the same source as their plain spellings.
- PRF001 / PRF002 report a loop over a literal or constant list of at most `driver-loop-small-max` items (default 10) as info, the same "few iterations" test ACT005 / IOD006 use: the option now applies to them, and a name holding a short literal list (`cols = ["a", "b"]`; also starred constant parts, `zip` / `enumerate` / `sorted` of them) counts (was: at most 3 items written in the loop header). DBX017 counts the datasets of a loop over a constant iterable the same way (a local name, starred parts and `zip` are followed; a module constant filled in place no longer counts as its literal length).
- DBX016 reads `SHOW TABLES` / `SHOW SCHEMAS` filters through the SQL condition parser and the column reader: `.where("'orders' = tableName")`, `tableName <=> 'x'` and `F.col("tableName").eqNullSafe(x)` are now reported, while text that only mentions `tableName =` inside a SQL string or comment, or in an `F.lit(..)`, no longer counts. Collected `SHOW TABLES` rows are also followed through `list(..)` / `sorted(..)` and a name read only by the lookup (`rows = spark.sql("SHOW TABLES IN db").collect()` then `name in [r.tableName for r in rows]`).
- UDF006 reads what a UDF returns through the type checker and one shared table of Python results: a return value held in a name or a typed parameter (`n = len(s); return n`, `def f(x: int): return x`), `isinstance(..)` / `any(..)` / `hash(..)`-style builtins and annotations such as `-> "list"` or `-> Sequence[int]` now count as non-string (warning instead of the unknown-return info), and a function returning only `print(..)` or a string held in a name is no longer reported. The type checker also types `json.dumps(..)` and more `str` methods (`title`, `zfill`, `splitlines`, `find`, ...) on strings.
- PRF006 asks the same "is the plan behind this frame expensive?" answer as the rest of the linter (a shuffling / joining / Python step, expensive SQL, a csv / json / jdbc / xml read, a Python UDF or a window in a step's arguments) and follows the names a frame is built from through every binding on the shared name budget (4 names in a row, was 6).
- IOD019 reads a writer's `maxRecordsPerFile` value like the session setting's: folded arithmetic (`CAP = 10 * 1000`) and a name bound on several branches to the same number are now reported; `True` and floats are not row counts.
- STM002 reads `once` held in a constant (`ONCE = True` ... `trigger(once=ONCE)`), and a trigger argument given as `None` (`trigger(processingTime=None, once=True)`) no longer counts as a second trigger, so that call now gets the `availableNow=True` fix.
- CFG001 and the other config-value rules read settings added to a constant dict or list after its literal when it is applied in a loop or with `SparkConf().setAll(..)` (`SETTINGS["k"] = "v"`, `PAIRS.append((k, v))`, `extend` / `update` / `setdefault`).
- UDF006 reads return annotations like the type checker does: string annotations are parsed (`-> "Optional[int]"`), `Annotated[..]` / `Final[..]` are unwrapped, an unimported `Optional` / `Union` / `Sequence` reads as the `typing` name, and every list-like generic (`Iterator[str]`, `Collection[..]`) is a list. A UDF annotated `-> "Optional[int]"` now gets the non-string warning, and one annotated `-> "Optional[str]"` or `-> Annotated[str, ..]` is no longer reported.
- One count of "how many items does this hold?" for row bounds, loop lengths and Z-order keys: `spark.createDataFrame(rows)` now gets the same row bound as `sc.parallelize(rows)` (a name holding a list, `*spread` parts), a list filled in a loop (`rows.append(r)`) no longer counts as its literal even when the frame built from it is held in a name, and IOD020 counts `executeZOrderBy` columns held in a name or spread with `*cols` (`ZCOLS = [..]`, `executeZOrderBy(*ZCOLS)`).
- Python string values (table names, paths, topics, option and config values, the `hint` name, pandas-on-Spark option keys) are read by one reader: `+` of constants and f-strings whose holes are constants now count (`spark.read.csv(f"{RAW}/a.csv.gz")`, `hint(KIND + "_nl")`, `option("maxRecordsPerFile", str(CAP))`), a literal that really contains `{}` is no longer taken for a dynamic name, and an f-string built from a parameter is unknown instead of a half-filled text (IOD015 still reads the extension such a path ends with). Affects IOD015, IOD019, PRF036, PDS005, DBX017 and the IO/config rules that read option values.
- Arguments held in constants are read like literals in the remaining places: `spark.range(N)` / `spark.range(0, N)` and `rdd.take(N)` (also `takeOrdered` / `top` / `takeSample`) get their row bound (so a small range fits the driver for ACT002 / ACT003 / ACT004 / ACT010 / PRF006), window frame bounds (PRF031: `rowsBetween(START, 0)`, and ints too large for any machine integer still count as the partition start), the pair index of `map(lambda kv: kv[I])` / `itemgetter(I)` (IOD016), `repartition(N, "k")` partition counts (not a key), the Auto Loader `cloudFiles.format` option (IOD015) and column names in `withColumn(NAME, F.explode(..))` / `.alias(NAME)` (PRF012).
- ACT002 / ACT003 (and IOD003's small-output check): a `spark.sql` query that filters, groups, deduplicates or samples at its top level (`WHERE`, `GROUP BY`, `HAVING`, `QUALIFY`, `DISTINCT`, `TABLESAMPLE`) now gets the same info-level "reduced" verdict as the DataFrame forms (`df.filter(..).collect()`); it was a warning before.

## [0.3.0] - 2026-11-21

- IOD001 / IOD002: a reader argument passed as `None` (`jdbc(url, t, column=None)`, `csv(p, inferSchema=None)`) now counts as not given, as in pyspark: the one-connection JDBC read is reported and the CSV read gets the all-strings note.
- IOD003 now reports a write whose frame ends in one partition on every `if`/`else` path, also when the branches use different steps (`coalesce(1)` / `repartition(1)`, or a `select` after the step on one branch).
- RDDs now carry the same origin facts as DataFrames in the type checker: `sc.parallelize([...])` over a literal list (also `c=`, or a name holding a literal list on every path) is driver-built data with a row bound, kept through RDD steps, by `collect()` rows and by `toDF()`; `df.rdd` keeps the frame's facts. Visible changes: IOD001 / IOD016 no longer report reads over the `.rdd` of a frame that fits the driver (`spark.createDataFrame([..]).rdd.map(..)`, `df.limit(100).rdd`) or over a literal `parallelize` followed by RDD steps, and now report `sc.parallelize(rows)` when `rows` is a literal filled later (`rows = []` + `rows.append(..)`); IOD016 gives the read-the-files help for file text kept through rows-only steps (`sc.textFile(p).filter(..)`, a union of two `textFile`s) and for `wholeTextFiles(..).map(..)` picking the contents in other spellings (`lambda p: p[-1]`, `operator.itemgetter(1)`, a name bound to the lambda); ACT004 / ACT010 no longer report iterating the `collect()` of, or `show()` on, a literal `parallelize` (as for `createDataFrame([..])`).

- IOD001 and IOD016 treat `schema=None` (also a positional `None` or a name bound to `None`) as no schema, as pyspark does, so such reads are now reported. IOD001 no longer reports reads over a few literal strings (`spark.read.json(sc.parallelize(['{"a": 1}']))`). IOD016 gives the read-the-files help (with `multiLine=True`) for `sc.wholeTextFiles(..).values()`.
- IOD015 now reads a path given as a `path` option (`format("csv").option("path", "x.csv.gz").load()`) and the streaming `readStream.text(path=..)` keyword (it was looked up as `paths=`, the batch reader's spelling, so such reads were missed).
- IOD004 now reports `insertInto()` after `partitionBy()` / `bucketBy()` as an error (Spark rejects that write), reads `mode(saveMode=..)` and an `overwrite` flag held in a constant, and treats `overwrite=None` like a missing flag. IOD006 reads the same forms.
- Per-iteration questions share one answer to "what does this expression depend on?" (loop variables, names rebound in the loop, parameters). Visible changes: PRF001 / PRF002 judge the loop that repeats the statement, so a loop that returns or breaks right after its `withColumn` chain (it runs once) is no longer reported; ACT005 / IOD006 no longer treat a list, dict or set literal that is filled in place later (`rows = []` + `rows.append(..)`, `d[k] = v`) as a small literal loop (warning instead of info); ACT005 counts a helper argument computed from the loop variable in the body (`name = f"db.{t}"; load(name).count()`) as a different source per item (info), and IOD006 reports an append whose target is rebound to the same constant on every iteration.
- Constants are read one way everywhere: reader/writer options, formats, option keys and save modes held in a name (`MODE = "append"; df.write.mode(MODE)`, `option("inferSchema", INFER)`) now count like literals (IOD001, IOD002, IOD004, IOD006, IOD015, IOD016 and the other reader/writer rules), a `None` mode or format is treated as not given as pyspark does (`.mode(None)` and `saveAsTable(t, mode=None)` keep the mode set before), PDS005 reads `ps.set_option(.., FLAG)` through names, and `take(N)` / `head(N)` / `limit(N)` with a constant `N` bound the rows.
- PRF010 and IOD003 follow a frame bound on several paths (`if ..: out = df.coalesce(1) else: out = df.coalesce(1)`) when every path has the same steps below the write, and read the partition count alike: PRF010 now treats `repartition(N)` / `repartition(numPartitions=N)` with a constant `N` of 100 or more as raising parallelism (not reported), and IOD003 reads a `hint(NAME, 1)` name held in a constant.
- IOD004 and IOD006 ask one answer to "how does this write land?": the `insertInto` overwrite flag is read by Python truthiness as pyspark does (`insertInto(t, "false")` overwrites), `insertInto` after `.mode("error")` / `.mode("ignore")` appends (Spark appends for every mode but overwrite), and a mode set on a writer passed in as a parameter is read.
- Names are followed back to their values one way everywhere (every binding that reaches the name, up to four names in a row, assignments / annotated assignments / walrus / literal unpacking only). Visible changes: Spark settings applied in a loop over a dict or list of pairs (`for k, v in SETTINGS.items(): spark.conf.set(k, v)`), `builder.config(map=SETTINGS)` and `SparkConf().setAll(PAIRS)` now see a dict bound in an if/else (both branches' settings), a dict bound through another name, a set of pairs and `setAll` over a name or `d.items()` (CFG rules); ACT005 / IOD006 treat a loop over a short constant list as a small driver loop (info) also when the list is annotated with a generic type (`TABLES: dict[str, int] = {..}`) or bound in a chained assignment (`A = B = [..]`); name chains in other rules (explode / write-chain walkers, SparkConf receivers, join conditions) follow up to four names instead of three.
- PRF006, PRF010 and UDF014 share one answer to "does this column expression call a Python UDF?": PRF006 and PRF010 now also see UDFs registered with `spark.udf.register` and called from SQL text (`F.expr("my_udf(x)")`, `selectExpr("my_udf(x) AS y")`, a filter string, `spark.sql(..)`) and UDFs held in a Column variable (`c = my_udf(F.col("x"))` … `withColumn("y", c)`): PRF006 counts such lineage as expensive, and PRF010 no longer reports a `repartition()` that spreads such a UDF step over more tasks. UDF014 follows a Column variable inside a join condition (`same = fuzzy(a.x, b.y)`; `a.join(b, same == F.lit(True))`).
- SQL conditions and query shapes are read from one parse of the SQL text (AND / OR / NOT over comparisons). Visible changes: PRF006 no longer counts a `spark.sql(..)` query as expensive because of look-alike text (`INSERT OVERWRITE`, a column named `window` or `distinct_n`, `ZORDER BY`, `IS NOT DISTINCT FROM`), and does count `GROUP BY` / `ORDER BY` split over lines; for PRF004 / PRF032 / UDF014 join conditions in SQL text, `x BETWEEN a AND b` is one condition, `RLIKE` / `ILIKE` are non-equi comparisons, and an `=` inside a function call (`coalesce(a.k = b.k, false)`) is no longer read as a join key.
- **Changes suppression semantics (minor-version change):** suppression comments and the configuration now name rules with one grammar (codes, prefixes, rule names, `tag:x`, presets, `ALL`, cylint codes). A token in a comment that names no rule no longer silences every rule: `# noqa: collect-without-limit` (a mistyped name), `# noqa: CY999` or `# sparklint: file-ignore[tag:nope]` now suppress nothing, and `sparklint check` prints a `warning:` with the file and line. Rule names, tags and presets now work in comments (`# noqa: collect-unbounded`, `# sparklint: ignore[tag:cost]`), `# noqa: ALL` silences every rule (it silenced none), and a bare `# noqa` still silences the whole line. Other linters' codes in `# noqa` (`E501`) are skipped quietly. In the configuration, cylint codes are accepted (`per-file-ignores = ["CY001"]`) and `tag:<name>` with an unknown tag is now an error.
- COR016: the unsafe "make it a raw string" fix for a regex escape is no longer offered when the pattern continues over a line with a backslash (the raw string would keep the backslash and the line break); both COR016 fixes now share one answer to "can this literal take an `r` prefix?".
- ACT006 now also reports `df.count()` tested in a comprehension `if` (`[r for r in rows if df.count()]`), a `match` guard or through a walrus (`if (n := df.count()):`, reported without a fix since the name keeps the count), and a held count read only in a comprehension `if` or as a non-last `and` / `or` operand; COR002 reports an `and` / `or` chain ending in a Column when it is a `match` guard or tested through a walrus. Both rules now share one answer to "does Python test this value as a bool?".
- COR003 no longer reports an `&` / `|` operand the author put in parentheses when a comment or line break sits inside them (`a > (x & y  # note` with `)` on the next line); such groupings were treated as unparenthesised.
- Fixes: one fix whose result would not parse no longer cancels every other fix of the same `--fix` round (only that fix is skipped); a receiver that spans lines inside its own parentheses (`(df\n    .filter(..)).count() == 0`) keeps them in the ACT006 / ACT009 / ACT011 / COR001 / DBX002 fix text instead of producing code that does not parse; the COR002 fix no longer wraps a plain literal operand in parentheses.
- COR010 reads column order from a new oracle fact: a union is no longer reported when one side was derived from the other by set operations (`intersect`, `subtract`, `exceptAll`), `dropna`, `fillna`, `replace` or `sampleBy`, through a name bound on several paths that all agree (if / else, a loop of filters) or an annotated assignment; `a.unionByName(b, allowMissingColumns=True).union(a)` is now reported (the first union adds `b`'s columns).
- IOD003 no longer reports a `coalesce(1)` / `repartition(1)` that a later set operation (`intersect`, `subtract`, `exceptAll`), `drop_duplicates` or `lateralJoin` re-partitions before the write; every shuffle or combine of the new transformation table now ends the search, not a list of its own.
- DBX001: a `sparkContext` / `sc` / `SparkContext(..)` access inside a `try:` whose handler catches the unavailable-context error and falls back (or in a `pytest.raises` block) is no longer reported.
- COR016 now reports `\1`-style group references in a non-raw regex or `re.sub` replacement (`re.sub("(a)", "\1", s)` inserts the character `\x01`), reads keyword arguments (`re.compile(pattern="\bx")`, `F.regexp_replace(s, pattern=..)`) and f-string patterns, and no longer reports `\a`, `\f`, `\0` (or `\v` in Python `re`), which the regex engine reads the same way raw or not. Messages have help lines.
- COR010 (`union` by position) no longer reports unions whose sides have the same column order by construction: both sides selecting the same column list (`a.select(cols).union(b.select(cols))`), the same frame after filters / limits / sorts (`df.filter(c1).union(df.filter(c2))`), a semi / anti join's left side; names bound once are followed. Same literal `select(..)` lists are no longer reported at info. Help lines added.
- COR003 no longer reports one comparison of a Column against `x | y` of plain values (`F.col("mode") == READ | WRITE`); its fix only inserts parentheses (comments, line breaks and existing parentheses stay) and no longer drops parentheses an operand already had; help line added.
- COR002 no longer reports an `and` / `or` chain whose only Column is its last operand (`msg or default_col`, the optional-condition idiom Python runs fine) unless the chain is itself an `if` / `while` / `assert` / ternary test, where it gets its own message. The fix keeps comments and line breaks, and is unsafe when a Python value sits next to the Columns; messages have a help line.
- DBX003 now also reports `input_file_block_start()` and `input_file_block_length()` (unavailable on Unity Catalog, unsafe fix to `F.col("_metadata.file_block_start")` / `file_block_length`) and `F.call_function("input_file_name")`; the message says `input_file_name()` is no longer supported from Databricks Runtime 17.3 LTS, and a help line names the replacement column.
- COR001 now also reports `= NULL`, `!= NULL` and `<> NULL` comparisons in SQL text (`spark.sql(..)`, `df.filter("a = NULL")`, `F.expr(..)`, `selectExpr(..)`), which are NULL for every row; assignments such as `UPDATE .. SET a = NULL` are not reported. A typed NULL literal (`F.lit(None).cast("string")`) now counts as `None`.
- COR007 now reports a write, stream, merge or Delta OPTIMIZE / create chain that never runs (`df.write.mode("overwrite").format("delta")` with no `save()`, `writeStream…` with no `start()`, `dt.merge(..)…` with no `execute()`), plus a discarded `observe(..)`, `df.stat.sampleBy(..)` and lazy `checkpoint(eager=False)`.
- CFG020's message for an empty `delta.dataSkippingStatsColumns` no longer prints the value twice (`= '' = 0`).
- Spark config rules (CFG001-CFG022) now read settings applied in a loop over a constant dict or list of pairs (`for k, v in SETTINGS.items(): spark.conf.set(k, v)`).
- DBX002 gets an unsafe fix for `df.rdd.flatMap(lambda r: ..).collect()` (the
  column-to-list idiom `df.select("c").rdd.flatMap(lambda x: x).collect()` becomes
  `[v for x in df.select("c").collect() for v in x]`), like the existing `map` fix.
- One shared answer to "does this hold rows pulled to the driver, and how did they get
  there?" for ACT004, ACT008 and
  ACT009. Visible changes: ACT009 also
  reports driver compute over `toLocalIterator()` / `toPandas()` / `toArrow()` pulls
  (`len(df.toPandas())` → `df.count()`, `sum(pdf["amount"])`, `max(r.ts for r in
  df.toLocalIterator())`), through names bound in several ways and through values held
  in a name (`ids = [r.id for r in rows]; set(ids)`), and wins over ACT003 at the same
  `toPandas()`; ACT004 also follows open slices (`rows[1:]`), `reversed()` and frame rows
  through a name (`t = df.toArrow(); t.to_pylist()`); ACT008 also follows slices,
  `reversed()`, pandas-on-Spark `to_pandas()` columns and Arrow rows.
- ACT010 reports `show()` / `display()` of a one-row or few-row aggregate again
  (`df.agg(..).show()`, `df.describe().show()`, `df.summary().show()`,
  `display(df.agg(..))`, `spark.sql("SELECT count(*) FROM t").show()`): the aggregate
  reads the whole frame. A limit before it (`df.limit(100).agg(..)`), driver-built data
  and catalog metadata are still a cheap preview.
- One shared answer to "what does this call run?" (job, driver pull, write, display,
  stream start, checkpoint, Delta table operation). Visible changes: ACT005 now reports
  Delta Lake table operations in a loop (`for t in tables: DeltaTable.forName(spark,
  t).vacuum()`, `delete` / `update` / `merge(..)…execute()` / `optimize()…`; a table named
  per item is a different source, info); ACT007 also reports discarded or logged `tail()`,
  `toArrow()` and `toLocalIterator()`; ACT001 lists `first()` as `driver-collect` (was
  `job`); ACT004's N+1 note also counts a Delta operation or `display(df)` in the loop body.
- ACT005 and IOD006 now judge only the loop the action / write sits in (not every
  enclosing loop), count a constant list bound to a name (`REGIONS = [..]`, starred parts,
  `zip` / `enumerate` of literals, dict literals) as a short literal loop, and take the
  limit from the new `driver-loop-small-max` option (default 10, as before). ACT005 also
  treats a frame joined or unioned in per item (`base.join(spark.table(t), ..)`) and a
  helper given a per-item frame as a different source each iteration (info), and a
  `spark.sql` f-string whose holes sit only in predicates as the same source (warning).
- ACT001 now lists Delta Lake table operations: `DeltaTable` `delete` / `update` / `vacuum` /
  `restoreToVersion` / `generate` / `clone`, `merge(..)…execute()`,
  `optimize()…executeCompaction()` / `executeZOrderBy()`, `DeltaTable.create…(spark)…execute()`
  and `convertToDelta`. `DeltaTable` from `from delta.tables import *` is now recognised.
- ACT011 messages no longer claim `df.rdd.collect()` bypasses Arrow (`df.collect()` does not
  use Arrow either): the direct form now names the DataFrame call that returns the same rows,
  and a chain with RDD steps says the steps run in Python workers. ACT011 now also reports
  `first()` / `toLocalIterator()` (with the same unsafe fix) and `collectAsMap()` / `top()` /
  `takeOrdered()` / `takeSample()` after RDD steps; frames that fit on the driver
  (`limit(n)`, `SHOW TABLES`, local `createDataFrame`) are no longer reported.
- DBX001 messages no longer say `sparkContext` is blocked on standard access mode only
  before DBR 14: access itself works there from 14.0, but most `sc` functions
  (`parallelize`, `textFile`, `getConf`, …) stay blocked on every runtime.
- ACT010 `printSchema()` / `explain()` findings no longer claim they trigger jobs (they
  run none; the message now says they are log noise), console / memory streaming sinks
  get their own message and a help line pointing to a durable sink, and every ACT010
  finding now has a help line. Messages for a function call with a long argument name it
  (`display(spark.sql(…))` instead of `display(…)`).
- ACT009 now also reports `df.collect()[-1]` (use `df.tail(1)`) and `df.collect()[:n]` (use
  `df.take(n)`), with unsafe fixes, and the index forms through a name bound once to the
  collect (`rows = df.collect()` then `rows[0]`). When the rows go through such a name,
  only ACT009 is reported, no longer ACT002 at the `collect()` as well.
- One answer to "is this frame small?": frames that fit on the driver (a row bound
  including `limit(n)` with a variable `n`, frames built with `createDataFrame` from local
  data, `SHOW` / `DESCRIBE` results) are now treated alike by every rule. ACT006 no longer
  reports `count()` emptiness checks on them, ACT009 no longer reports `collect()[0]` /
  `len(df.collect())` on them, ACT010 no longer reports `display()` of them, PRF010 no
  longer reports `repartition(n)` before writing them, and ACT005, PRF003, PRF004, PRF032
  and UDF014 lower findings with such a frame (on either join side) to info.
- ACT010 now gives `df.show()` / `df.display()` the same answer as `display(df)`: a preview of
  a frame that fits on the driver (`df.limit(10).show()`, an aggregate-only or `LIMIT n`
  query, a `describe()` / `summary()` result, a frame built with `createDataFrame` from local
  data, `SHOW` / `DESCRIBE` results) is no longer reported, also in plain `.py` files.
- Rules that ask which columns an expression reads (PRF010, PRF012, PRF024, PRF026, STY003)
  now share one reading: only pyspark's own `col` / `column` name a column (a local `col()`
  helper no longer does), `df.a` / `df["a"]` count everywhere, column lists may be a list, a
  tuple or a starred list (`cube(*["a", "b"])`, `partitionBy(("day", "hour"))`), string
  values (`F.lit("x")`, `'x'` in SQL text) are not column names, a dotted name counts each
  of its parts, and a Column variable or f-string makes the reading incomplete. PRF012 now
  reports filters that only compare against a value spelled like the exploded column; STY003
  no longer reports `select(df["*"])` and offers its fix only when no selected column can be
  a dropped one.
- SQL text passed to `F.expr`, `df.filter` / `where`, `selectExpr` and `spark.sql` is read
  the same way by every rule: through a name whose every assignment holds the same text,
  as the `str=` / `condition=` keyword, from f-strings, and from `selectExpr` list or
  `*[...]` arguments. ACT008, DBX003, DBX016, PRF004, PRF012, PRF031, PRF032, UDF002 and
  UDF014 now see these forms (e.g. `cond = f"id IN ({ids})"; df.filter(cond)`,
  `F.expr(str="input_file_name()")`); ACT008 also covers `selectExpr` text and no longer
  reports an `EXPLAIN` query, which only plans.
- `sparklint rule ACT007` / `ACT008` / `IOD001` / `UDF011` (and their docs pages) showed an
  empty Message section. Every rule's message and help text now has one source, the rule
  itself: `sparklint rule CODE`, `sparklint rules --format json` (`messages`), the docs
  site and SARIF rule descriptors list each message variant the rule can report (with
  `{placeholders}` for the parts taken from the code) and its help line, so they can no
  longer drift from what `check` prints.
- ACT008 now also reports collected values interpolated into `df.filter(f"...")` / `where` /
  `F.expr` condition strings and the values of a `toPandas()` column held in a name
  (`list(pdf["id"])`); values that fit on the driver (`SHOW TABLES` results, frames built
  from local data) are no longer reported.
- ACT007 no longer reports the eager-cache idiom (`df.cache().count()`, `df.persist().count()`,
  or `df.count()` right after `df.cache()`), nor counts of frames that fit on the driver
  (`SHOW TABLES` / `DESCRIBE` results, frames built with `createDataFrame` from local data);
  a logged count held in a name now carries the same help line as the other logged forms.
- ACT006 findings now carry a help line (`isEmpty()` needs Spark 3.3+, `len(df.take(1)) == 0`
  before; keep `count()` when the number is needed).
- Messages name the call the way it is written in the code, one wording for every rule:
  receiver, method and short arguments (`orders.show(20, truncate=False)`,
  `orders.write.mode("append").saveAsTable("t")`, `display(orders)`); long arguments are
  elided (`(…)`) and a long receiver is shown hop by hop (`spark.sql(…).collect()`) before
  falling back to `spark….collect()`. ACT004 no longer shows a stand-in `df` / `rdd`
  (`for row in df.collect()`, `df.toArrow().to_pylist()`) for another receiver; ACT001,
  ACT005, ACT007, ACT010, ACT011 and COR007 now show the call's arguments (`df.take(5)`, not
  `df.take()`); ACT006, ACT009 and DBX002 show a long receiver hop by hop instead of `df….`.
  Message text only: no finding is added or removed.
- Constants held in a name now count when every binding that reaches the name agrees
  (`if a: N = 8` / `else: N = 2 * 4`), not only for a name bound once: config values (CFG
  rules), `repartition(n)` / `coalesce(n)` counts (IOD017 and the write rules), ACT015's
  `relativeError`, and string arguments read through a Spark call (ACT010 format, UDF002 names).
- Arguments passed by keyword are now read like positional ones by ACT008 (`spark.sql(sqlQuery=..)`),
  ACT010 (`writeStream.format(source=..)`), COR010 (`df.union(other=..)`), DBX016
  (`filter(condition=..)` on SHOW TABLES), DBX017 (`readStream.table(tableName=..)` /
  `load(path=..)`) and UDF002 / UDF014 (`spark.udf.register(name=..)`; the name may also be a
  constant). A starred argument before the position now makes the argument unknown.
- UDF001, UDF006, UDF011 and UDF012 share one answer to "which function does this UDF wrap?":
  UDF001 now also follows a lambda bound to a name (`f = lambda s: s[::-1]; F.udf(f)`) and
  `spark.udf.register("n", f=..)`, UDF006 reports `register("n", f=..)` without a return type,
  and all four follow a name bound on several branches (if/else) to every lambda or def it may
  be (UDF001/UDF006 need every branch to be one; before, such names were skipped).
- Spark 4 `df.mergeInto(..).whenMatched()...merge()` chains are now typed through their
  when-clauses: ACT001 lists the merge as a write and ACT005 reports one inside a loop (before,
  the writer was lost at `whenMatched()` and no rule saw the merge).
- A `spark.sql(f"... LIMIT {n}")` query whose row count is an f-string value now counts as
  row-bounded, like `df.limit(n)`: ACT002 / ACT003 / ACT004 and the other driver-pull rules no
  longer report it.
- ACT004 also reports `df.toLocalIterator(prefetchPartitions)`, `df.toPandas().to_dict("records")`
  and `df.toArrow().to_pylist()` loops, and its message names the real source for rows held in
  a variable (it said `.collect()` for a `toLocalIterator()` iterator).
- README and the configuration page give a fuller `per-file-ignores` recipe for test
  files: the nine driver-pull / debug-output rules instead of the whole ACT family, so
  compatibility and correctness findings stay on in tests.
- The "inside a loop" note (and DBX016's loop warning) on ACT015, DBX016, PRF023-PRF027,
  PRF029, PRF035 and PRF036 no longer fires for retry or first-match loops that leave right
  after the call (an unconditional `break` / `return`).
- `sparklint rule SYN001` and its rule page describe the real behaviour: the actual message,
  notebook cells still linted around a broken cell, and that `noqa` comments cannot suppress
  it (use `per-file-ignores`).
- ACT003 also reports `toArrow()` (Spark 4) on an unbounded DataFrame, and names
  pandas-on-Spark data (DataFrame or Series) as such in its message.
- STM010 treats a Kafka stream that starts from a timestamp (`startingTimestamp` /
  `startingOffsetsByTimestamp`) without `maxOffsetsPerTrigger` as a backlog read (warning, own
  message) instead of the info for the default start.
- STM002 no longer offers the `availableNow=True` fix when the same `trigger(..)` call sets
  another trigger (Spark already rejects that call).
- IOD017 reads partition counts and key columns held in a constant (`MANY = 400;
  df.coalesce(MANY)` and `df.repartition(KEY)` are now reported); IOD017 and IOD018 stay info
  in retry and first-match loops (the write or repair is followed by an unconditional `break` /
  `return`) instead of the per-iteration warning.
- IOD015 also reports zstd (`.zst`), LZ4, Snappy and deflate compressed CSV / JSON / text
  reads (only bzip2 is splittable) and names the codec; `multiLine` / `wholetext` reads, which
  take each file whole anyway, are no longer reported.
- IOD016: an RDD of raw file lines (`sc.textFile(..)`) gets help to read the files directly;
  the message now says RDDs (not only `df.rdd`) are unsupported on Spark Connect.
- ACT005 and IOD006 no longer report retry and first-match loops: an action or append followed
  in the same block by an unconditional `break` or `return` (`try: df.write...; break` /
  `except: sleep`, `if found: return spark.table(t).count()`) runs once.
- IOD003 now also reports `hint("coalesce", 1)` / `hint("repartition", 1)` before a write and
  a partition count held in a constant (`ONE = 1; df.coalesce(ONE)`); the message names the
  step it found.
- IOD001: a streaming file source in a file that sets `spark.sql.streaming.schemaInference` is a
  warning (the schema is inferred once, at query start) instead of an error, and streaming
  findings now carry a `readStream.schema(..)` help.
- IOD002 reads the `dbtable` / `query` text as SQL: a `WHERE` after a line break counts,
  keywords inside quoted strings do not, and `SELECT TOP n` / `FETCH FIRST` count as limits
  (info). An unfiltered read through the `query` option is now a warning like `dbtable`, with
  help explaining that Spark rejects `partitionColumn` together with `query`.
- UDF012 now follows a lambda bound to a name (`send = lambda r: ...; df.foreach(send)`) and
  `spark.udf.register(name, f=...)`, and names the lambda by its variable in the message.
  UDF013 follows a whole-row struct held in a variable (`row = F.struct("*"); f(row)`) and
  keyword arguments. UDF014 is info when a broadcast `hint(..)` or `F.broadcast` marks either
  join side small, like PRF004.
- UDF006 now follows a lambda bound to a name and `F.udf(f=...)`, and reads `Optional[X]` /
  `X | None` return annotations as X (`Optional[str]` is no longer reported, `Optional[int]` is
  a warning). UDF011 gives grouped pandas UDFs (Series -> scalar, legacy `GROUPED_AGG` /
  `GROUPED_MAP`) a per-group message instead of the per-batch one.
- UDF001 names `F.reverse()` for `x[::-1]` (no longer `F.substring()`), skips other slice
  steps, and now reports `bool(re.match(..))` / `re.search(..) is not None` bodies
  (`Column.rlike()`). UDF002 follows a Column variable in the filter condition to the UDF
  call it holds; its help no longer suggests splitting the filter, which Spark already does.
- PRF032 no longer reports an OR join condition whose branches all share the same key
  equality (`(k & a) | (k & b)`, also in `F.expr` text): Spark factors it out and keeps the
  hash key.
- PRF031 also reads running `collect_list` / `collect_set` / `array_agg` windows written as SQL
  text (`F.expr`, `selectExpr`, `spark.sql`), and treats frames reaching back a million rows or
  more (`rowsBetween(-10**9, 0)`) as running frames.
- PRF026 counts distinct aggregates built by a starred comprehension over a literal column
  list (`agg(*[F.countDistinct(c) for c in ["a", "b", "c"]])`).
- PRF027 no longer reports random sorts of a row-bounded or driver-built frame
  (`df.limit(100).orderBy(F.rand())`), and follows an `F.expr` string bound to a name.
- PRF024 now reports a SQL `GROUP BY` whose CUBE / ROLLUP / GROUPING SETS items multiply into
  many grouping sets (`GROUP BY CUBE(a, b, c), CUBE(d, e, f)` = 64 sets), and says when the
  query runs inside a loop.
- PRF025 also reports `NOT (x IN (SELECT ...))`, which Spark plans like `x NOT IN (SELECT ...)`.
- PRF004 now reports `F.expr` join conditions whose only `=` compares a column with a literal
  (`F.expr("ts BETWEEN start AND end AND kind = 'x'")`) or that compare with `!=`: a literal
  equality filters rows, it is not a join key.
- PRF004 and PRF032 report at info when either side carries a broadcast hint
  (`df.hint("broadcast")`, `"broadcastjoin"`, `"mapjoin"`), as they already did for
  `F.broadcast(df)`.
- PRF010 no longer reports `repartition(n, "col")` before a write partitioned by the same
  columns (`.partitionBy("col")`): like `repartition("col")`, it bounds the files per output
  partition on purpose.
- PRF012 no longer reports when a step that changes which rows the filter sees sits between the
  explode and the filter (`limit`, `sample`, a union, `dropDuplicates(subset)`), or when a later
  column reads the exploded value through an expression string (`F.expr("upper(i)")`), a
  Column variable or a DataFrame attribute.
- PRF015's fix for `array_distinct(collect_list(x).over(w))` is now unsafe: an ordered window
  keeps the collect_list order, collect_set does not.
- PRF022 also reads `SELECT *, extra`, `SELECT t.*` and `SELECT DISTINCT *` as star selects,
  and no longer reports results with a known row bound (`LIMIT n`, `take(n)`, `head(n)`,
  `limit(n).collect()`).
- PRF035 also reports a grouping on only constant `F.lit(..)` keys and the streaming stateful
  functions (`applyInPandasWithState`, `transformWithStateInPandas`, `transformWithState`) on
  one global group, and no longer reports frames built from driver data.

## [0.2.0] - 2026-11-13

- PRF003 now also reports `df.join(other, on=None)` and `df.join(other, None, ..)`: a `None`
  condition is the same as no condition.
- STY003 no longer offers to remove the `drop(..)` when the following `select` names a dropped
  column inside an expression string (`F.expr("id + 1")`, `F.col("t.id")`).
- PDS005 now also finds `pandas_on_Spark.compute.ops_on_diff_frames` turned on through
  `SparkConf().set(..)`, `SparkSession.builder.config(map={..})`, a SQL `SET` statement or a
  key held in a variable; turned back off later in the file, it is reported at info.
- DBX016 now also reports a `for` loop over the full table listing whose name test is an
  `elif` branch.
- DBX003 now also finds `input_file_name()` in a query passed as `sqlQuery=` or through a
  variable holding the text (`spark.sql(q)`, `df.filter(cond)`, `F.expr(cond)`), and no
  longer reports it inside an `EXPLAIN` query.
- Rules that read `spark.sql(..)` text (PRF022, PRF024, PRF027 and the others) no longer check the
  query inside an `EXPLAIN ...` statement, and its result counts as one row (ACT002 / ACT003):
  `EXPLAIN` only plans the query.
- COR007 now reports a discarded `df.hint(..)`: it returns a new DataFrame and has no effect on its own.
- ACT005 no longer reports polling loops: a `while` loop that sleeps between checks
  (`time.sleep(..)`), or one whose condition re-runs the same action until another job
  has written data (`while spark.table(t).count() == 0: ...`).
- ACT007 no longer reports the action that fills a Spark `Observation` (`df.observe(obs, ..)`
  then `observed.count()` before reading `obs.get`): in a function that holds an
  `Observation` (built there or an annotated parameter), or when the DataFrame was unpacked
  from the same call as a value whose `.get` is read afterwards.
- IOD001 no longer reports a read that is only asked for its schema (`spark.read.json(sample).schema`,
  `.columns`, `.dtypes`, `.printSchema()`): inferring the schema is the point there.
- ACT002, ACT003 and ACT004 no longer report catalog metadata commands
  (`spark.sql("SHOW TBLPROPERTIES t").toPandas()`, `for r in spark.sql("SHOW CATALOGS").collect()`,
  `DESCRIBE TABLE EXTENDED`) or frames built from driver-side data: their size follows the
  catalog or the driver, not the table. `SHOW PARTITIONS` and `DESCRIBE HISTORY` are still reported.
- Readers and writers built on several paths (`if`/`else` statements or an `if` expression,
  each path starting at `spark.read` / `df.write` / `df.writeStream`) are now analysed:
  rules that report a missing option (STM001 checkpointLocation, STM010
  maxOffsetsPerTrigger, IOD001/IOD016 schemas, IOD002/IOD017 JDBC partitioning) fire when
  no path sets it. Writers whose paths differ in
  anything but options, format or schema stay unanalysed. A builder followed through more
  than four names is analysed too.
- A value used with a pandas-only attribute (`x.iloc`, `x.shape`, `x.sort_values(..)`) is
  no longer guessed a Spark DataFrame from a DataFrame-only method on it
  (`x = get(); x.iloc[0]; x.withColumn(..)`), and a `*_df` name whose uses are all
  pandas-only (`result_df = fetch(); result_df.shape`) no longer counts as a DataFrame by
  its name, as for function parameters already.
- PRF008 counts a cached frame's direct uses with the same policy as its derived frames:
  a use inside an `assert` message, a `raise` statement or a `pytest.raises` /
  `assertRaises` block is not a reuse, so a cache read once normally and once in an error
  message is now reported.
- ACT007 no longer reports a discarded action directly inside `with pytest.raises(..)` /
  `pytest.warns(..)` / `self.assertRaises(..)` (and the `Regex` / `Warns` variants): like a
  `try:` probe, the test runs it for the error. PRF006 and PRF008 (reuse by derived frames)
  no longer count actions directly inside `pytest.raises` / `assertRaises` blocks (they are
  expected to fail).
- Rules that report a missing reader/writer option (STM001 checkpointLocation, STM010
  maxOffsetsPerTrigger, missing schemas and JDBC partitioning) no longer fire when the
  reader or writer is a function parameter, a helper's return value or a name bound on
  several paths: the option may be set where it was built.
- PRF008 no longer reports a cache read once by a frame that then runs two or more actions
  (`s = df.agg(..); s.show(); s.collect()`), or a bare `df.persist()` statement on a function
  parameter (it caches the caller's DataFrame).
- PRF006 counts each action once: a name rebound on one branch (`if c: df = df.join(x)`)
  or a frame used twice by one downstream frame (`a.union(a)`) no longer doubles the count,
  and actions inside an `assert` message or a `raise` statement are not counted.
- PRF005 no longer reports a window that is partitioned on some path only (`if keys: w =
  w.partitionBy(*keys)`, or an `if`/`else` expression choosing a partitioned spec), or a
  window passed in as a function parameter or returned by a helper annotated `-> WindowSpec`.
- COR007 no longer reports a discarded transformation directly inside a `try:` body with an
  `except` handler or a `with pytest.raises(..)` / `self.assertRaises(..)` block (a probe
  for the analysis error, e.g. a missing column).
- PRF010 no longer reports `repartition(n)` before a write when the frame is built from
  driver-side data (`spark.createDataFrame(pdf)`, a list of rows) or has one row, or when a
  later step calls a UDF (the repartition spreads the UDF work). IOD003 reports
  `coalesce(1)` on driver-side data at info level.
- PRF003 no longer reports a cross join with a one-row frame built from a function of an
  aggregate (`df.select(F.to_date(F.max("d")))`, `F.round(F.avg(..), 2)`), or a `join` on a
  function parameter used as a pandas frame (`df.iloc[..]`, `df.shape`).
- COR010 no longer reports a union whose column order is the same by construction: a
  frame unioned with itself (`df.union(df)`), or one side re-selected with the other's
  columns (`a.union(b.select(a.columns))`).
- A `withColumn(..)` call that no DataFrame accepts (a literal value such as `"int"`, a third
  argument, or keywords other than `colName` / `col`) no longer marks an unknown object as
  a DataFrame: dbldatagen-style builders reached through helper functions are no longer
  reported by PRF001 and other DataFrame rules.
- Rule docs for ACT001, ACT004 and ACT005 now describe what the rules actually do (ACT001's
  full list of action kinds; ACT005 does not follow actions into helper functions and has
  no `loop-literal-max` option).
- Rule docs for CFG012-CFG017 now quote every message the rules print (CFG012's
  `openCostInBytes` and CFG016's negative-timeout variants were missing) and say when a
  later write of the same key turns a finding into a note.
- COR001 no longer reports `helper(..) is None` / `is not None` when `helper` is your own
  function annotated to return a Column (or `Column | None`): that is the normal check for
  an optional Column. `F.col(..) is None` and other pyspark calls are still reported.
- Documentation site at https://clusterbite.github.io/sparklint/: getting started,
  configuration, notebooks, CI, one page per rule and the cylint mapping.
- `sparklint rules --implemented` help and the developer docs no longer mention "planned"
  rules: every rule in this build is implemented.
- `notebook = "on"` now also parses plain `.py` files as notebooks, so `%pip` / `!cmd` /
  `x = !cmd` lines are no longer reported as syntax errors (SYN001) and the rest of the file
  is linted.
- CFG003 no longer treats IPython's `display(..)` before `SparkSession.builder` in a plain
  Jupyter notebook as a sign that the session already runs; it counts only when the
  notebook also names Databricks storage paths.
- `sparklint check` with a path that does not exist reports it as an error and no longer
  ends with "All checks passed!"; the summary counts the errors (exit code 2 as before).
- `sparklint check -` lints one file read from standard input; `--stdin-filename` names it
  (config, `.ipynb`, output). With `--fix` the fixed source is written to stdout and the
  report to stderr.
- Building from source needs Rust 1.97 or newer (the stated minimum was 1.88, which the
  parser crates do not support); CI now builds with the minimum version.
- DataFrames made by dbldatagen (`DataGenerator(..).build()`), the Databricks Feature
  Engineering / Feature Store APIs (`read_table`, `score_batch`, `load_df`) and tempo
  (`TSDF(..).df`) are now recognised, so rules such as `display(df)` (ACT010) and
  `toPandas()` (ACT003) see them; dbldatagen generators are no longer taken for DataFrames.
- `--fix` / `--unsafe-fixes` now fix Jupyter notebooks (`.ipynb`): the fixed code is written
  back into the cells. A notebook with a syntax error in one cell is still fixed in its
  other cells (Databricks source notebooks too); the broken cell is left as it is.
- In plain Jupyter notebooks, `%sql <query>` and `%R <code>` on a cell's first line are
  treated as line magics (ipython-sql / JupySQL, rpy2): the rest of the cell is linted as
  Python instead of being skipped. Databricks notebooks keep treating them as SQL / R cells.
- `collect()[0]` (ACT009) and other driver-size checks treat more one-row frames as small:
  `select([..aggregates..])`, `selectExpr("min(v) AS lo", "max(v) AS hi")` and
  `groupBy().agg(..)` without keys. A SQL `SELECT max(x) OVER (..)` is no longer taken for
  one row.
- Rule docs (`sparklint rule <CODE>` and the rule pages) now quote the message each rule
  actually prints; COR003's message, written with backticks, was blank there.

## [0.1.0] - 2026-11-10

First public release.

- `sparklint check` for `.py` files, Databricks source notebooks and `.ipynb` notebooks,
  built on Ruff's Python parser.
- Notebook-aware: `%magic` and `!shell` lines and non-Python cells are skipped, the last
  expression of a cell counts as displayed, and a syntax error in one cell does not hide
  findings in the others.
- A Spark type oracle (SparkSession, DataFrame, Column, GroupedData, Window, RDD,
  readers/writers, streaming) with cross-file function summaries, so rules fire only on
  known Spark receivers.
- 91 rules across the ACT, PRF, UDF, IOD, CFG, STM, COR, DBX, PDS and STY families,
  plus SYN001 for files that do not parse.
- Safe and unsafe fixes (`--fix`, `--unsafe-fixes`).
- Output formats: text, json, github, sarif; `--statistics`; exit codes 0/1/2.
- Configuration in `[tool.sparklint]` (`pyproject.toml`) or `sparklint.toml`: selectors,
  tags, presets (default, review, strict, cylint-compat, serverless), per-file ignores,
  severities, rule options.
- Suppressions: `# noqa`, `# sparklint: ignore[...]`, `# sparklint: file-ignore[...]`,
  and cylint's `# cy:ignore` (mapped to sparklint codes).
- `sparklint rules` and `sparklint rule <CODE>` print the rule catalog.
