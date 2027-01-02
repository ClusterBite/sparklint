"""Functions of this file that do something with the cached frame that is not followed."""
import threading

from delta.tables import DeltaTable

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
other = spark.table("other")


KEPT = []


def returned(df: DataFrame):
    df.printSchema()
    return df


def returned_derived(df: DataFrame):
    out = df.filter(F.col("k") > 0)
    return out


def stored(df: DataFrame):
    KEPT.append(df)


def kept_in_a_global(df: DataFrame):
    global LAST
    LAST = df.select("k")


def registered(df: DataFrame):
    df.createOrReplaceTempView("v")


def streamed(df: DataFrame):
    spark.readStream.table("e").join(df, "k").writeStream.option("checkpointLocation", "/c").toTable("o")


def many(*frames):
    for f in frames:
        f.count()


def again(df: DataFrame, n):
    df.filter(F.col("k") == n).write.parquet(f"/o/{n}")
    if n:
        again(df, n - 1)


def even(df: DataFrame, n):
    df.count()
    odd(df, n - 1)


def odd(df: DataFrame, n):
    if n:
        even(df, n)


def stub(df: DataFrame):
    raise NotImplementedError


def yields(df: DataFrame):
    yield df.count()


@F.udf
def wrapped(df: DataFrame):
    df.count()


def cached_again(df: DataFrame):
    df.cache()
    df.count()
    df.write.parquet("/o")


def closed_over(df: DataFrame):
    def work():
        df.count()

    threading.Thread(target=work).start()


def masked(df: DataFrame):
    df[df.k > 1].write.parquet("/a")


def held_writer(df: DataFrame, paths):
    w = df.write.mode("append")
    for p in paths:
        w.parquet(p)


def by_name(df: DataFrame, method):
    getattr(df, method)()


def merged(df: DataFrame):
    DeltaTable.forName(spark, "t").alias("t").merge(df.alias("s"), "t.k = s.k").whenMatchedUpdateAll().execute()


if spark.version > "4":

    def two(df: DataFrame):
        df.count()

else:

    def two(df: DataFrame):
        df.count()
        df.write.parquet("/o")


def save(df: DataFrame, path):
    df.write.parquet(path)


def f01():
    x = spark.table("t").groupBy("k").count().cache()
    returned(x).count()


def f02():
    x = spark.table("t").groupBy("k").count().cache()
    y = returned_derived(x)
    y.count()


def f03():
    x = spark.table("t").groupBy("k").count().cache()
    stored(x)


def f04():
    x = spark.table("t").groupBy("k").count().cache()
    kept_in_a_global(x)


def f05():
    x = spark.table("t").groupBy("k").count().cache()
    registered(x)


def f06():
    x = spark.table("t").groupBy("k").count().cache()
    streamed(x)


def f07():
    x = spark.table("t").groupBy("k").count().cache()
    many(x, other)


def f08():
    x = spark.table("t").groupBy("k").count().cache()
    stub(x)


def f09():
    x = spark.table("t").groupBy("k").count().cache()
    list(yields(x))


def f10():
    x = spark.table("t").groupBy("k").count().cache()
    wrapped(x)


def f11():
    x = spark.table("t").groupBy("k").count().cache()
    cached_again(x)


def f12():
    x = spark.table("t").groupBy("k").count().cache()
    closed_over(x)


def f13():
    x = spark.table("t").groupBy("k").count().cache()
    masked(x)


def f14(paths):
    x = spark.table("t").groupBy("k").count().cache()
    held_writer(x, paths)


def f15():
    x = spark.table("t").groupBy("k").count().cache()
    by_name(x, "count")


def f16():
    x = spark.table("t").groupBy("k").count().cache()
    merged(x)


# The caller itself reads it in a way that is not followed.
def f17():
    x = spark.table("t").groupBy("k").count().cache()
    save(x, "/o")
    x[x["k"] > 1].write.parquet("/p")


# Read more than once.
def f18():
    x = spark.table("t").groupBy("k").count().cache()
    again(x, 3)
    x.unpersist()


def f19():
    x = spark.table("t").groupBy("k").count().cache()
    even(x, 3)
    x.unpersist()


def f20():
    x = spark.table("t").groupBy("k").count().cache()
    two(x)
    x.unpersist()


class Base:
    def put(self, df: DataFrame):
        df.write.parquet("/o")

    def run(self):
        x = spark.table("t").groupBy("k").count().cache()
        self.put(x)


class Twice(Base):
    def put(self, df: DataFrame):
        df.write.parquet("/o")
        df.write.parquet("/p")
