from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


# Cached on one way only: that way fills the cache, the other computes it once.
def cache_flag(p, keep):
    a = spark.read.parquet(p).groupBy("k").count()
    if keep:
        a = a.cache()
    a.write.saveAsTable("x")


def checkpoint_flag(p, keep):
    a = spark.read.parquet(p).groupBy("k").count()
    if keep:
        a = a.checkpoint()
    a.write.saveAsTable("x")


def cache_else(p, keep):
    a = spark.read.parquet(p).groupBy("k").count()
    if not keep:
        pass
    else:
        a = a.persist()
    a.write.saveAsTable("x")


def bare_cache(p, keep):
    a = spark.read.parquet(p).groupBy("k").count()
    if keep:
        a.cache()
    a.write.saveAsTable("x")


def cached_and_counted(p, keep):
    a = spark.read.parquet(p).groupBy("k").count()
    if keep:
        a = a.cache()
        a.count()
    a.write.saveAsTable("x")


def nested_flags(p, keep, wide):
    a = spark.read.parquet(p).groupBy("k").count()
    if keep:
        if wide:
            a = a.cache()
        else:
            a = a.checkpoint()
    a.write.saveAsTable("x")


def by_mode(p, mode):
    a = spark.read.parquet(p).groupBy("k").count()
    match mode:
        case "memory":
            a = a.cache()
        case "disk":
            a = a.checkpoint()
    a.write.saveAsTable("x")


# Another frame under the name on one way.
def replaced(p, debug):
    a = spark.read.parquet(p).groupBy("k").count()
    if debug:
        a.write.saveAsTable("dbg")
        a = spark.table("dbg")
    a.write.saveAsTable("x")


# Through a frame made of it.
def derived(p, keep):
    a = spark.read.parquet(p).groupBy("k").count()
    b = a.filter("count > 1")
    if keep:
        b = b.cache()
    c = b.select("k")
    c.write.saveAsTable("x")


# The cache may fail to be set up; then it was not filled either.
def in_try(p):
    a = spark.read.parquet(p).groupBy("k").count()
    try:
        a = a.cache()
    except Exception:
        pass
    a.write.saveAsTable("x")


# Every turn ends with a cached frame: only the first one reads `a`.
def cached_each_turn(names):
    a = spark.table("t").groupBy("k").count()
    for n in names:
        a = a.join(spark.table(n), "k")
        a = a.cache()
    a.write.saveAsTable("x")


# Traps: some way still computes it twice.
def two_writes(p, keep):
    a = spark.read.parquet(p).groupBy("k").count()  # expect: PRF006 ~"computed 2 times"
    if keep:
        a = a.cache()
    a.write.saveAsTable("x")
    a.write.saveAsTable("y")


def written_on_one_way(p, debug):
    a = spark.read.parquet(p).groupBy("k").count()  # expect: PRF006
    if debug:
        a.write.saveAsTable("dbg")
    a.write.saveAsTable("x")


def two_flags(p, debug, keep):
    a = spark.read.parquet(p).groupBy("k").count()  # expect: PRF006 ~"computed 2 times"
    if debug:
        a.write.saveAsTable("dbg")
    if keep:
        a = a.cache()
    a.write.saveAsTable("x")


def elif_arm(p, mode):
    a = spark.read.parquet(p).groupBy("k").count()  # expect: PRF006
    if mode == "debug":
        a.write.saveAsTable("dbg")
    elif mode == "keep":
        a = a.cache()
    a.write.saveAsTable("x")


def filtered_on_one_way(p, small):
    a = spark.read.parquet(p).groupBy("k").count()  # expect: PRF006
    if small:
        a.write.saveAsTable("all")
        a = a.filter("count > 1")
    a.write.saveAsTable("x")


# Made of it where the rule does not see how.
def helper_result(p, tidy):
    a = spark.read.parquet(p).groupBy("k").count()  # expect: PRF006
    if tidy:
        a.write.saveAsTable("raw")
        a = clean(a)
    a.write.saveAsTable("x")


def through_a_view(p, tidy):
    a = spark.read.parquet(p).groupBy("k").count()  # expect: PRF006
    if tidy:
        a.write.saveAsTable("raw")
        a.createOrReplaceTempView("v")
        a = spark.sql("SELECT k FROM v")
    a.write.saveAsTable("x")


# A release leaves the frame what it was.
def released(p, tidy):
    a = spark.read.parquet(p).groupBy("k").count()  # expect: PRF006
    if tidy:
        a.write.saveAsTable("raw")
        a.unpersist()
    a.write.saveAsTable("x")


# Written before the cache failed.
def fails_after_write(p):
    a = spark.read.parquet(p).groupBy("k").count()  # expect: PRF006
    try:
        a.write.saveAsTable("raw")
        a = a.checkpoint()
    except Exception:
        pass
    a.write.saveAsTable("x")


# Every turn counts what the turns before made of it.
def counted_each_turn(names):
    a = spark.table("t").groupBy("k").count()  # expect: PRF006
    for n in names:
        a.count()
        a = a.withColumn(n, F.lit(1))  # expect: PRF006
    a.write.saveAsTable("x")
