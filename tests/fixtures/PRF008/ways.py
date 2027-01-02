from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# Cached on one way, read once after it.
def cache_flag(p, keep):
    a = spark.read.parquet(p).groupBy("k").count()
    if keep:
        a = a.cache()  # expect: PRF008
    a.write.saveAsTable("x")


# Read once on the way that keeps it; the other way reads another frame.
def replaced_after_read(p, debug):
    a = spark.read.parquet(p).groupBy("k").count().cache()  # expect: PRF008
    if debug:
        a.count()
        a = spark.table("z")
    a.write.saveAsTable("x")


# Traps: two reads on one way.
def replaced_on_one_way(p, debug):
    a = spark.read.parquet(p).groupBy("k").count().cache()
    if debug:
        a = spark.table("z")
    a.write.saveAsTable("x")
    a.write.saveAsTable("y")


def filtered_after_read(p, small):
    a = spark.read.parquet(p).groupBy("k").count().cache()
    if small:
        a.count()
        a = a.filter("count > 1")
    a.write.saveAsTable("x")


def through_a_helper(p, tidy):
    a = spark.read.parquet(p).groupBy("k").count().cache()
    if tidy:
        a.count()
        a = clean(a)
    a.write.saveAsTable("x")


# Every turn joins what the turns before made of it.
def grown_in_loop(names):
    c = spark.table("t").groupBy("k").count().cache()
    a = c
    for n in names:
        a = a.join(c.withColumnRenamed("count", n), "k")
    a.write.saveAsTable("x")


# `df.cache()` caches the frame under its first name too.
def kept_under_another_name(p):
    df = spark.read.parquet(p).groupBy("k").count()
    kept = df.cache()
    kept.write.saveAsTable("x")
    df.write.saveAsTable("y")


def grown_from_a_kept_frame(p, names):
    df = spark.read.parquet(p).groupBy("k").count()
    kept = df.cache()
    for n in names:
        kept = kept.join(spark.table(n), "k").cache()
    kept.write.saveAsTable("x")
    kept.write.saveAsTable("y")
    df.write.saveAsTable("z")


def kept_and_read_once(p):
    df = spark.read.parquet(p).groupBy("k").count()
    df.write.saveAsTable("before")
    kept = df.cache()  # expect: PRF008
    kept.write.saveAsTable("x")


# Released before the first name is read again.
def released_before_the_next_read(p):
    df = spark.read.parquet(p).groupBy("k").count()
    kept = df.persist()  # expect: PRF008
    kept.count()
    kept.unpersist()
    df.write.saveAsTable("y")
