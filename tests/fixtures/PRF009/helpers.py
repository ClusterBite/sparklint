"""A cached frame that only functions of this file read: does one of them release it?"""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
other = spark.table("other")


def save(df, path):
    df.write.parquet(path)


def log_count(df: DataFrame, name):
    print(name, df.count())


def release(df):
    if df is not None and df.is_cached:
        df.unpersist()


def save_and_release(df, path):
    kept = df
    df.write.parquet(path)
    kept.unpersist()


def finish(df, path):
    save(df, path)
    release(df)


def add_flag(df):
    return df.withColumn("f", F.lit(1))


def never_released():
    x = spark.table("t").groupBy("k").count().cache()  # expect: PRF009
    log_count(x, "x")
    save(x, "/o")


# It releases a frame made of the cached one, which holds nothing.
def another_frame_released():
    x = spark.table("t").groupBy("k").count().cache()  # expect: PRF009
    log_count(x, "x")
    save(x, "/o")
    release(x.filter(F.col("k") > 0))


# --- released, or out of sight


def released_by_a_function():
    x = spark.table("t").groupBy("k").count().cache()
    log_count(x, "x")
    save(x, "/o")
    release(x)


def released_by_the_last_reader():
    x = spark.table("t").groupBy("k").count().cache()
    log_count(x, "x")
    save_and_release(x, "/o")


def released_two_functions_down():
    x = spark.table("t").groupBy("k").count().cache()
    log_count(x, "x")
    finish(x, "/o")


def first_a_part_then_the_frame():
    x = spark.table("t").groupBy("k").count().cache()
    log_count(x, "x")
    finish(x.filter(F.col("k") > 0), "/a")
    finish(x, "/o")


def comes_back():
    x = spark.table("t").groupBy("k").count().cache()
    log_count(x, "x")
    y = add_flag(x)
    y.write.parquet("/o")
    y.count()


# The parameter and its cached name are one frame.
def released_under_the_other_name(df: DataFrame):
    x = df.cache()
    x.count()
    x.write.parquet("/o")
    df.unpersist()
