# The fold reads the steps a loop rebuilds the frame with through a
# DataFrame.transform callback (an inline lambda or a same-file def returning a
# step chain) and through one temp name bound earlier in the loop body. No fix:
# the rewrite needs the literal `df = df.withColumn(..)`.
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def add_flag(d: DataFrame, c: str) -> DataFrame:
    return d.withColumn(c + "_flag", F.lit(True))


def lambda_callback(df: DataFrame, cols):
    for c in cols:
        df = df.transform(lambda d: d.withColumn(c, F.upper(F.col(c))))  # expect: PRF001
    return df


def def_callback(df: DataFrame, cols):
    for c in cols:
        df = df.transform(add_flag, c)  # expect: PRF001
    return df


def temp_name(df: DataFrame, cols):
    for c in cols:
        tmp = df.withColumn(c, F.upper(F.col(c)))  # expect: PRF001
        df = tmp
    return df


def small_temp(df: DataFrame):
    for c in ["a", "b"]:
        tmp = df.withColumn(c, F.lit(1))  # expect: PRF001[info]
        df = tmp
    return df


# Not rebuilt per item: a temp made before the loop, two names in a row, a
# callback that does not continue its frame, a def with more than one return.
def temp_before_loop(df: DataFrame, cols):
    tmp = df.withColumn("x", F.lit(1))
    for c in cols:
        df = tmp
    return df


def two_names(df: DataFrame, cols):
    for c in cols:
        a = df.withColumn(c, F.lit(1))
        b = a
        df = b
    return df


def fresh_frame(df: DataFrame, spark, cols):
    for c in cols:
        df = df.transform(lambda d: spark.table(c).withColumn("x", F.lit(1)))
    return df


def steps(d: DataFrame, c: str) -> DataFrame:
    d = d.withColumn(c, F.lit(1))
    return d


def multi_statement_def(df: DataFrame, cols):
    for c in cols:
        df = df.transform(steps, c)
    return df
