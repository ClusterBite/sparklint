from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


def total(df: DataFrame, cols):
    for c in cols:
        df = df.withColumn("total", F.col("total") + F.col(c))  # expect: PRF001
    return df


def bump(df: DataFrame, n: int):
    for i in range(n):
        df = df.withColumn("n", F.col("n") + 1)  # expect: PRF001
    return df


def running(df: DataFrame, n: int):
    for i in range(1, n):
        df = df.withColumn(f"c{i}", F.col(f"c{i - 1}") + F.col(f"c{i}"))  # expect: PRF001
    return df


def prefixed(df: DataFrame, cols):
    for c in cols:
        df = df.withColumn(c + "_x", F.col(c + "_x") * 2)  # expect: PRF001
    return df


def trimmed(df: DataFrame, cols):
    for c in cols:
        df = df.withColumn(c, F.trim(F.col(c)))  # expect: PRF001
    return df
