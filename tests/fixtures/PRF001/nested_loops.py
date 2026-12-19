# The small-loop question counts every loop around the fold
# (sparklint_semantic::runs): the item counts multiply.
import functools

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def per_day(df: DataFrame, days):
    # a literal pair inside a loop over a parameter: N x 2 projections
    for d in days:
        for c in ["x", "y"]:
            df = df.withColumn(c + "_" + d, F.lit(d))  # expect: PRF001[warning]
    return df


def small_product(df: DataFrame):
    # 2 x 3 projections: a few
    for d in ["a", "b"]:
        for c in ("x", "y", "z"):
            df = df.withColumn(c + "_" + d, F.lit(d))  # expect: PRF001[info]
    return df


def large_product(df: DataFrame):
    # 4 x 3 projections
    for d in ["a", "b", "c", "e"]:
        for c in ("x", "y", "z"):
            df = df.withColumn(c + "_" + d, F.lit(d))  # expect: PRF001[warning]
    return df


def reduce_per_day(df: DataFrame, days):
    # a reduce over a literal pair, run once per day
    for d in days:
        df = functools.reduce(lambda acc, c: acc.withColumn(c + "_" + d, F.lit(d)), ["x", "y"], df)  # expect: PRF001[warning]
    return df


def reduce_small_product(df: DataFrame):
    for d in ["a", "b"]:
        df = functools.reduce(lambda acc, c: acc.withColumn(c + "_" + d, F.lit(d)), ["x", "y"], df)  # expect: PRF001[info]
    return df
