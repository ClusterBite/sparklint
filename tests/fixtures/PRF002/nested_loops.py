# The small-loop question counts every loop around the fold
# (sparklint_semantic::runs): the item counts multiply.
from pyspark.sql import DataFrame


def per_day(df: DataFrame, days):
    for d in days:
        for c in ["x", "y"]:
            df = df.withColumnRenamed(c + "_" + d, c + "_" + d + "_old")  # expect: PRF002[warning]
    return df


def small_product(df: DataFrame):
    for d in ["a", "b"]:
        for c in ["x", "y"]:
            df = df.withColumnRenamed(c + "_" + d, c + "_" + d + "_old")  # expect: PRF002[info]
    return df
