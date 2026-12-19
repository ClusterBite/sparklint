# The shared small-loop question (sparklint_semantic::runs): every loop around the
# write has a literal / constant iterable and their item counts multiply to at most
# `driver-loop-small-max` (10): info.
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

REGIONS = ("eu", "us")


def constant_list(df: DataFrame):
    for r in REGIONS:
        df.filter(F.col("r") == r).write.mode("append").saveAsTable("cat.db.by_region")  # expect: IOD006[info]


def small_inner_loop(df: DataFrame, days):
    for d in days:
        for r in ["eu", "us"]:
            df.filter((F.col("d") == d) & (F.col("r") == r)).write.mode("append").saveAsTable("cat.db.out")  # expect: IOD006[warning]


def small_outer_loop(df: DataFrame, days):
    for r in ["eu", "us"]:
        for d in days:
            df.filter((F.col("d") == d) & (F.col("r") == r)).write.mode("append").saveAsTable("cat.db.out")  # expect: IOD006[warning]


def small_product(df: DataFrame):
    for d in ["mon", "tue"]:
        for r in REGIONS:
            df.filter((F.col("d") == d) & (F.col("r") == r)).write.mode("append").saveAsTable("cat.db.out")  # expect: IOD006[info]


def large_product(df: DataFrame):
    for d in ["mon", "tue", "wed", "thu", "fri", "sat"]:
        for r in REGIONS:
            df.filter((F.col("d") == d) & (F.col("r") == r)).write.mode("append").saveAsTable("cat.db.out")  # expect: IOD006[warning]
