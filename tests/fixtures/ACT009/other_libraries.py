import polars as pl
from snowflake.snowpark import DataFrame
from snowflake.snowpark import functions as F


# Frames of other libraries with Spark's method names.
def days(dataframe: DataFrame):
    return dataframe.select(F.datediff("days", F.min("d"), F.max("d"))).collect()[0][0]


def rows(dataframe: "DataFrame"):
    return len(dataframe.filter(F.col("x") > 1).collect())


def top(lf: pl.LazyFrame):
    return lf.select(pl.max("x")).collect()[0]
