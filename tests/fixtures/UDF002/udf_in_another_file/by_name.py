import masks
from masks import masked, plain, scored
from pyspark.sql import functions as F


def decorated(df):
    return df.filter(masked(F.col("a")) == "x")  # expect: UDF002


def held(df):
    return df.filter(scored(F.col("a")) == "x")  # expect: UDF002


def of_the_module(df):
    return df.filter(masks.masked(F.col("a")) == "x")  # expect: UDF002


def no_udf(df):
    return df.filter(plain(F.col("a")) == "x")
