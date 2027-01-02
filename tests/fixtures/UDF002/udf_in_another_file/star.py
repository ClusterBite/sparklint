from masks import *
from pyspark.sql import functions as F


def decorated(df):
    return df.filter(masked(F.col("a")) == "x")  # expect: UDF002


def no_udf(df):
    return df.filter(plain(F.col("a")) == "x")
