"""No fix: `F` is already read here as what the other file has under that name."""

from tools import *
from pyspark.sql import functions as f  # expect: STY001


def both(df):
    return df.select(F.col("a"), f.col("b"))
