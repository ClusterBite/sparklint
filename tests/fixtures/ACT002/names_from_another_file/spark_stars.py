"""The star imports of Spark itself."""

from pyspark.sql import *
from pyspark.sql.types import *

current = SparkSession.builder.getOrCreate()


def session():
    return current.table("a.b").collect()  # expect: ACT002


def annotated(d: DataFrame):
    return d.collect()  # expect: ACT002


def not_a_name_of_spark():
    return Orders().collect()
