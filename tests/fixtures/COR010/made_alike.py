import functools

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


def gathered(paths, load):
    out = None
    for path in paths:
        part = spark.read.option("header", True).csv(path)
        if out is None:
            out = part
        else:
            # The same code read both, only the item differs.
            out = out.union(part)  # expect: COR010[info]
    return out


def all_tables(names):
    return functools.reduce(DataFrame.union, [spark.table(n) for n in names])  # expect: COR010[info]


def onto_another(paths):
    out = spark.table("base")
    for path in paths:
        out = out.union(spark.read.csv(path))  # expect: COR010[warning]
    return out


def two_kinds(path):
    a = spark.read.csv(path)
    b = a.groupBy("k").agg(F.sum("v").alias("v"))
    return functools.reduce(DataFrame.union, [a, b])  # expect: COR010[warning]
