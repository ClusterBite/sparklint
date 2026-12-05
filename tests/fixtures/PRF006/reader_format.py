from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


# The reader names its costly format in any spelling pyspark accepts: the plan cost
# reads the same format table and spellings as the IO rules.
def load_format_keyword():
    raw = spark.read.load("/landing/a", format="csv", header=True)  # expect: PRF006
    raw.filter(F.col("ok")).write.saveAsTable("good_a")
    raw.filter(~F.col("ok")).write.saveAsTable("bad_a")


def load_format_positional():
    raw = spark.read.load("/landing/b", "json")  # expect: PRF006
    raw.filter(F.col("ok")).write.saveAsTable("good_b")
    raw.filter(~F.col("ok")).write.saveAsTable("bad_b")


def format_source_keyword():
    raw = spark.read.format(source="csv").option("header", True).load("/landing/c")  # expect: PRF006
    raw.filter(F.col("ok")).write.saveAsTable("good_c")
    raw.filter(~F.col("ok")).write.saveAsTable("bad_c")


# Traps: formats that are no costly scan, in the same spellings.
def cheap_formats():
    p = spark.read.load("/landing/d", format="parquet")
    p.filter(F.col("ok")).write.saveAsTable("good_d")
    p.filter(~F.col("ok")).write.saveAsTable("bad_d")
    q = spark.read.format(source="delta").load("/landing/e")
    q.filter(F.col("ok")).write.saveAsTable("good_e")
    q.filter(~F.col("ok")).write.saveAsTable("bad_e")
    r = spark.read.load("/landing/f", format=None)
    r.filter(F.col("ok")).write.saveAsTable("good_f")
    r.filter(~F.col("ok")).write.saveAsTable("bad_f")
