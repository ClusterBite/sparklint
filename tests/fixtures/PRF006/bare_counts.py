from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


# Counting the rows of a CSV file parses none, whatever plain columns are picked first.
def picked():
    df = spark.read.csv("/in/a.csv", header=True)  # expect: PRF006[info]
    df.select("a", F.upper("b")).count()
    df.write.mode("append").saveAsTable("silver.a")


def held_columns():
    df = spark.read.csv("/in/b.csv", header=True)  # expect: PRF006[info]
    cols = ["a", "b"]
    df.select(*cols).withColumn("c", F.lit(1)).drop("a").count()
    df.write.mode("append").saveAsTable("silver.b")


def renamed_under_a_name():
    df = spark.read.csv("/in/c.csv", header=True)  # expect: PRF006[info]
    small = df.withColumnRenamed("a", "z")
    small.select("z").count()
    df.write.mode("append").saveAsTable("silver.c")


# An array has to be parsed to count its items.
def exploded():
    df = spark.read.csv("/in/d.csv", header=True)  # expect: PRF006[warning]
    df.withColumn("x", F.explode(F.split("q", ","))).count()
    df.write.mode("append").saveAsTable("silver.d")


def exploded_from_a_dict():
    df = spark.read.csv("/in/e.csv", header=True)  # expect: PRF006[warning]
    added = {"x": F.explode(F.split("q", ","))}
    df.withColumns(added).count()
    df.write.mode("append").saveAsTable("silver.e")


# So do a filter and NULLs left out.
def filtered():
    df = spark.read.csv("/in/f.csv", header=True)  # expect: PRF006[warning]
    df.select("a").filter("a > 1").count()
    df.write.mode("append").saveAsTable("silver.f")


def without_nulls():
    df = spark.read.csv("/in/g.csv", header=True)  # expect: PRF006[warning]
    df.na.drop().count()
    df.write.mode("append").saveAsTable("silver.g")


# Columns made elsewhere: no generator is seen, and they are nearly always plain.
def not_known(items):
    df = spark.read.csv("/in/h.csv", header=True)  # expect: PRF006[info]
    df.select(*items).count()
    df.write.mode("append").saveAsTable("silver.h")
