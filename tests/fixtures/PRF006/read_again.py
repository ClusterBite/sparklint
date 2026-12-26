from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


# Only the file is read again, and parsing it is the work.
def two_writes():
    df = spark.read.json("/in/a.json")  # expect: PRF006[warning] ~"the JSON source is read and parsed again" !~"lineage"
    df.write.mode("append").saveAsTable("silver.a")
    df.filter("x > 1").write.mode("append").saveAsTable("silver.b")


def shared_group():
    g = spark.table("raw.a").groupBy("k").count()  # expect: PRF006[warning] ~"its full lineage (groupBy)"
    g.write.mode("append").saveAsTable("silver.c")
    g.filter("k > 1").write.mode("append").saveAsTable("silver.d")


# A preview stops after a few rows of the file.
def previews():
    df = spark.read.json("/in/b.json")
    df.show()
    df.write.mode("append").saveAsTable("silver.e")


def one_write_and_a_count():
    df = spark.read.csv("/in/c.csv", header=True)  # expect: PRF006[info] ~"computed 2 times"
    df.write.mode("append").saveAsTable("silver.f")
    print(df.count())


# Spark parses JSON lines to count them.
def json_count():
    df = spark.read.json("/in/c.json")  # expect: PRF006[warning]
    df.write.mode("append").saveAsTable("silver.g")
    print(df.count())


def filtered_counts():
    df = spark.read.csv("/in/d.csv", header=True)  # expect: PRF006[warning]
    print(df.filter("a > 1").count())
    print(df.filter("b > 1").count())


# One document fits in memory; it is still parsed for each.
def document():
    df = spark.read.option("multiLine", True).json("/in/one.json")  # expect: PRF006[info]
    df.write.mode("append").saveAsTable("silver.h")
    df.filter("x > 1").write.mode("append").saveAsTable("silver.i")
