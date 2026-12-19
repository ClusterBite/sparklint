from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


def build(spark):
    df = spark.table("t").groupBy("k").count().cache()  # expect: PRF009
    df.count()
    df.write.saveAsTable("x")


def build2(spark):
    d = spark.table("t")
    d.persist()  # expect: PRF009
    d.count()
    d.collect()


def uncache_other(spark):
    d = spark.table("t").cache()  # expect: PRF009
    d.count()
    d.collect()
    spark.sql("UNCACHE TABLE other")


# The unbound spelling hands the frame on like `d.union(other)`: nothing frees it.
def unbound_union(spark, other):
    d = spark.table("t").filter("x > 0").cache()  # expect: PRF009
    DataFrame.union(d, other).write.saveAsTable("x")
    d.count()


def unbound_other_side(spark, base):
    d = spark.table("t").cache()  # expect: PRF009
    DataFrame.unionByName(base, other=d).count()
    d.collect()
