from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("sales")
big = spark.table("events")

# One group looked up by its key, and a frame the code checked: at most one row.
one = df.groupBy("country").agg(F.sum("x").alias("t")).filter(F.col("country") == "ZA")
checked = spark.table("settings")
assert checked.count() == 1

# A key left open: the data decides.
some = df.groupBy("country", "city").count().filter(F.col("country") == "ZA")


@F.udf("boolean")
def ok(x):
    return x > 1


one.filter(ok("t")).write.parquet("a")
checked.filter(ok("t")).write.parquet("b")
some.filter(ok("count")).write.parquet("c")  # expect: UDF002
