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

one.cube("a", "b", "c", "d", "e", "f").count().write.parquet("a")
checked.cube("a", "b", "c", "d", "e", "f").count().write.parquet("b")
some.cube("a", "b", "c", "d", "e", "f").count().write.parquet("c")  # expect: PRF024
