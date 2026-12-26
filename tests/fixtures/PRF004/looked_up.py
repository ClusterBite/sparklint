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

big.join(one, big.x > one.t).write.parquet("a")  # expect: PRF004[info]
big.join(checked, big.x > checked.t).write.parquet("b")  # expect: PRF004[info]
big.join(some, big.x > F.col("count")).write.parquet("c")  # expect: PRF004[warning]
