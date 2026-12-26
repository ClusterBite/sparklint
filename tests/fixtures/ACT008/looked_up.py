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

big.filter(F.col("k").isin([r.t for r in one.collect()])).write.parquet("a")
big.filter(F.col("k").isin([r.t for r in checked.collect()])).write.parquet("b")
big.filter(F.col("k").isin([r.city for r in some.collect()])).write.parquet("c")  # expect: ACT008
