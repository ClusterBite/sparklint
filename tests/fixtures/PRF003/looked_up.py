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

one.crossJoin(big).write.parquet("a")
big.crossJoin(one).write.parquet("b")
big.crossJoin(checked).write.parquet("c")
some.crossJoin(big).write.parquet("d")  # expect: PRF003[warning]
