from pyspark.sql import SparkSession, Window, functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("sales")
big = spark.table("events")

# One group looked up by its key: at most one row.
one = df.groupBy("country").agg(F.sum("x").alias("t")).filter(F.col("country") == "ZA")

# A key left open: the data decides.
some = df.groupBy("country", "city").count().filter(F.col("country") == "ZA")

one.withColumn("n", F.row_number().over(Window.orderBy("t"))).write.parquet("a")
some.withColumn("n", F.row_number().over(Window.orderBy("city"))).write.parquet("b")  # expect: PRF005[info]
big.withColumn("n", F.row_number().over(Window.orderBy("x"))).write.parquet("c")  # expect: PRF005[warning]
