from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("sales")

# One row, but each write runs the aggregate again.
one = df.groupBy("country").count().filter(F.col("country") == "ZA")  # expect: PRF006
one.write.parquet("a")
one.write.parquet("b")
few = df.limit(10).groupBy("country").count().filter(F.col("country") == "ZA")
few.write.parquet("c")
few.write.parquet("d")
