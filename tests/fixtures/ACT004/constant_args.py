from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
rdd = spark.read.table("events").rdd

# `rdd.take(N)` with the count held in a constant is bounded like `df.take(N)`.
N = 5
for r in rdd.take(N):
    print(r)
