from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("sales")

# One row out, but the whole aggregate ran for a result nobody reads.
one = df.groupBy("country").count().filter(F.col("country") == "ZA")
one.collect()  # expect: ACT007
df.limit(1).collect()
