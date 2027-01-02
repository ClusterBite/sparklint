from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

one = spark.read.parquet("profiles")
assert one.count() == 1
for row in one.collect():
    print(row)
for row in df.groupBy("k").count().filter(F.col("k") == "x").collect():
    print(row)

two = spark.read.parquet("two")
assert two.count() == 2
for row in two.collect():
    print(row)

many = spark.read.parquet("many")
assert many.count() == 2_000_000
for row in many.collect():  # expect: ACT004
    print(row)
