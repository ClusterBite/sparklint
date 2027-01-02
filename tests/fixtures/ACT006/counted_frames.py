from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

out = spark.table("orders")
assert out.count() == 12
assert out.filter("id IS NULL").count() == 0

# The count itself, of a frame of any size.
rest = spark.table("orders")
assert rest.filter("id IS NULL").count() == 0  # expect: ACT006
assert rest.count() == 0  # expect: ACT006
