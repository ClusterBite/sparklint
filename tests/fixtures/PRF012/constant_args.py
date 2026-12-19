from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("orders")

# Column names held in constants are read: the filter does not use the exploded column.
ITEM = "item"
a = df.withColumn(ITEM, F.explode("items")).cache().filter(F.col("country") == "NL")  # expect: PRF012
b = df.select("*", F.explode("items").alias(ITEM)).cache().filter(F.col("country") == "NL")  # expect: PRF012

# ... and here it does.
c = df.withColumn(ITEM, F.explode("items")).cache().filter(F.col("item") > 1)
d = df.select("*", F.explode("items").alias(ITEM)).cache().filter(F.col("item") > 1)
