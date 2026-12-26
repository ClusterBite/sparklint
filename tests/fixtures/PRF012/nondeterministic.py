from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

df = spark.table("orders")
r = F.rand(seed=7)
# A column made with a random / nondeterministic function between the explode and the
# filter: Spark only moves a filter through a projection whose values are deterministic.
a = df.withColumn("item", F.explode("items")).withColumn("bucket", F.rand()).filter(F.col("country") == "ZA")  # expect: PRF012
b = df.withColumn("item", F.explode("items")).withColumn("row_id", F.monotonically_increasing_id()).filter("country = 'ZA'")  # expect: PRF012
c = df.withColumn("item", F.explode("items")).withColumn("bucket", r).where(F.col("country") == "ZA")  # expect: PRF012
d = df.withColumn("item", F.explode("items")).withColumn("id", F.expr("uuid()")).drop("x").filter(F.col("country") == "ZA")  # expect: PRF012
e = df.withColumn("item", F.explode("items")).withColumn("p", F.spark_partition_id() + 1).filter(F.col("country") == "ZA")  # expect: PRF012

# Not reported: a deterministic column between (Spark pushes the filter itself).
f = df.withColumn("item", F.explode("items")).withColumn("year", F.year("ts")).filter(F.col("country") == "ZA")
# Not reported: the filter reads the random column, so it cannot move below it anyway.
g = df.withColumn("item", F.explode("items")).withColumn("bucket", F.rand()).filter(F.col("bucket") < 0.1)
# Not reported: the filter reads the exploded column.
h = df.withColumn("item", F.explode("items")).withColumn("bucket", F.rand()).filter(F.col("item") > 1)
# Not reported: the random column comes before the explode.
i = df.withColumn("bucket", F.rand()).withColumn("item", F.explode("items")).filter(F.col("country") == "ZA")
# Not reported: the frame with the random column has a name; other code may read it.
y = df.withColumn("item", F.explode("items")).withColumn("bucket", F.rand())
j = y.filter(F.col("country") == "ZA")
