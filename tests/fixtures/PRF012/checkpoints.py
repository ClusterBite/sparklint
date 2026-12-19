from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

df = spark.table("orders")
# A checkpoint stores every exploded row too and stops the filter moving below it.
a = df.withColumn("item", F.explode("items")).checkpoint().filter(F.col("country") == "ZA")  # expect: PRF012
b = df.withColumn("item", F.explode("items")).localCheckpoint().filter("country = 'ZA'")  # expect: PRF012
c = df.withColumn("item", F.explode("items")).checkpoint(eager=False).where(F.col("country") == "ZA")  # expect: PRF012
d = df.withColumn("item", F.explode("items")).localCheckpoint().orderBy("id").filter(F.col("country") == "ZA")  # expect: PRF012

# Not reported: the filter reads the exploded column.
e = df.withColumn("item", F.explode("items")).checkpoint().filter(F.col("item") > 1)
# Not reported: the checkpointed frame has a name, so other code may read every row of it.
y = df.withColumn("item", F.explode("items")).localCheckpoint()
f = y.filter(F.col("country") == "ZA")
# Not reported: a limit between them changes which rows the filter sees.
g = df.withColumn("item", F.explode("items")).checkpoint().limit(10).filter(F.col("country") == "ZA")
