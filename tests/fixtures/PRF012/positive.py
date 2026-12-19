from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

df = spark.table("orders")
# The cache stores every exploded row; the filter on an older column runs after it.
a = df.withColumn("item", F.explode("items")).cache().filter(F.col("country") == "ZA")  # expect: PRF012
b = (
    df.select("id", "country", F.explode("items").alias("item"))  # expect: PRF012
    .persist()
    .where("country = 'ZA'")
)
x = df.withColumn("item", F.explode("items"))
c = x.cache().filter(F.col("country") == "ZA")  # expect: PRF012

# Not reported: with no cache Spark moves the filter below the explode itself.
d = df.withColumn("item", F.explode("items")).filter(F.col("country") == "ZA")
e = df.select("id", "country", F.explode("items").alias("item")).where("country = 'ZA'")
f = df.withColumn("item", F.explode("items")).orderBy("id").filter(F.col("country") == "ZA")
# Not reported: the cached frame has a name, so other code may read every row of it.
y = df.withColumn("item", F.explode("items")).cache()
g = y.filter(F.col("country") == "ZA")
