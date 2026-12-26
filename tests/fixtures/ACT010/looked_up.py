from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("sales")

# One row shown, every input row read.
one = df.groupBy("country").count().filter(F.col("country") == "ZA")
one.show()  # expect: ACT010
df.limit(1).show()
