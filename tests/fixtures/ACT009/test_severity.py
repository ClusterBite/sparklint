from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

# A test file (by its name): a note.
a = df.collect()[0]  # expect: ACT009[info]
b = len(df.collect())  # expect: ACT009[info]
