from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

# Not a test file, though its name holds the word.
a = df.collect()[0]  # expect: ACT009[warning]
b = len(df.collect())  # expect: ACT009[warning]
