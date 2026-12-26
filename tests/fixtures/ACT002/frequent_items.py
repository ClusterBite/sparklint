from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.table("raw.events")

# One row: an array of frequent values per column.
common = df.stat.freqItems(["a", "b"], 0.6).collect()
same = df.freqItems(["a"]).collect()
pairs = df.stat.sampleBy("a", {1: 0.1}).collect()  # expect: ACT002[info]
