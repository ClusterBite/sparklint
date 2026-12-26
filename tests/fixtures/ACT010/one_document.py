from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# How many rows a document holds is not known, and showing them parses all of it.
df = spark.read.option("multiLine", True).json("/in/one.json")
df.show()  # expect: ACT010
