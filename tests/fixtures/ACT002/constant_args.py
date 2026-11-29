from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# `spark.range` bounds held in constants are read like every other argument: a small
# range fits the driver.
R = 100
small = spark.range(R).collect()
pair = spark.range(0, R).collect()
