from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# A small `spark.range` whose size is held in a constant fits the driver.
R = 100
pdf = spark.range(R).toPandas()
