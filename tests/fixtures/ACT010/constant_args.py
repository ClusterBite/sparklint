from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# A small range held in a constant is a cheap preview.
R = 100
display(spark.range(R))
display(spark.range(0, R))
