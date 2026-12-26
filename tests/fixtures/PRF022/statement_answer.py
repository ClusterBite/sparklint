from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# The answer is a few rows, the statement still copies every column.
spark.sql("INSERT INTO a SELECT * FROM b").collect()  # expect: PRF022
spark.sql("SELECT * FROM b LIMIT 10").collect()
