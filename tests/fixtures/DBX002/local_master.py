from pyspark.sql import SparkSession

# The code runs on one machine by choice.
spark = SparkSession.builder.master("local[2]").getOrCreate()
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[info]
