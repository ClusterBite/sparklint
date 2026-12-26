import findspark

findspark.init()

from pyspark.sql import SparkSession

# It names a cluster.
spark = SparkSession.builder.master("yarn").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")  # expect: DBX001[warning]
