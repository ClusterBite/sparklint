import findspark

findspark.init()

from pyspark.sql import SparkSession

# The file looks for a Spark installation on its own machine: no cluster to move from.
spark = SparkSession.builder.getOrCreate()
spark.sparkContext.setLogLevel("ERROR")  # expect: DBX001[info]
