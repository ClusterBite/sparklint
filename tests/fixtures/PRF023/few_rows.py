from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


# Twelve rows in the code: the extra job reads nothing.
sample = spark.createDataFrame([("a", "x", 1), ("a", "y", 2), ("b", "x", 3)], ["k", "p", "v"])
sample.groupBy("k").pivot("p").sum("v").show()
spark.table("raw.a").groupBy("k").pivot("p").sum("v").show()  # expect: PRF023
