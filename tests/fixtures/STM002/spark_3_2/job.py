from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# Not reported: Spark 3.2 has no `availableNow`, and `once` is not deprecated there.
src = spark.readStream.table("raw")
q = src.writeStream.trigger(once=True).option("checkpointLocation", "/c").toTable("t")
