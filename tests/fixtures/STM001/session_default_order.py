from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
src = spark.readStream.table("raw")

# Started before the session default is set: the query has no checkpoint.
q1 = src.writeStream.toTable("bronze")  # expect: STM001

spark.conf.set("spark.sql.streaming.checkpointLocation", "/chk/root")
q2 = src.writeStream.toTable("silver")

# Unset again: later queries have no default.
spark.conf.unset("spark.sql.streaming.checkpointLocation")
q3 = src.writeStream.toTable("gold")  # expect: STM001
