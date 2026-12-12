from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
src = spark.readStream.table("raw")

# A bare RESET drops the session's checkpoint root: the query has none any more.
spark.sql("SET spark.sql.streaming.checkpointLocation = /chk/root")
spark.sql("RESET")
q = src.writeStream.toTable("bronze")  # expect: STM001

# Set again after the RESET: in force.
spark.sql("SET spark.sql.streaming.checkpointLocation = /chk/root")
q2 = src.writeStream.toTable("bronze2")
