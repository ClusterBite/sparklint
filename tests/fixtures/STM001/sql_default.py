from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

spark.sql("SET spark.sql.streaming.checkpointLocation = /chk/root")
src = spark.readStream.table("raw")
q = src.writeStream.toTable("bronze")

# A quoted value is kept with its quotes, but a path setting accepts it: still set.
spark.sql("SET spark.sql.streaming.checkpointLocation = '/chk/other'")
q2 = src.writeStream.toTable("bronze2")
