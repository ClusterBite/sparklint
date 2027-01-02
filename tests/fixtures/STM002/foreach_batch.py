from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
src = spark.readStream.table("raw")


def replace(batch, batch_id):
    batch.write.mode("overwrite").saveAsTable("latest")


# The function runs once per batch: with several batches only the last one is left in
# `latest`, so the swap is not a safe fix, wherever foreachBatch stands in the chain.
src.writeStream.foreachBatch(replace).option("checkpointLocation", "/c1").trigger(once=True).start()  # expect: STM002 help~"several times"
src.writeStream.trigger(once=True).option("checkpointLocation", "/c2").foreachBatch(replace).start()  # expect: STM002 help~"several times"

# The writer goes on elsewhere: what it ends in is not seen here.
w = src.writeStream.option("checkpointLocation", "/c3").trigger(once=True)  # expect: STM002
w.foreachBatch(replace).start()

# A sink gets the same rows in one batch or in ten.
src.writeStream.option("checkpointLocation", "/c4").trigger(once=True).start("/t4")  # expect: STM002
