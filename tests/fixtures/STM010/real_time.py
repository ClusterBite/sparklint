from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# Spark refuses maxOffsetsPerTrigger in real-time mode, and a continuous query has no
# micro-batches: there is nothing to cap in this file.
events = (
    spark.readStream.format("kafka")
    .option("subscribe", "events")
    .option("startingOffsets", "earliest")
    .load()
)
(
    events.writeStream.format("kafka")
    .option("checkpointLocation", "/chk/a")
    .trigger(realTime="5 minutes")
    .start()
)
writer = events.writeStream.format("kafka").option("checkpointLocation", "/chk/b")
writer.trigger(continuous="1 second").start()
