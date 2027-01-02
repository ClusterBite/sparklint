from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# One of the queries runs in micro-batches.
events = (
    spark.readStream.format("kafka")
    .option("subscribe", "events")
    .option("startingOffsets", "earliest")
    .load()  # expect: STM010
)
events.writeStream.format("kafka").option("checkpointLocation", "/chk/a").trigger(realTime="5 minutes").start()
events.writeStream.option("checkpointLocation", "/chk/b").trigger(processingTime="1 minute").toTable("events")
