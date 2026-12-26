from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# One query resumes from its checkpoint: the batch after downtime reads the backlog.
events = (
    spark.readStream.format("kafka")
    .option("subscribe", "events")
    .option("startingOffsets", "latest")
    .load()  # expect: STM010[info] ~"resumes from its checkpoint" !~"earliest"
)
events.writeStream.format("console").start()
query = (
    events.writeStream.format("delta")
    .option("checkpointLocation", "/chk/events")
    .toTable("events")
)
query.awaitTermination()
