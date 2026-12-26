from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# From the latest offsets without a checkpoint, every restart skips the backlog.
events = spark.readStream.format("kafka").option("subscribe", "events").load()
parsed = events.selectExpr("CAST(value AS STRING) AS value")
query = parsed.writeStream.format("console").outputMode("append").start()

# From the earliest offsets, the first batch reads the whole topic all the same.
old = (
    spark.readStream.format("kafka")
    .option("subscribe", "old")
    .option("startingOffsets", "earliest")
    .load()  # expect: STM010 ~"earliest offsets"
)
old.writeStream.format("memory").queryName("old").start()
query.awaitTermination()
