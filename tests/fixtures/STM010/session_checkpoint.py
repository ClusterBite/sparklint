from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.streaming.checkpointLocation", "/chk")
events = spark.readStream.format("kafka").option("subscribe", "events").load()  # expect: STM010
events.writeStream.format("parquet").start("/data/events")
