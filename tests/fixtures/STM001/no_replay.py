from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


def save(df, batch_id):
    df.write.mode("append").saveAsTable("out")


# A socket keeps nothing to read again after a restart, with or without a checkpoint.
lines = spark.readStream.format("socket").option("host", "h").option("port", 9009).load()
words = lines.select(F.explode(F.split("value", " ")).alias("word"))
words.groupBy("word").count().writeStream.foreach(print).outputMode("update").start()

# Made-up rows of a test.
spark.readStream.format("rate").load().writeStream.foreachBatch(save).start()

kafka = spark.readStream.format("kafka").option("subscribe", "t").load()
kafka.writeStream.foreachBatch(save).start()  # expect: STM001

# The other side can be read again.
both = kafka.select("value").union(lines)
both.writeStream.foreachBatch(save).start()  # expect: STM001
