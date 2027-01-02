from pyspark.sql import SparkSession

from helpers import enrich

spark = SparkSession.builder.getOrCreate()


def save(df, batch_id):
    df.write.mode("append").saveAsTable("out")


def made_up():
    return spark.readStream.format("rate").load()


def topic(name):
    return spark.readStream.format("kafka").option("subscribe", name).load()


rate = spark.readStream.format("rate").load()
lines = spark.readStream.format("socket").option("host", "h").option("port", 9009).load()

# Not one of the streams can be read again.
rate.selectExpr("CAST(value AS STRING) AS value").union(lines).writeStream.foreachBatch(save).start()
made_up().writeStream.foreachBatch(save).start()
# A table is read whole for every batch: it has no place to bring back.
rate.join(spark.table("dim"), "value").writeStream.foreachBatch(save).start()
rate.join(spark.createDataFrame([(1, "a")], ["value", "n"]), "value").writeStream.foreachBatch(save).start()

# One of them can, or is not known.
rate.join(topic("t"), "value").writeStream.foreachBatch(save).start()  # expect: STM001
rate.union(spark.readStream.table("raw")).writeStream.foreachBatch(save).start()  # expect: STM001
rate.union(enrich(spark)).writeStream.foreachBatch(save).start()  # expect: STM001
rate.union(spark.readStream.load("/in")).writeStream.foreachBatch(save).start()  # expect: STM001
topic("t").createOrReplaceTempView("events")
rate.join(spark.table("events"), "value").writeStream.foreachBatch(save).start()  # expect: STM001
