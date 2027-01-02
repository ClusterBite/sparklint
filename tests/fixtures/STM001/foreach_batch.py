import logging

import requests
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from helpers import store

spark = SparkSession.builder.getOrCreate()
log = logging.getLogger(__name__)
src = spark.readStream.format("kafka").option("subscribe", "t").load()


# A console sink written by hand: nothing is stored.
def show_batch(df, batch_id):
    if df.count() == 0:
        return
    df.createOrReplaceTempView("batch")
    print(f"batch {batch_id}")
    spark.sql("SELECT key, count(*) AS n FROM batch GROUP BY key").show()


def report(df, batch_id):
    total = df.agg(F.sum("value")).first()[0]
    log.info("batch %s: %s", batch_id, total)
    for row in reversed(df.tail(5)):
        line(row)


def line(row):
    print("{} {}".format(row["key"].upper(), row["value"]))


def print_row(row):
    print(row)


src.writeStream.foreachBatch(show_batch).start()
src.writeStream.foreachBatch(report).start()
src.writeStream.foreachBatch(lambda df, i: df.show()).start()
src.writeStream.foreachBatch(func=lambda df, i: df.write.format("console").save()).start()
src.writeStream.foreach(print_row).start()


# Something is stored, or may be.
def save(df, batch_id):
    print(batch_id)
    df.write.mode("append").saveAsTable("out")


def save_sql(df, batch_id):
    df.createOrReplaceTempView("batch")
    spark.sql("INSERT INTO out SELECT * FROM batch").show()


def hand_on(df, batch_id):
    df.show()
    store(df)


def send(row):
    print(row)
    requests.post("https://example.com", json=row.asDict())


def per_row(df, batch_id):
    print(batch_id)
    df.foreach(send)


def nothing(df, batch_id):
    pass


src.writeStream.foreachBatch(save).start()  # expect: STM001 ~"writeStream.foreachBatch(..).start()" ~"temporary folder"
src.writeStream.foreachBatch(save_sql).start()  # expect: STM001
src.writeStream.foreachBatch(hand_on).start()  # expect: STM001
src.writeStream.foreachBatch(per_row).start()  # expect: STM001
src.writeStream.foreachBatch(nothing).start()  # expect: STM001
src.writeStream.foreachBatch(store).start()  # expect: STM001
src.writeStream.foreach(send).start()  # expect: STM001 ~"writeStream.foreach(..).start()"

# The last of `format` and `foreachBatch` is the sink.
src.writeStream.format("console").foreachBatch(save).start()  # expect: STM001 ~"temporary folder"
src.writeStream.foreachBatch(show_batch).format("delta").start("/o")  # expect: STM001 ~"refuses to start"
src.writeStream.foreachBatch(show_batch).start("/o", "delta")  # expect: STM001 ~"refuses to start"
