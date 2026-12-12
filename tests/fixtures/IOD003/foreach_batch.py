from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
stream = spark.readStream.table("raw.events")


# Spark calls a foreachBatch function with each micro-batch DataFrame.
def to_files(batch, batch_id):
    batch.coalesce(1).write.mode("append").parquet("/out/files")  # expect: IOD003


def to_json(batch, batch_id):
    batch.repartition(1).write.mode("append").json("/out/json")  # expect: IOD003


stream.writeStream.foreachBatch(to_files).start()
writer = stream.writeStream.option("checkpointLocation", "/chk")
writer.foreachBatch(func=to_json).start()


# Not reported: a foreachBatch method of another class.
class Sink:
    def foreachBatch(self, f):
        return f


def not_a_batch(x, i):
    x.coalesce(1).write.parquet("/out/other")


Sink().foreachBatch(not_a_batch)
