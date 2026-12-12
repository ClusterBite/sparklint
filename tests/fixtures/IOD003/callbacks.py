from pyspark import pipelines as dp
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
stream = spark.readStream.table("raw.events")
events = spark.read.table("raw.events")


# Every function Spark calls back gets what Spark passes it: a lambda passed to
# foreachBatch, a name bound to one, a pipeline foreach_batch_sink handler and the
# function a DataFrame.transform runs.
stream.writeStream.foreachBatch(
    lambda b, i: b.coalesce(1).write.mode("append").parquet("/out/a")  # expect: IOD003
).start()

to_json = lambda b, i: b.repartition(1).write.mode("append").json("/out/b")  # expect: IOD003
stream.writeStream.foreachBatch(to_json).start()


@dp.foreach_batch_sink(name="files")
def files(batch, batch_id):
    batch.coalesce(1).write.mode("append").parquet("/out/c")  # expect: IOD003


def one_file(frame):
    frame.coalesce(1).write.parquet("/out/e")  # expect: IOD003
    return frame


events.transform(one_file)


# Not reported: an RDD element is not a DataFrame, nor is a lambda's parameter
# passed to a non-Spark map.
events.rdd.map(lambda r: r.coalesce(1).write.parquet("/out/f"))
list(map(lambda x: x.coalesce(1).write.parquet("/out/g"), [1]))
# Not read yet: a step inside the transform function is not a step of the outer write.
events.transform(lambda d: d.coalesce(1)).write.parquet("/out/d")
