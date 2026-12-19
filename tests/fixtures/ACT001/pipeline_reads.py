import dlt
from pyspark import pipelines as dp
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# A pipeline read is a DataFrame like `spark.read.table(..)`: actions on it run a job
# every time the pipeline evaluates the dataset function.
@dlt.table
def summary():
    ev = dlt.read("events")
    n = ev.count()  # expect: ACT001 ~"ev.count()"
    first = dp.read("dims").first()  # expect: ACT001
    return ev.limit(n).union(first)


# A streaming read is a DataFrame like `spark.readStream.table(..)`: Spark rejects a
# batch action on it (it runs only through writeStream), so no job is reported.
@dp.table
def live_events():
    ev = dp.read_stream("events")
    ev.count()
    legacy = dlt.readStream("events")
    legacy.collect()
    legacy.show()
    return ev


stream = spark.readStream.table("events")
stream.count()
stream.filter("a > 1").toPandas()
# A Databricks display of a streaming frame is a real (streaming) display.
display(stream)  # expect: ACT001
# A micro-batch inside foreachBatch is a batch frame.
def handle(b, i):
    return b.count()  # expect: ACT001 ~"b.count()"


stream.writeStream.foreachBatch(handle).start()  # expect: ACT001 ~"stream-start"


# Not a pipeline module.
def not_pipeline(reader):
    t = reader.read("events")
    return t.count()
