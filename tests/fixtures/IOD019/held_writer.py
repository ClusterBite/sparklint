from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.files.maxRecordsPerFile", "1000")  # expect: IOD019


# A writer held in a name on an unannotated frame is a write without its own cap:
# it runs under the session cap, so the session finding stays even though the
# other write sets its own.
def save(frame, path):
    w = frame.write.mode("overwrite")
    w.parquet(path)


spark.range(10).write.option("maxRecordsPerFile", 5000000).parquet("/x")
