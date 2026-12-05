from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
events = spark.readStream.table("events")
FMT = "memory"

# The sink format given to start(), positional or keyword, is a debug sink too.
events.writeStream.start(format="console")  # expect: ACT010 ~'events.writeStream.start(format="console") is a debug sink'
events.writeStream.start(None, "memory", queryName="m")  # expect: ACT010 ~"kept in driver memory"
events.writeStream.queryName("m").start(format=FMT)  # expect: ACT010
events.writeStream.format("console").start()  # expect: ACT010

# Durable and benchmark sinks are not reported.
events.writeStream.option("checkpointLocation", "/c").start("/out", format="delta")
events.writeStream.start(format="noop")
events.writeStream.option("checkpointLocation", "/c").start("/out")


def run(fmt):
    # A format the code cannot see is not reported.
    events.writeStream.start(format=fmt)
