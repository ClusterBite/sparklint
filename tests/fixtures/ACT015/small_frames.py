import pyspark.sql.functions as F
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
events = spark.read.table("events")

# Exact quantiles over the whole table: reported.
a = events.approxQuantile("latency", [0.5], 0)  # expect: ACT015
b = events.select("latency").stat.approxQuantile("latency", [0.9], 0.0)  # expect: ACT015
c = events.filter(F.col("ok")).approxQuantile("latency", [0.5], 0)  # expect: ACT015

# Frames that fit the driver: an exact pass over them is cheap, not reported.
lookup = spark.createDataFrame([(1,), (5,), (9,)], ["latency"])
d = lookup.approxQuantile("latency", [0.5], 0)
e = lookup.stat.approxQuantile("latency", [0.5], 0.0)
f = events.limit(1000).approxQuantile("latency", [0.5], 0)
g = spark.range(100).approxQuantile("id", [0.5], 0)
h = events.agg(F.max("latency").alias("m")).approxQuantile("m", [0.5], 0)


# The stat handle held in a name is read through it.
held_small = lookup.stat
q_held_small = held_small.approxQuantile("latency", [0.5], 0.0)
held_big = events.stat
q_held_big = held_big.approxQuantile("latency", [0.5], 0.0)  # expect: ACT015
