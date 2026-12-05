from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
sc = spark.sparkContext

# Rows written out in a list: createDataFrame(rows) holds as many rows as the list,
# the same bound as sc.parallelize(rows) (names, spreads followed).
rows = [(1, "a"), (2, "b")]
spark.createDataFrame(rows, "k int, v string").groupBy("k").applyInPandas(f, schema="k int").display()
small = spark.createDataFrame(rows, "k int, v string")
small.groupBy("k").applyInPandas(f, schema="k int").display()
more = [*rows, (3, "c")]
spark.createDataFrame(more).groupBy("k").applyInPandas(f, schema="k int").display()
once = [(1, "a")]
once.append((2, "b"))
sc.parallelize(once).toDF().groupBy("k").applyInPandas(f, schema="k int").display()

# Filled in a loop: no row bound, but still a Python list on the driver. Driver data
# survives `groupBy(..)` and its aggregate like any other conversion: not reported.
filled = []
for i in range(10):
    filled.append((i, "x"))
loaded = sc.parallelize(filled).toDF()
loaded.groupBy("k").applyInPandas(f, schema="k int").display()
frame = spark.createDataFrame(filled)
frame.groupBy("k").applyInPandas(f, schema="k int").display()

# Reported: a table read, grouped the same way.
spark.table("t").groupBy("k").applyInPandas(f, schema="k int").display()  # expect: ACT010
