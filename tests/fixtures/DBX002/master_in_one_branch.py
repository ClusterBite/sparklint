import sys

from pyspark.sql import SparkSession

# Local on a laptop only: the other way it runs on a cluster.
builder = SparkSession.builder.appName("a")
if "--dev" in sys.argv:
    builder = builder.master("local[*]")
spark = builder.getOrCreate()
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[warning]
