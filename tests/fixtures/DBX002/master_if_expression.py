import sys

from pyspark.sql import SparkSession

b = SparkSession.builder
b = b.master("local[*]") if "--dev" in sys.argv else b
spark = b.getOrCreate()
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[warning]
