import os
import sys

from pyspark.sql import SparkSession

master = "local[1]" if len(sys.argv) > 1 else os.environ["MASTER"]
spark = SparkSession.builder.master(master).getOrCreate()
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[warning]
