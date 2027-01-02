import sys

from pyspark.sql import SparkSession

match sys.argv[1]:
    case "small":
        builder = SparkSession.builder.master("local[1]")
    case _:
        builder = SparkSession.builder.master("local[*]")
spark = builder.getOrCreate()
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[info]
