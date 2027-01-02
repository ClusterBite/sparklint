import sys

from pyspark.sql import SparkSession

# Any other argument leaves the builder as it is.
builder = SparkSession.builder
match sys.argv[1]:
    case "small":
        builder = builder.master("local[1]")
    case "large":
        builder = builder.master("local[*]")
spark = builder.getOrCreate()
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[warning]
