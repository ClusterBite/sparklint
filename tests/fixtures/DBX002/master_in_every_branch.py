import sys

from pyspark.sql import SparkSession

if __name__ == "__main__":
    if "--small" in sys.argv:
        spark = SparkSession.builder.master("local[1]").getOrCreate()
    else:
        spark = SparkSession.builder.master("local[*]").getOrCreate()
    spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[info]
