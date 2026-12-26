from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[warning]


# Another session, for a check on a laptop.
def try_it():
    return SparkSession.builder.master("local[1]").getOrCreate()
