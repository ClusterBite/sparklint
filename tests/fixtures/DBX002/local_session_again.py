from pyspark.sql import SparkSession

spark = SparkSession.builder.master("local[*]").getOrCreate()


# Returns the session that is running: the local one.
def export():
    again = SparkSession.builder.getOrCreate()
    again.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[info]
