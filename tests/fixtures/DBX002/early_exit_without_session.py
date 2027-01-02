from pyspark.sql import SparkSession


# The way that leaves early starts no session: every session is local.
def start(names):
    if not names:
        return None
    return SparkSession.builder.master("local[*]").getOrCreate()


spark = start(["a"])
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[info]
