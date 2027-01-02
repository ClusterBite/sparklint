from pyspark.sql import SparkSession


# In production it returns before the local master: that way runs on a cluster.
def start(env):
    if env == "prod":
        return SparkSession.builder.getOrCreate()
    return SparkSession.builder.master("local[*]").getOrCreate()


spark = start("dev")
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[warning]
