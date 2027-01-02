from pyspark.sql import SparkSession


# The builder is started without a master first.
def start(env):
    builder = SparkSession.builder.appName("a")
    if env == "prod":
        return builder.getOrCreate()
    builder = builder.master("local[*]")
    return builder.getOrCreate()


spark = start("dev")
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[warning]
