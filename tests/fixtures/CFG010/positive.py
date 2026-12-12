from pyspark import SparkConf
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

spark.conf.set("spark.databricks.io.cache.enabled", "false")  # expect: CFG010 later~"set back"
spark.conf.set("spark.databricks.io.cache.enabled", False)  # expect: CFG010 later~"set back"
spark.conf.set("SPARK.DATABRICKS.IO.CACHE.ENABLED", "FALSE")  # expect: CFG010 later~"set back"
spark.sql("SET spark.databricks.io.cache.enabled = false")  # expect: CFG010 later~"set back"

KEY = "spark.databricks.io.cache.enabled"
spark.conf.set(KEY, "false")  # expect: CFG010 later~"set back"

session = (
    SparkSession.builder.appName("job")
    .config("spark.databricks.io.cache.enabled", "false")  # expect: CFG010 later~"set back"
    .getOrCreate()
)
session2 = SparkSession.builder.config(map={"spark.databricks.io.cache.enabled": False}).getOrCreate()  # expect: CFG010 later~"set back"
conf = SparkConf().set("spark.databricks.io.cache.enabled", "false")  # expect: CFG010 later~"set back"


def cold_read(spark: SparkSession, path):
    spark.conf.set("spark.databricks.io.cache.enabled", "false")  # expect: CFG010 later~"set back"
    df = spark.read.parquet(path)
    df.count()
    spark.conf.set("spark.databricks.io.cache.enabled", "true")
