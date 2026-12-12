from pyspark import SparkConf
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
KEY = "spark.databricks.io.cache.enabled"
flag = "false" if spark.conf.get("x", None) else "true"

# Not reported: values that are not a constant false, other disk-cache keys, unset.
spark.conf.set("spark.databricks.io.cache.enabled", flag)
spark.conf.set("spark.databricks.io.cache.enabled", 0)
spark.conf.set("spark.databricks.io.cache.maxDiskUsage", "0")
spark.conf.unset("spark.databricks.io.cache.enabled")
# Spark's SET takes everything after `=` as the value ("false; SELECT 1").
spark.sql("SET spark.databricks.io.cache.enabled = false; SELECT 1")

# Reported: every write form of the shared config-write matcher.
spark.conf.set(key="spark.databricks.io.cache.enabled", value="false")  # expect: CFG010[info]
spark.conf.set("spark.databricks.io.cache.enabled", str(False))  # expect: CFG010[info]
spark.conf.set(f"{KEY}", "false")  # expect: CFG010[info]
# SQL text built from a constant reads like the literal.
spark.sql(f"SET {KEY} = false")  # expect: CFG010[info]
spark.sql("SET %s = false" % KEY)  # expect: CFG010[info]
spark.sql("SET `spark.databricks.io.cache.enabled`=false;")  # expect: CFG010[info]
spark.sql("set spark.databricks.io.cache.enabled = `false`")  # expect: CFG010[info]
# SQL SET keeps string quotes in the value, which a boolean setting rejects.
spark.sql("set spark.databricks.io.cache.enabled = 'false'")
conf = SparkConf().setAll([("spark.databricks.io.cache.enabled", "false")])  # expect: CFG010[info]
conf2 = SparkConf().setIfMissing("spark.databricks.io.cache.enabled", "false")  # expect: CFG010[info]
session = SparkSession.builder.config(
    conf=SparkConf().set("spark.databricks.io.cache.enabled", "false")  # expect: CFG010[info]
).getOrCreate()

SETTINGS = {"spark.databricks.io.cache.enabled": "false", "spark.sql.shuffle.partitions": "8"}
for k, v in SETTINGS.items():
    spark.conf.set(k, v)  # expect: CFG010[info]
