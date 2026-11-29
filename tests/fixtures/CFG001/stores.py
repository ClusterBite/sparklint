from pyspark import SparkConf
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# Settings added to the dict / list after its literal are applied too.
SETTINGS = {"spark.sql.shuffle.partitions": "64"}
SETTINGS["spark.sql.adaptive.enabled"] = "false"
for key, value in SETTINGS.items():
    spark.conf.set(key, value)  # expect: CFG001 ~"spark.sql.adaptive.enabled=false"

PAIRS = []
PAIRS.append(("spark.sql.adaptive.coalescePartitions.enabled", "false"))
for k, v in PAIRS:
    spark.conf.set(k, v)  # expect: CFG001 ~"coalescing"

conf = SparkConf()
EXTRA = [("spark.sql.shuffle.partitions", "8")]
EXTRA.extend([("spark.sql.adaptive.enabled", "false")])
conf.setAll(EXTRA)  # expect: CFG001

# An append to an earlier list of the same name is not applied.
LATER = []
LATER.append(("spark.sql.adaptive.enabled", "false"))
LATER = [("spark.sql.shuffle.partitions", "8")]
for k, v in LATER:
    spark.conf.set(k, v)
