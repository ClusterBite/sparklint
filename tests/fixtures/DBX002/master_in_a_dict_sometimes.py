import os

from pyspark.sql import SparkSession

# The dict has a master on a laptop only.
settings = {"spark.ui.enabled": "false"}
if os.environ.get("LAPTOP"):
    settings["spark.master"] = "local[*]"
spark = SparkSession.builder.config(map=settings).getOrCreate()
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[warning]
