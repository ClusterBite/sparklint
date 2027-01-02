from pyspark.sql import SparkSession

SETTINGS = {"spark.master": "local[*]", "spark.ui.enabled": "false"}
spark = SparkSession.builder.config(map=SETTINGS).getOrCreate()
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[info]
