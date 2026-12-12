from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# Delta compaction target sizes (plain byte counts) below 16 MB.
spark.conf.set("spark.databricks.delta.optimize.maxFileSize", 8388608)  # expect: CFG022 ~"= 8 MB" ~"default 1 GB"
spark.conf.set("spark.databricks.delta.autoCompact.maxFileSize", "4194304")  # expect: CFG022 ~"default 128 MB"
spark.sql("SET spark.databricks.delta.optimize.maxFileSize = 1048576")  # expect: CFG022
SMALL = 2 * 1024 * 1024
spark.conf.set("spark.databricks.delta.optimize.maxFileSize", SMALL)  # expect: CFG022

# Not reported: Delta rejects unit strings for these keys, 16 MB and more, zero.
spark.conf.set("spark.databricks.delta.autoCompact.maxFileSize", "8mb")
spark.conf.set("spark.databricks.delta.autoCompact.maxFileSize", 134217728)
spark.conf.set("spark.databricks.delta.optimize.maxFileSize", 16777216)
spark.conf.set("spark.databricks.delta.optimize.maxFileSize", "0")
