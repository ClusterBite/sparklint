# Boolean values are read the way Spark reads them: `s.trim.toBoolean`.
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.adaptive.enabled", "false")  # expect: CFG001 ~"Adaptive Query Execution disabled"
spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", " false")  # expect: CFG001 ~"coalescing"
spark.conf.set("spark.sql.adaptive.skewJoin.enabled", False)  # expect: CFG001
spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "FALSE\n")  # expect: CFG001
# not booleans to Spark: the session would reject them, nothing to report
spark.conf.set("spark.sql.adaptive.enabled", "0")
spark.conf.set("spark.sql.adaptive.enabled", "no")
spark.conf.set("spark.sql.adaptive.enabled", "f alse")
