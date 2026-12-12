# Sizes are read the way Spark's byteFromString reads them.
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
# a fraction is an error in Spark: not read (written before the 1t below, which it
# would otherwise set back: Databricks keys still count as a write)
spark.conf.set("spark.databricks.adaptive.autoBroadcastJoinThreshold", "1.5g")
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "2g")  # expect: CFG007
spark.conf.set("spark.sql.adaptive.autoBroadcastJoinThreshold", "1t")  # expect: CFG007[error]
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "4GiB")  # expect: CFG007
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "2048mi")  # expect: CFG007
# errors in Spark (fraction, inner space, unknown suffix, beyond Long): not read
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "2 g")
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "2gbs")
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "9223372036854775808")
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "8192p")
