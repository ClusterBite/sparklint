# SQL SET keeps string quotes in the value: Spark rejects 'true' for a boolean
# setting, so the statement fails and sets nothing back.
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

spark.conf.set("spark.sql.codegen.wholeStage", "false")  # expect: CFG014[warning] !~"Set back"
spark.sql("SET spark.sql.codegen.wholeStage = 'true'")
spark.sql("SET spark.sql.codegen.wholeStage = 'false'")

# A backquoted value is unquoted, so this one does set the key back.
spark.conf.set("spark.sql.parquet.enableVectorizedReader", "false")  # expect: CFG014[info] later~"Set back"
spark.sql("SET spark.sql.parquet.enableVectorizedReader = `true`")
