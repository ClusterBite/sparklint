import os

from pyspark import SparkConf
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
CODEGEN = "spark.sql.codegen.wholeStage"
FLAG = False

# Not reported: values Spark rejects for a boolean, non-constant values, reads,
# the nested-column reader keys.
spark.conf.set(CODEGEN, "0")
spark.conf.set(CODEGEN, "no")
spark.conf.set(CODEGEN, os.getenv("CODEGEN", "false"))
spark.sql("SET spark.sql.parquet.enableVectorizedReader")
spark.conf.set("spark.sql.parquet.enableNestedColumnVectorizedReader", "false")
spark.conf.set("spark.sql.orc.enableNestedColumnVectorizedReader", "false")
# SQL SET keeps string quotes in the value: Spark rejects 'false' as a boolean.
spark.sql("set `spark.sql.orc.enableVectorizedReader` = 'false'")

# Reported (no later write sets the key back, so warnings).
spark.conf.set(key=CODEGEN, value=" false ")  # expect: CFG014[warning] ~"wholeStage=false turns off whole-stage" help~"Photon"
spark.sql("set `spark.sql.orc.enableVectorizedReader` = `false`")  # expect: CFG014[warning] ~"every ORC scan"
SparkConf().setAll([("spark.sql.parquet.enableVectorizedReader", "False")])  # expect: CFG014[warning] ~"every Parquet/Delta scan"
SparkConf().setIfMissing(f"spark.sql.{'codegen'}.wholeStage", str(False))  # expect: CFG014[warning]
spark.conf.set("spark.sql.orc.enableVectorizedReader", FLAG)  # expect: CFG014[warning]

