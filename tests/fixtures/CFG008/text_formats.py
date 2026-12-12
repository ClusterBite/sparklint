from pyspark import SparkConf
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# Text-format readers apply pushed filters while parsing: switching that off is info.
spark.conf.set("spark.sql.csv.filterPushdown.enabled", "false")  # expect: CFG008[info] ~"CSV reads stop applying filters" later~"set back"
spark.conf.set("spark.sql.json.filterPushdown.enabled", False)  # expect: CFG008[info] ~"JSON reads" later~"set back"
spark.sql("SET spark.sql.avro.filterPushdown.enabled=false")  # expect: CFG008[info] ~"Avro reads"
conf = SparkConf().set("spark.sql.csv.filterPushdown.enabled", "FALSE")  # expect: CFG008[info] later~"set back"

# Traps: the defaults, other keys of the same families, unknown values.
spark.conf.set("spark.sql.csv.filterPushdown.enabled", "true")
spark.conf.set("spark.sql.json.filterPushdown.enabled", True)
spark.conf.set("spark.sql.parquet.filterPushdown.date", "true")
spark.conf.set("spark.sql.csv.parser.columnPruning.enabled", "false")
spark.conf.get("spark.sql.avro.filterPushdown.enabled", "false")
spark.read.format("csv").option("pushDownPredicate", "false").load("/x")
