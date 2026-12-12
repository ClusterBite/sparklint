# Durations are read the way Spark's timeStringAs reads a seconds key.
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.broadcastTimeout", "10min")  # expect: CFG016 ~"10 min" later~"set back"
spark.conf.set("spark.sql.broadcastTimeout", " 2H ")  # expect: CFG016 ~"2 h" later~"set back"
spark.conf.set("spark.sql.broadcastTimeout", "-1")  # expect: CFG016 ~"never times out" later~"set back"
# whole seconds: 300999 ms is 300 s, the default
spark.conf.set("spark.sql.broadcastTimeout", "300999ms")
# not Spark time suffixes: the session would reject them
spark.conf.set("spark.sql.broadcastTimeout", "600secs")
spark.conf.set("spark.sql.broadcastTimeout", "10minutes")
spark.conf.set("spark.sql.broadcastTimeout", "2hours")
# SQL SET keeps string quotes in the value ('1h' is rejected); backquotes are removed
spark.sql("SET spark.sql.broadcastTimeout = '1h'")
spark.sql('SET `spark.sql.broadcastTimeout` = "3600"')
spark.sql("SET spark.sql.broadcastTimeout = `1h`")  # expect: CFG016 ~"1 h" later~"set back"
# floats and booleans are not seconds
spark.conf.set("spark.sql.broadcastTimeout", 600.0)
spark.conf.set("spark.sql.broadcastTimeout", True)
spark.conf.set("spark.sql.broadcastTimeout", "+600")
spark.conf.set("spark.sql.broadcastTimeout", "600 s")
