from pyspark.sql import SparkSession

# Set at launch (takes effect). The later runtime writes of the launch-time key do
# nothing, so they set nothing back: the finding stays a warning.
spark = SparkSession.builder.config("spark.shuffle.compress", "false").getOrCreate()  # expect: CFG018[warning] !~"Set back"
spark.conf.set("spark.shuffle.compress", "true")
spark.conf.unset("spark.shuffle.compress")

# A session key set back by an effective write is scoped (info).
spark.conf.set("spark.sql.inMemoryColumnarStorage.compressed", "false")  # expect: CFG018[info] later~"Set back"
spark.conf.set("spark.sql.inMemoryColumnarStorage.compressed", "true")

# SQL RESET drops the session's value like conf.unset: the earlier write is scoped.
spark.sql("SET spark.sql.inMemoryColumnarStorage.compressed = false")  # expect: CFG018[info] later~"Set back"
spark.sql("RESET spark.sql.inMemoryColumnarStorage.compressed")

# RESET of a launch-time key on the running session does nothing either.
s2 = SparkSession.builder.config("spark.broadcast.compress", "false").getOrCreate()  # expect: CFG018[warning] !~"Set back"
spark.sql("RESET spark.broadcast.compress")
