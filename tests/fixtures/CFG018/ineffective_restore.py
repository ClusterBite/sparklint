from pyspark.sql import SparkSession

# Set at launch (takes effect). The later runtime writes of the launch-time key do
# nothing, so they set nothing back: the finding stays a warning.
spark = SparkSession.builder.config("spark.shuffle.compress", "false").getOrCreate()  # expect: CFG018[warning] !~"Set back"
spark.conf.set("spark.shuffle.compress", "true")
spark.conf.unset("spark.shuffle.compress")

# A session key set back by an effective write is scoped (info).
spark.conf.set("spark.sql.inMemoryColumnarStorage.compressed", "false")  # expect: CFG018[info] ~"Set back"
spark.conf.set("spark.sql.inMemoryColumnarStorage.compressed", "true")
