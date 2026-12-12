from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
KEY = "spark.sql.streaming.schemaInference"

# Read before the session flag is set: the flag set further down does not help it.
a = spark.readStream.json("/a")  # expect: IOD001[error] ~"fails at runtime"

# Set to true before the read: the query starts, the schema is fixed at start.
spark.conf.set(KEY, "true")
b = spark.readStream.json("/b")  # expect: IOD001[warning] ~"infers its schema"

# An explicit false is not "set": the read fails at runtime.
spark.conf.set(KEY, "False ")
c = spark.readStream.json("/c")  # expect: IOD001[error] ~"fails at runtime"

# Set, then unset: Spark's default (off) is back.
spark.sql("SET spark.sql.streaming.schemaInference = true")
d = spark.readStream.json("/d")  # expect: IOD001[warning] ~"infers its schema"
spark.conf.unset(KEY)
e = spark.readStream.json("/e")  # expect: IOD001[error] ~"fails at runtime"

# A quoted SQL SET value keeps its quotes: Spark rejects 'true' for the boolean flag,
# so the statement fails and the flag stays off.
spark.sql("SET spark.sql.streaming.schemaInference = 'true'")
g = spark.readStream.json("/g")  # expect: IOD001[error] ~"fails at runtime"
