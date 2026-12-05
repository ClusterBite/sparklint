from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# Spark core's own config families are read when the application starts; Spark's SQL
# config only owns `spark.sql.*` keys, so on a running session these do nothing.
spark.conf.set("spark.shuffle.compress", "false")  # expect: CFG003 ~"spark.shuffle.compress cannot be changed at runtime"
spark.conf.set("spark.shuffle.file.buffer", "1m")  # expect: CFG003
spark.conf.set("spark.speculation", "true")  # expect: CFG003
spark.conf.set("spark.task.maxFailures", "8")  # expect: CFG003
spark.conf.set("spark.network.timeout", "600s")  # expect: CFG003
spark.conf.set("spark.rpc.message.maxSize", "512")  # expect: CFG003
spark.conf.set("spark.kryoserializer.buffer.max", "512m")  # expect: CFG003
spark.conf.set("spark.kryo.registrationRequired", "true")  # expect: CFG003
spark.conf.set("spark.python.worker.reuse", "false")  # expect: CFG003
spark.conf.set("spark.ui.showConsoleProgress", "false")  # expect: CFG003
spark.conf.set("spark.eventLog.enabled", "true")  # expect: CFG003
spark.conf.set("spark.locality.wait", "0s")  # expect: CFG003
spark.conf.set("spark.io.compression.codec", "zstd")  # expect: CFG003
spark.conf.set("spark.broadcast.blockSize", "8m")  # expect: CFG003
spark.conf.set("spark.files.maxPartitionBytes", "256m")  # expect: CFG003 ~"spark.files.maxPartitionBytes"
spark.conf.set("spark.executorEnv.TZ", "UTC")  # expect: CFG003
spark.conf.set("spark.scheduler.mode", "FAIR")  # expect: CFG003
spark.sql("SET spark.sql.shuffle.partitions=64")
spark.sql("SET spark.shuffle.compress=false")  # expect: CFG003

# Session (SQL) settings and other keys that a running session reads.
spark.conf.set("spark.sql.files.maxPartitionBytes", "256m")
spark.conf.set("spark.sql.shuffle.partitions", "64")
spark.conf.set("spark.sql.broadcastTimeout", "600")
spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
spark.conf.set("spark.hadoop.fs.s3a.connection.maximum", "200")
spark.conf.set("fs.azure.account.auth.type", "OAuth")
spark.conf.set("spark.databricks.io.cache.enabled", "true")
spark.conf.set("spark.databricks.delta.optimizeWrite.enabled", "true")
spark.conf.set("spark.scheduler.pool", "etl")
spark.conf.set("spark.storage.synapse.linkedServiceName", "ls_adls")  # read by Synapse at runtime
spark.conf.set("spark.shuffles", "x")
spark.conf.get("spark.shuffle.compress")

# Job code: the builder creates the session, so launch settings apply.
s2 = SparkSession.builder.config("spark.shuffle.compress", "true").getOrCreate()
