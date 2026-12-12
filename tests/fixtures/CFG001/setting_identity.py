# A bare RESET puts every runtime setting back (it also sets back any write above it,
# so this case comes first).
spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "false")  # expect: CFG001[info] later~"set back"
spark.table("events").groupBy("k").count().collect()
spark.sql("RESET")

# One setting, any spelling: a later write under the Databricks spelling sets the
# Spark key back (info).
spark.conf.set("spark.sql.adaptive.enabled", "false")  # expect: CFG001[info] later~"set back"
spark.table("events").groupBy("k").count().collect()
spark.conf.set("spark.databricks.optimizer.adaptive.enabled", "true")

# A value Spark refuses (not a boolean: spark.conf.set raises) sets nothing back.
spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", "false")  # expect: CFG001[warning] !~"Set back"
spark.table("events").groupBy("k").count().collect()
spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", "nope")
