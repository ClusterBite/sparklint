# The Spark 3.0 name and the current name are one setting: a later write of the
# current name sets the old one back (info).
spark.conf.set("spark.sql.adaptive.shuffle.targetPostShuffleInputSize", "4g")  # expect: CFG012[info] later~"set back"
spark.table("events").groupBy("k").count().write.mode("overwrite").saveAsTable("agg")
spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", "64m")
