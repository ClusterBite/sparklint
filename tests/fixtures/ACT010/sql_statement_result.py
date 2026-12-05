from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# A statement's own result (OPTIMIZE metrics, affected row counts) is computed when
# the statement runs: showing it runs no further job.
display(spark.sql("OPTIMIZE cat.db.t"))
display(spark.sql("INSERT INTO cat.db.t SELECT * FROM cat.db.s"))
spark.sql("VACUUM cat.db.t").show()
metrics = spark.sql("OPTIMIZE cat.db.t ZORDER BY (id)")
display(metrics)
metrics.show()

# A query is a lazy frame: displaying it runs the query.
display(spark.sql("SELECT * FROM cat.db.t"))  # expect: ACT010
spark.sql("SELECT * FROM cat.db.t").show()  # expect: ACT010
