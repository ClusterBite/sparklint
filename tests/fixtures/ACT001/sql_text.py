from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

DDL = "INSERT INTO t SELECT 1"
spark.sql(DDL)  # expect: ACT001
spark.sql("-- refresh the cache\nREFRESH TABLE t")  # expect: ACT001
spark.sql("SELECT 'INSERT' AS kind")

# A DML statement after common table expressions runs at once too.
spark.sql("WITH s AS (SELECT * FROM src) INSERT INTO tgt SELECT * FROM s")  # expect: ACT001 ~"eager-sql"
spark.sql("UNCACHE TABLE t")  # expect: ACT001
spark.sql("REPAIR TABLE t SYNC PARTITIONS")  # expect: ACT001
# A statement's result shown: the statement runs, the display does not.
display(spark.sql("OPTIMIZE t"))  # expect: ACT001 ~"spark.sql"
# Lazy or a session / catalog read: no job at spark.sql(..).
spark.sql("WITH s AS (SELECT 1) SELECT * FROM s")
spark.sql("SET spark.sql.shuffle.partitions = 8")
spark.sql("USE CATALOG main")
spark.sql("EXPLAIN SELECT * FROM t")
