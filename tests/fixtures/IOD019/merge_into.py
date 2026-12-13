from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.files.maxRecordsPerFile", "1000")  # expect: IOD019
src = spark.table("updates")

# Spark 4 `mergeInto(..).merge()` writes the target's files under the session cap.
src.mergeInto("target", F.expr("t.id = s.id")).whenMatched().updateAll().merge()
src.write.option("maxRecordsPerFile", 5000000).parquet("/x")
