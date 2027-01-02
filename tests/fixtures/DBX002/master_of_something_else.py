from jobs import run, trainer
from pyspark.sql import SparkSession

# Neither call sets the master of the Spark session.
trainer.set("spark.master", "local")
run(master="local[1]")
spark = SparkSession.builder.getOrCreate()
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[warning]
