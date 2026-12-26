from pyspark.sql import SparkSession

# A cluster, or a master chosen elsewhere, is not a local one.
spark = SparkSession.builder.master("yarn").getOrCreate()
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[warning]
