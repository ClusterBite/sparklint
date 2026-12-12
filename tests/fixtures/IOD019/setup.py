from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# A shared setup notebook: no write here, the cap applies to the writes of the
# notebooks that run it.
spark.conf.set("spark.sql.files.maxRecordsPerFile", "5000")  # expect: IOD019
