from pyspark.sql import SparkSession

# Removed at launch; the runtime repeat of the same value does nothing and is no
# "set back later".
spark = SparkSession.builder.config("spark.driver.maxResultSize", "0").getOrCreate()  # expect: CFG017[warning] !~"Set back"
spark.conf.set("spark.driver.maxResultSize", "0")
spark.conf.set("spark.driver.maxResultSize", "1g")
