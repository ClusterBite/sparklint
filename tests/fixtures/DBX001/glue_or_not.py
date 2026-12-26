try:
    from awsglue.context import GlueContext
except ImportError:
    GlueContext = None
from pyspark.sql import SparkSession

# Runs without Glue too.
spark = SparkSession.builder.getOrCreate()
rows = spark.sparkContext.parallelize([1, 2])  # expect: DBX001[warning]
