import sys

from awsglue.context import GlueContext
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext

# AWS Glue: the library runs nowhere else, and its context is made from a SparkContext.
args = getResolvedOptions(sys.argv, ["JOB_NAME"])
sc = SparkContext()
glue = GlueContext(sc)
spark = glue.spark_session
spark.sparkContext.setLogLevel("WARN")
