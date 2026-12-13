# spark-version = "4.0" (sparklint.toml): the option is on by default, so setting it
# changes nothing and PDS005 stays quiet.
import pyspark.pandas as ps
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

ps.set_option("compute.ops_on_diff_frames", True)
with ps.option_context("compute.ops_on_diff_frames", True):
    pass
ps.options.compute.ops_on_diff_frames = True
spark.conf.set("pandas_on_Spark.compute.ops_on_diff_frames", "true")
spark.sql("SET pandas_on_Spark.compute.ops_on_diff_frames = true")
