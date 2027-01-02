from pyspark import SparkConf
from pyspark.sql import SparkSession

# Only for a run that is given no master: `spark-submit --master yarn` is meant too.
conf = SparkConf().setIfMissing("spark.master", "local[2]")
spark = SparkSession.builder.config(conf=conf).getOrCreate()
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[warning]
