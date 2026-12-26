from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


import logging

log = logging.getLogger(__name__)


# The count fills the cache the join reads.
def fills():
    df = spark.table("raw.a").cache()
    n = df.count()
    log.info("rows: %s", n)
    df.join(spark.table("raw.b"), "id").write.mode("append").saveAsTable("o.a")


def only_logged():
    df = spark.table("raw.a")
    n = df.count()  # expect: ACT007
    log.info("rows: %s", n)
    df.write.mode("append").saveAsTable("o.b")
