from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


def glue_session():
    from awsglue.context import GlueContext

    return GlueContext(None).spark_session


df = spark.read.table("t")
print(df.rdd.getNumPartitions())  # expect: DBX002[warning]
