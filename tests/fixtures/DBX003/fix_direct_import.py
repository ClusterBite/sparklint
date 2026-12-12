from pyspark.sql import SparkSession
from pyspark.sql.functions import col, input_file_name, input_file_block_start as block_start

spark = SparkSession.builder.getOrCreate()

df = spark.read.json("/landing")
a = df.withColumn("src", input_file_name())  # expect: DBX003
b = df.withColumn("start", block_start())  # expect: DBX003


def shadowed(df, col):
    # `col` is a parameter here: no name for the column function reaches
    return df.withColumn("src", input_file_name())  # expect: DBX003
