from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# The statement is the work, its result is not a job of its own.
def run(table: str, query: str):
    spark.sql(f"REFRESH TABLE {table}").collect()
    spark.sql(f"USE SCHEMA {table}").collect()
    spark.sql(f"INSERT INTO {table} SELECT * FROM staged").collect()
    spark.sql(f"SELECT * FROM {table}").collect()  # expect: ACT007
