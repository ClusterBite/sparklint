from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# What a statement that is no query answers: nothing, or a few counts.
def run(table: str, query: str):
    spark.sql(f"REFRESH TABLE {table}").collect()
    spark.sql(f"USE SCHEMA {table}").collect()
    counts = spark.sql(f"INSERT INTO {table} SELECT * FROM staged").collect()
    spark.sql("CREATE TABLE copy AS SELECT * FROM staged").collect()
    rows = spark.sql(f"SELECT * FROM {table}").collect()  # expect: ACT002[warning]
    spark.sql(query).collect()  # a statement or a query: ACT007 mentions it
    return counts, rows
