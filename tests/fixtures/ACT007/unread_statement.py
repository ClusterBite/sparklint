from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


def run_all(statements):
    # What the text says is not known: the statement may be the work.
    for text in statements:
        spark.sql(text).collect()  # expect: ACT007[info]


def run_one(query):
    df = spark.sql(query)
    df.collect()  # expect: ACT007[info]


spark.sql("CALL system.compute_table_stats('t')").collect()
spark.sql("SELECT * FROM big").collect()  # expect: ACT007[warning]
spark.table("big").collect()  # expect: ACT007[warning]


def run_text(query):
    spark.sql(f"{query}").collect()  # expect: ACT007[info]
