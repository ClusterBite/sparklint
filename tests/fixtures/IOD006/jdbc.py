from pyspark.sql import DataFrame, SparkSession

spark = SparkSession.builder.getOrCreate()
URL = "jdbc:postgresql://db/prod"


def option_dbtable(df: DataFrame, days):
    for d in days:
        df.write.format("jdbc").option("url", URL).option("dbtable", "public.events").mode("append").save()  # expect: IOD006 ~"JDBC table" ~"public.events" help~"one set of connections"


def options_keyword(df: DataFrame, days):
    for d in days:
        df.write.format("jdbc").options(url=URL, dbtable="public.events").mode("append").save()  # expect: IOD006 ~"JDBC table"


def jdbc_terminal(df: DataFrame, days):
    for d in days:
        df.write.mode("append").jdbc(URL, "public.events")  # expect: IOD006 ~"database connections"


def jdbc_keywords(df: DataFrame, days):
    for d in days:
        df.write.jdbc(url=URL, table="public.events", mode="append", properties={})  # expect: IOD006 ~"JDBC table"


def files_keep_files_message(df: DataFrame, days):
    for d in days:
        df.write.format("delta").mode("append").saveAsTable("cat.db.events")  # expect: IOD006 ~"small files" !~"JDBC"


# Not reported: a different table per iteration, an overwrite.
def table_per_item(df: DataFrame, days):
    for d in days:
        df.write.format("jdbc").option("url", URL).option("dbtable", f"events_{d}").mode("append").save()


def overwrite(df: DataFrame, days):
    for d in days:
        df.write.format("jdbc").option("url", URL).option("dbtable", "public.events").mode("overwrite").save()
