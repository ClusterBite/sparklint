from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


# A table's row count comes from its files' metadata.
def table():
    df = spark.table("raw.a")
    print(df.count())  # expect: ACT007[info] ~"file metadata"
    n = spark.read.format("delta").load("/in/a").withColumn("x", F.lit(1)).count()  # expect: ACT007[info]
    print(f"{n} rows")
    df.write.mode("append").saveAsTable("o.a")


# A filter, a text format, rows made per row, or a frame from elsewhere: rows are read.
def rows(other):
    print(spark.table("raw.a").filter("x > 1").count())  # expect: ACT007[warning]
    print(spark.read.csv("/in/a.csv").count())  # expect: ACT007[warning]
    print(spark.table("raw.a").select(F.explode("xs")).count())  # expect: ACT007[warning]
    print(spark.table("raw.a").distinct().count())  # expect: ACT007[warning]
    print(spark.sql("SELECT * FROM raw.a WHERE x > 1").count())  # expect: ACT007[warning]
    big_df = spark.table("raw.a") if other else spark.table("raw.b").dropDuplicates()
    print(big_df.count())  # expect: ACT007[warning]


# A view the file registers is no table: the join runs.
def view():
    spark.table("raw.a").join(spark.table("raw.b"), "k").createOrReplaceTempView("joined")
    print(spark.table("joined").count())  # expect: ACT007[warning]
    print(spark.read.table("joined").count())  # expect: ACT007[warning]
