from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# cache() in front of the first action caches the frame `df` itself.
def chained():
    df = spark.table("raw.a").join(spark.table("raw.b"), "id")
    df.cache().count()
    df.write.mode("append").saveAsTable("silver.a")
    df.filter("x > 1").write.mode("append").saveAsTable("silver.b")


def in_a_log_line():
    df = spark.table("raw.a").join(spark.table("raw.b"), "id")
    print(f"rows: {df.persist().count()}")
    df.write.mode("append").saveAsTable("silver.a")
    df.filter("x > 1").write.mode("append").saveAsTable("silver.b")


# It may not run, or what is cached is another frame.
def maybe(log):
    df = spark.table("raw.a").join(spark.table("raw.b"), "id")  # expect: PRF006
    n = df.cache().count() if log else 0
    df.write.mode("append").saveAsTable("silver.a")
    df.filter("x > 1").write.mode("append").saveAsTable("silver.b")


def other_frame():
    df = spark.table("raw.a").join(spark.table("raw.b"), "id")  # expect: PRF006
    df.filter("y > 1").cache().count()
    df.write.mode("append").saveAsTable("silver.a")
    df.filter("x > 1").write.mode("append").saveAsTable("silver.b")
