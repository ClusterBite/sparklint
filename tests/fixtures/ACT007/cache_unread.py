from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# Nothing reads the cache after the count: a full job for the log line.
def unread():
    df = spark.table("raw.a").filter("x > 1")
    print(df.cache().count())  # expect: ACT007[warning]


def unread_held():
    df = spark.table("raw.a").filter("x > 1")
    n = df.cache().count()  # expect: ACT007[warning]
    print(n)


def no_name():
    print(spark.table("raw.a").filter("x > 1").cache().count())  # expect: ACT007[warning]


def read_later():
    df = spark.table("raw.a").filter("x > 1")
    print(df.cache().count())
    df.write.mode("append").saveAsTable("o.a")


# The caller may read it.
def of_caller(df):
    print(df.cache().count())


# The SQL below reads the cache through the view.
def behind_a_view():
    df = spark.table("raw.a").filter("x > 1")
    df.createOrReplaceTempView("a_view")
    print(df.cache().count())
    spark.sql("SELECT k, count(*) FROM a_view GROUP BY k").write.saveAsTable("o.b")
