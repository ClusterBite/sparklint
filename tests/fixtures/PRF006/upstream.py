from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


def expensive_on_one_path(flag):
    # The join is on one of the two bindings `base` holds: the lineage can be expensive.
    if flag:
        base = spark.table("a").join(spark.table("b"), "k")
    else:
        base = spark.table("a")
    out = base.filter(F.col("x") > 0)  # expect: PRF006
    out.write.saveAsTable("o1")
    out.write.saveAsTable("o2")


def through_names():
    # Followed through the names it is built from (one shared name budget).
    raw = spark.table("events").groupBy("k").count()
    step1 = raw
    step2 = step1.filter(F.col("count") > 1)
    final = step2.select("k")  # expect: PRF006
    final.write.saveAsTable("p1")
    print(final.count())


def window_in_arguments():
    # A window in a step's arguments is an expensive step too.
    ranked = spark.table("t").withColumn("r", F.rank().over(Window.partitionBy("k").orderBy("ts")))  # expect: PRF006
    ranked.write.saveAsTable("q1")
    ranked.write.saveAsTable("q2")


def cheap_on_every_path(flag):
    if flag:
        base = spark.table("a").filter("x > 0")
    else:
        base = spark.table("a").select("x")
    out = base.withColumn("y", F.lit(1))
    out.write.saveAsTable("r1")
    out.write.saveAsTable("r2")
