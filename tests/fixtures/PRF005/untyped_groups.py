from pyspark.sql import Window
from pyspark.sql import functions as F

w = Window.orderBy(F.desc("n"))


# Frames of no known type: a grouping still gives one row per group, not one row.
def ranked(contacts, grouped):
    guests = contacts.groupby("id").agg(F.sum("m").alias("n"))
    a = guests.withColumn("r", F.dense_rank().over(w))  # expect: PRF005[info]
    by = contacts.groupBy("id")
    b = by.agg(F.sum("m").alias("n")).withColumn("r", F.dense_rank().over(w))  # expect: PRF005[info]
    c = contacts.groupBy("id").pivot("k").count().withColumn("r", F.dense_rank().over(w))  # expect: PRF005[info]
    d = grouped.agg(F.sum("m").alias("n")).withColumn("r", F.dense_rank().over(w))  # expect: PRF005[warning]
    e = contacts.groupBy().agg(F.sum("m").alias("n")).withColumn("r", F.dense_rank().over(w))
    return a, b, c, d, e
