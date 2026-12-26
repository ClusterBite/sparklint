from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")
few = df.limit(10)
w = Window.orderBy("ts")


# Every use of the name is over a few rows.
def few_rows():
    rn = F.row_number().over(w)
    few.withColumn("n", rn).show()
    df.agg(F.max("ts").alias("ts")).select("ts", rn.alias("n")).show()


def through_names():
    rn = F.row_number().over(w)
    shifted = (rn - 1).alias("n")
    few.select("id", F.coalesce(shifted, F.lit(0))).show()


def in_a_list():
    cols = ["id", F.row_number().over(w).alias("n")]
    few.select(*cols).show()


def sql_text():
    rn = F.expr("row_number() OVER (ORDER BY ts)")
    few.withColumn("n", rn).show()


# One use over every row is enough.
def also_all_rows():
    rn = F.row_number().over(w)  # expect: PRF005[warning]
    few.withColumn("n", rn).show()
    df.withColumn("n", rn).show()


def sql_also_all_rows():
    rn = F.expr("row_number() OVER (ORDER BY ts)")  # expect: PRF005[warning]
    few.withColumn("n", rn).show()
    df.withColumn("n", rn).show()


# Few rows here, one row per group there.
def groups():
    r = F.rank().over(Window.orderBy("k"))  # expect: PRF005[info] ~"over a grouped result"
    df.groupBy("k").count().withColumn("r", r).show()
    few.withColumn("r", r).show()


# A use that is no frame step: the rows are not known.
def returned():
    rn = F.row_number().over(w)  # expect: PRF005[warning]
    few.withColumn("n", rn).show()
    return rn


def handed_on(save):
    rn = F.row_number().over(w)  # expect: PRF005[warning]
    few.withColumn("n", rn).show()
    save(rn)


def collected(exprs):
    rn = F.row_number().over(w)  # expect: PRF005[warning]
    few.withColumn("n", rn).show()
    exprs.append(rn)


def grown_list():
    cols = ["id", F.row_number().over(w).alias("n")]  # expect: PRF005[warning]
    cols.append("ts")
    few.select(*cols).show()


class Columns:
    rn = F.row_number().over(w)  # expect: PRF005[warning]
    few.withColumn("n", rn).show()


# Hand-made rows may stand in for real data: said, not warned about.
def hand_made():
    rn = F.row_number().over(w)  # expect: PRF005[info]
    spark.createDataFrame([(1, 2)], ["id", "ts"]).withColumn("n", rn).show()


# The window sits in a step of another frame.
def other_frame():
    few.withColumn("n", F.lit(df.select(F.max("x").over(w)).first()[0])).show()  # expect: PRF005[warning]
    few.selectExpr("(SELECT max(r) FROM (SELECT rank() OVER (ORDER BY ts) AS r FROM events)) AS m").show()  # expect: PRF005[warning]
