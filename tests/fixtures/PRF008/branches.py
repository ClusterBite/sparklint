from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# One read in each exclusive arm: one read on any path.
def by_flag(flag):
    c = spark.table("t").cache()  # expect: PRF008
    if flag:
        c.count()
    else:
        c.collect()


def by_mode(mode):
    c = spark.table("t").cache()  # expect: PRF008
    match mode:
        case "count":
            c.count()
        case _:
            c.write.saveAsTable("x")


# Trap: an arm without `else`, then a read after the `if`: two reads on one path.
def arm_then_read(flag):
    c = spark.table("t").cache()
    if flag:
        c.count()
    c.collect()


# Trap: reads in both nested arms plus one outside: two on every path.
def nested(a, b):
    c = spark.table("t").cache()
    if a:
        if b:
            c.count()
        else:
            c.show()
    c.write.saveAsTable("x")


# Trap: a fallback write in the handler reads the cache again.
def fallback():
    c = spark.table("t").cache()
    try:
        c.write.saveAsTable("x")
    except Exception:
        c.write.saveAsTable("y")


# Trap: the walrus expression is itself a read.
def walrus():
    if (c := spark.table("t").cache()).count() > 0:
        c.write.saveAsTable("x")


def walrus_only():
    if (c := spark.table("t").cache()).count() > 0:  # expect: PRF008
        print(c.columns)
