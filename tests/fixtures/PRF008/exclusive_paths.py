from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
a = spark.table("a")
b = spark.table("b")


# One read before a return, one on the rest of the function: one read per path.
def cached_early_return(flag):
    c = a.join(b, "k").cache()  # expect: PRF008
    if flag:
        c.write.saveAsTable("o1")
        c.unpersist()
        return
    c.write.saveAsTable("o2")
    c.unpersist()


# If-expression arms: one read on either path.
def cached_ternary(flag):
    d = a.join(b, "k").cache()  # expect: PRF008
    r = d.count() if flag else d.collect()
    d.unpersist()
    return r


# Trap: the arm does not exit, so the read after it runs too.
def cached_fall_through(flag):
    c = a.join(b, "k").cache()
    if flag:
        c.write.saveAsTable("o1")
    c.write.saveAsTable("o2")
    c.unpersist()


# Trap: two reads before the return.
def cached_two_reads_then_return(flag):
    c = a.join(b, "k").cache()
    if flag:
        c.count()
        c.collect()
        return
    c.write.saveAsTable("o2")
    c.unpersist()
