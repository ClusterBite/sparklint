from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
a = spark.table("a")
b = spark.table("b")


# A cached frame read once as a join side: the write ending the chain is the one read.
def join_side():
    small = b.groupBy("k").count().cache()  # expect: PRF008 ~"consumed only once"
    a.join(small, "k").write.saveAsTable("o")
    small.unpersist()


def broadcast_side():
    s = b.groupBy("k").count().cache()  # expect: PRF008 ~"consumed only once"
    a.join(F.broadcast(s), "k").write.saveAsTable("o")
    s.unpersist()


def keyword_side():
    s = b.groupBy("k").count().cache()  # expect: PRF008 ~"consumed only once"
    a.join(other=s, on="k").count()
    s.unpersist()


def displayed():
    s = b.groupBy("k").count().cache()  # expect: PRF008 ~"consumed only once"
    display(s)
    s.unpersist()


def union_side():
    s = b.groupBy("k").count().cache()  # expect: PRF008 ~"consumed only once"
    a.unionByName(s).write.saveAsTable("o")
    s.unpersist()


# The frame also names the join columns (`s.k`): still one chain, one read.
def join_condition():
    s = b.groupBy("k").count().cache()  # expect: PRF008 ~"consumed only once"
    a.join(s, a.k == s.k).count()
    s.unpersist()


# Trap: read as a join side and by its own action: two reads.
def join_side_and_count():
    s = b.groupBy("k").count().cache()
    a.join(s, "k").write.saveAsTable("o")
    s.count()
    s.unpersist()


# Trap: the joined frame feeds two writes: the cache is read twice.
def joined_twice():
    s = b.groupBy("k").count().cache()
    j = a.join(s, "k")
    j.write.saveAsTable("o1")
    j.write.saveAsTable("o2")
    s.unpersist()


# Trap: a plain copy of the cached frame is the same cache, read twice.
def copied():
    s = b.groupBy("k").count().cache()
    t = s
    t.count()
    t.collect()
    s.unpersist()


# Trap: a streaming query joins the cached frame on every micro-batch.
def stream_side():
    s = b.groupBy("k").count().cache()
    spark.readStream.table("e").join(s, "k").writeStream.toTable("o")


# Trap: a frame derived from the cache is registered as a view: SQL reads it.
def derived_view():
    s = b.groupBy("k").count().cache()
    s.filter("k > 0").createOrReplaceTempView("v")
    spark.sql("SELECT * FROM v").count()
    s.unpersist()


# Trap: passed to an unknown helper: its reads are out of sight.
def helper_arg():
    s = b.groupBy("k").count().cache()
    publish(s)
    s.unpersist()


# The unbound spelling: the cached frame as `self` or as `other` is one read too.
def unbound_self():
    s = b.groupBy("k").count().cache()  # expect: PRF008 ~"consumed only once"
    DataFrame.union(s, a).write.saveAsTable("o")
    s.unpersist()


def unbound_other():
    s = b.groupBy("k").count().cache()  # expect: PRF008 ~"consumed only once"
    DataFrame.join(a, s, "k").count()
    s.unpersist()


# Trap: an unbound side and its own action: two reads.
def unbound_and_count():
    s = b.groupBy("k").count().cache()
    DataFrame.intersect(self=s, other=a).write.saveAsTable("o")
    s.count()
    s.unpersist()
