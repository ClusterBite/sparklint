from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

big = spark.table("big")
dim = spark.table("dim")
agg = big.join(dim, "k").groupBy("x").agg(F.sum("v").alias("v"))  # expect: PRF006
agg.write.mode("overwrite").saveAsTable("out")
print(agg.count())


def report(events: DataFrame):
    daily = events.groupBy("day").count()  # expect: PRF006
    for d in ["a", "b"]:
        daily.filter(F.col("day") == d).show()
        daily.filter(F.col("day") == d).collect()


raw = spark.read.json("/landing")  # expect: PRF006
good = raw.filter(F.col("ok"))
bad = raw.filter(~F.col("ok"))
good.write.saveAsTable("good")
bad.write.saveAsTable("bad")

# one frame twice in one chain, plus a second action
both = big.join(dim, "k")  # expect: PRF006
both.union(both).count()
both.write.saveAsTable("both")


# the frame is a join side under a wrapper or by keyword
def joined_sides(a: DataFrame, b: DataFrame):
    bc = big.join(b, "k").groupBy("k").count()  # expect: PRF006
    a.join(F.broadcast(bc), "k").write.saveAsTable("o1")
    b.join(F.broadcast(bc.alias("r")), "k").write.saveAsTable("o2")
    kw = big.join(b, "k").groupBy("k").count()  # expect: PRF006
    a.join(other=kw, on="k").write.saveAsTable("o1")
    b.unionByName(other=kw).write.saveAsTable("o2")



# the unbound spelling reads the frame sides like the method call
def unbound_sides(a: DataFrame):
    u = big.join(dim, "k").groupBy("k").count()  # expect: PRF006
    DataFrame.union(u, a).write.saveAsTable("o1")
    DataFrame.join(a, u, "k").write.saveAsTable("o2")
