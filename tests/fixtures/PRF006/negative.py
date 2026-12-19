from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

# cheap Delta scan + filter: recomputation is cheaper than caching
t = spark.table("events").filter(F.col("x") > 1)
t.write.saveAsTable("a")
t.count()

# cached
agg = spark.table("a").join(spark.table("b"), "k").groupBy("x").count().cache()
agg.write.saveAsTable("o")
agg.count()

# alternative branches: one action per path
agg2 = spark.table("a").groupBy("x").count()
if flag:
    agg2.write.saveAsTable("o2")
else:
    agg2.collect()

# one action
agg3 = spark.table("a").distinct()
agg3.write.saveAsTable("o3")

# derived frame carries both actions: reported there, not on the parent
base = spark.table("a").groupBy("k").count()
small = base.filter(F.col("count") > 1).cache()
small.count()
small.collect()

# one frame twice in one chain that ends in one action: one job
both = spark.table("a").join(spark.table("b"), "k")
both.union(both).count()
pair = spark.table("a").groupBy("k").count()
pair.join(pair, "k").write.saveAsTable("o4")


# one write reads the frame, as a join side under a wrapper or by keyword
def joined_once(a: DataFrame, b: DataFrame):
    bc = spark.table("big").join(b, "k").groupBy("k").count()
    a.join(F.broadcast(bc), "k").join(other=b, on="k").write.saveAsTable("o1")
    kw = spark.table("big").join(b, "k").groupBy("k").count()
    a.join(other=kw.hint("broadcast"), on="k").write.saveAsTable("o2")
