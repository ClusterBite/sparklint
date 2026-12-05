from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("t")

# One row whatever the spelling: the Column tree and the SQL select item share one
# aggregate catalogue and one "one value per group" judgement.
a1 = df.select(F.round(F.avg("x"), 2).alias("a")).collect()
a2 = df.selectExpr("round(avg(x), 2) AS a").collect()
a3 = spark.sql("SELECT round(avg(x), 2) AS a FROM t").collect()
a4 = df.select(F.expr("round(avg(x), 2)")).collect()

b1 = df.select(F.product("x")).collect()
b2 = spark.sql("SELECT product(x) FROM t").collect()

c1 = df.select(F.array_agg("x")).collect()
c2 = spark.sql("SELECT array_agg(x) FROM t").collect()

d1 = df.select(F.sum("x") + 1).collect()
d2 = spark.sql("SELECT 1 + sum(x) FROM t").collect()
d3 = df.select(F.sum("x") + F.lit(1)).collect()

e1 = df.select(F.try_sum("x")).collect()
e2 = spark.sql("SELECT try_sum(x) FROM t").collect()
e3 = df.selectExpr("try_avg(x)").collect()

f1 = df.select(F.sum("x"), F.lit("total")).collect()
f2 = spark.sql("SELECT 'total' AS k, count(*) AS n FROM t").collect()
f3 = spark.sql("SELECT CASE WHEN count(*) > 0 THEN 'y' ELSE 'n' END FROM t").collect()
f4 = spark.sql("SELECT CAST(max(d) AS DATE), min(d)::date FROM t").collect()
f5 = df.groupBy().agg(F.try_sum("x")).collect()

# Still unbounded: a plain column next to the aggregate, a window, a generator.
g1 = df.select(F.col("k"), F.max("x")).collect()  # expect: ACT002
g2 = spark.sql("SELECT k, max(x) FROM t").collect()  # expect: ACT002
g3 = df.select(F.sum("x") + F.col("y")).collect()  # expect: ACT002
g4 = spark.sql("SELECT sum(x) + y FROM t").collect()  # expect: ACT002
g5 = df.select(F.max("x").over(Window.partitionBy("k"))).collect()  # expect: ACT002
g6 = spark.sql("SELECT max(x) OVER (PARTITION BY k) FROM t").collect()  # expect: ACT002
g7 = df.select(F.explode(F.collect_list("x"))).collect()  # expect: ACT002
g8 = spark.sql("SELECT explode(collect_list(x)) FROM t").collect()  # expect: ACT002
g9 = df.selectExpr("round(avg(x), 2)", "k").collect()  # expect: ACT002
print(a1, a2, a3, a4, b1, b2, c1, c2, d1, d2, d3, e1, e2, e3, f1, f2, f3, f4, f5)
print(g1, g2, g3, g4, g5, g6, g7, g8, g9)
