from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("sales")
whole = Window.orderBy("ts")
rn = F.row_number().over(whole)

# Row number 1 of the whole frame is one row, however the projection is written.
cols = ["a", rn.alias("n")]
a1 = df.select(cols).filter("n = 1").collect()
a2 = df.select(*cols).filter("n = 1").collect()
a3 = df.select("*", *("a", rn.alias("n"))).filter("n = 1").collect()
added = {"n": rn}
a4 = df.withColumns(added).filter("n = 1").collect()
a5 = df.withColumn(colName="n", col=rn).filter(F.col("n") == 1).collect()
a6 = df.withColumn("n", rn.cast("int")).filter("n = 1").collect()
a7 = df.withColumn("n", F.expr("row_number() over (order by ts)")).filter("n = 1").collect()
a8 = df.selectExpr("*", "row_number() over (order by ts) as n").filter("n = 1").collect()
later = ["a"]
later.append(rn.alias("n"))
a9 = df.select(later).filter("n = 1").collect()
s1 = spark.sql("SELECT * FROM (SELECT *, row_number() OVER (ORDER BY ts) AS n FROM sales) WHERE n = 1").collect()
s2 = spark.sql("SELECT * FROM sales QUALIFY row_number() OVER (ORDER BY ts) = 1").collect()
s3 = spark.sql("SELECT *, row_number() OVER (ORDER BY ts) AS n FROM sales").filter("n = 1").collect()

# Ties share a rank; a key has a row each; one path has no number; a generator repeats it.
b1 = df.withColumn("n", F.rank().over(whole)).filter("n = 1").collect()  # expect: ACT002
b2 = df.withColumn("n", F.expr("rank() over (order by ts)")).filter("n = 1").collect()  # expect: ACT002
b3 = df.selectExpr("*", "row_number() over (partition by k order by ts) as n").filter("n = 1").collect()  # expect: ACT002
b4 = spark.sql("SELECT * FROM sales QUALIFY rank() OVER (ORDER BY ts) = 1").collect()  # expect: ACT002
b5 = spark.sql("SELECT * FROM sales QUALIFY row_number() OVER (PARTITION BY k ORDER BY ts) = 1").collect()  # expect: ACT002
if len(cols) > 1:
    maybe = {"n": rn}
else:
    maybe = {"n": F.lit(1)}
b6 = df.withColumns(maybe).filter("n = 1").collect()  # expect: ACT002
some = ["a"]
if len(cols) > 1:
    some.append(rn.alias("n"))
b7 = df.select(some).filter("n = 1").collect()  # expect: ACT002
b8 = df.select(F.explode("xs"), rn.alias("n")).filter("n = 1").collect()  # expect: ACT002

# One row of collected values, exploded again: as many rows as the frame.
one = df.agg(F.collect_list("x").alias("xs"))
c1 = one.withColumns({c: F.explode(c) for c in ["xs"]}).collect()  # expect: ACT002
items = ["explode(xs) as y"]
c2 = one.selectExpr(*items).collect()  # expect: ACT002
filled = []
filled.append(F.explode("xs"))
c3 = one.select(*filled).collect()  # expect: ACT002
c4 = one.select([F.explode(c) for c in ["xs"]]).collect()  # expect: ACT002

# No generator to be seen: still the one row.
plain = []
plain.append(F.size("xs"))
d1 = one.select(*plain).collect()
d2 = one.withColumns({c: F.size(c) for c in ["xs"]}).collect()
d3 = one.selectExpr(*["size(xs) as n"]).collect()
