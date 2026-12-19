from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
a = spark.table("a")
b = spark.table("b")
star = "home.*"

# Reported: each Column expands to several columns, whose order can differ.
structs = a.select(F.col("addr.*")).union(b.select(F.col("home.*")))  # expect: COR010
held = a.select(F.col(star)).union(b.select(F.col("addr.*")))  # expect: COR010
texts = a.select("addr.*").union(b.select("home.*"))  # expect: COR010
fields = a.select(F.json_tuple("js", "id", "name")).union(b.select(F.json_tuple("js", "name", "id")))  # expect: COR010
inlined = a.select(F.inline("pairs")).union(b.select(F.inline("pairs_swapped")))  # expect: COR010
positions = a.select(F.posexplode("xs").alias("v", "p")).union(b.select(F.posexplode("xs").alias("p", "v")))  # expect: COR010
outer = a.select(F.posexplode_outer("xs")).intersect(b.select(F.posexplode_outer("ys")))  # expect: COR010
stacked = a.select(F.stack(F.lit(1), "x", "y")).union(b.select(F.stack(1, "y", "x")))  # expect: COR010
named = a.select(F.explode("m").alias("k", "v")).union(b.select(F.explode("m").alias("v", "k")))  # expect: COR010

# Not reported: one column on each side.
one_field = a.select(F.json_tuple("js", "id")).union(b.select(F.json_tuple("js", "key")))
one_alias = a.select(F.explode("xs").alias("x")).union(b.select(F.col("y")))
one_cast = a.select(F.col("id").cast("string")).union(b.select(F.col("key").alias("id")))
one_stack = a.select(F.stack(2, "x", "y")).union(b.select("z"))
