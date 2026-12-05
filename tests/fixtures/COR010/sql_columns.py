from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# A SQL select list of plain names (or `AS` aliases) is the frame's column list, like
# df.select("a", "b").
x = spark.sql("SELECT a, b FROM t WHERE d > 1")
y = spark.sql("SELECT b, a FROM u")
z = spark.sql("SELECT t.a, u.b AS b FROM t JOIN u ON t.k = u.k")
v = spark.table("v")

same = x.union(z)
same_df = x.union(v.select("a", "b"))
swapped = x.union(y)  # expect: COR010
swapped_df = z.union(v.select("b", "a"))  # expect: COR010
# `*` / an expression without an alias: the columns are not read from the text.
star = spark.sql("SELECT * FROM t").union(x)  # expect: COR010
expr = spark.sql("SELECT a, b + 1 FROM t").union(x)  # expect: COR010
