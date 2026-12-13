from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

# A constant key puts every row in one partition, like no partitionBy() at all.
w_lit = Window.partitionBy(F.lit(1)).orderBy("ts")
a = df.withColumn("rn", F.row_number().over(w_lit))  # expect: PRF005

w_alias = Window.partitionBy([F.lit("all").alias("g")]).orderBy("ts")
b = df.withColumn("rk", F.rank().over(w_alias))  # expect: PRF005

# The last partitionBy wins: a constant key replaces a real one.
w_replaced = Window.partitionBy("user").partitionBy(F.lit(True))
c = df.withColumn("n", F.count("*").over(w_replaced))  # expect: PRF005

# One real key among the constants: partitioned.
w_mixed = Window.partitionBy(F.lit(1), "user").orderBy("ts")
d = df.withColumn("rn", F.row_number().over(w_mixed))

# A literal that is not wrapped in F.lit is a column name.
w_name = Window.partitionBy("1").orderBy("ts")
e = df.withColumn("rn", F.row_number().over(w_name))

# A computed key is not known to be constant.
w_expr = Window.partitionBy(F.lit(F.col("k"))).orderBy("ts")
f = df.withColumn("rn", F.row_number().over(w_expr))
