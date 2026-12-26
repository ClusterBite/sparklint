from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")
seed = 42

# A cap behind projections and filters still reaches the sort: Spark plans a top-K.
df.orderBy(F.rand()).show(5)
df.orderBy(F.rand(seed)).show()
df.select("id", "kind").orderBy(F.rand()).filter("kind = 1").show(10)
a = df.orderBy(F.rand()).select("id").limit(3)
b = df.orderBy(F.rand()).withColumn("n", F.col("id") + 1).drop("kind").limit(3)
c = df.orderBy(F.rand()).withColumnRenamed("id", "i").where(F.col("i") > 3).take(3)
d = spark.sql("SELECT * FROM (SELECT * FROM events ORDER BY rand()) s LIMIT 10")
e = spark.sql("SELECT id FROM (SELECT * FROM events ORDER BY rand()) WHERE kind = 1 LIMIT 10")
f = spark.sql("WITH s AS (SELECT * FROM events ORDER BY rand()) SELECT * FROM s LIMIT 50")

# Held in a name whose every use is capped.
mixed = df.orderBy(F.rand(seed))
mixed.printSchema()
print(mixed.columns, mixed.count())
train = mixed.limit(100)
mixed.select("id").show(5)

picked = df
if seed:
    picked = df.withColumn("n", F.col("id")).orderBy(F.rand(seed))
picked = picked.limit(20).cache()

step = df.orderBy(F.rand())
step2 = step.select("id")
step2.show()


# Few rows behind a helper: a limit on a frame the linter cannot type.
def features(roads):
    few = load_roads(roads).limit(20)
    few = few.select("a", "b").withColumnRenamed("a", "x").orderBy(F.rand())
    return few.persist()
