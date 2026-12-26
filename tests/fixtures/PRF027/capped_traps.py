from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")
slow = F.udf(lambda x: x, "long")
seed = 42

# A seed held in a name or a parameter is still a random order.
a = df.orderBy(F.rand(seed)).toPandas()  # expect: PRF027


def shuffled(frame, seed=None):
    return frame.withColumn("n", F.lit(1)).orderBy(F.rand(seed=seed))  # expect: PRF027


# A step between the sort and the cap that is a plan node of its own.
b = df.orderBy(F.rand()).withColumn("z", slow("id")).limit(5)  # expect: PRF027
c = df.orderBy(F.rand()).select(F.explode("xs")).limit(5)  # expect: PRF027
d = df.orderBy(F.rand()).withColumn("n", F.count("*").over(Window.partitionBy("k"))).limit(5)  # expect: PRF027
e = df.orderBy(F.rand()).cache().limit(5)  # expect: PRF027
f = df.orderBy(F.rand()).coalesce(1).limit(5)  # expect: PRF027
g = df.orderBy(F.rand()).selectExpr("explode(xs) AS x").limit(5)  # expect: PRF027

# Held in a name: one use without a cap runs the full sort.
mixed = df.orderBy(F.rand())  # expect: PRF027
mixed.show(5)
mixed.write.saveAsTable("mixed")

handed = df.orderBy(F.rand())  # expect: PRF027
handed.limit(5)
train(handed)

unused = df.orderBy(F.rand())  # expect: PRF027

# SQL: the outer block does more than project and filter, or reads the sort twice.
h = spark.sql("SELECT explode(xs) FROM (SELECT * FROM events ORDER BY rand()) LIMIT 5")  # expect: PRF027
i = spark.sql("SELECT *, count(*) OVER (PARTITION BY k) FROM (SELECT * FROM events ORDER BY rand()) LIMIT 5")  # expect: PRF027
j = spark.sql("WITH s AS (SELECT * FROM events ORDER BY rand()) SELECT * FROM s JOIN s t ON s.id = t.id LIMIT 5")  # expect: PRF027
k = spark.sql("WITH s AS (SELECT * FROM events ORDER BY rand()) SELECT * FROM s")  # expect: PRF027
