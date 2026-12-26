from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import rand, randn

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")

a = df.orderBy(F.rand())  # expect: PRF027
b = df.sort(rand(42)).toPandas()  # expect: PRF027
c = df.orderBy(F.rand().desc(), "id")  # expect: PRF027
d = df.orderBy([F.randn()])  # expect: PRF027
e = df.sort(F.desc(F.rand()))  # expect: PRF027
f = df.orderBy(F.expr("rand()"))  # expect: PRF027
g = df.orderBy(randn(seed=7).asc_nulls_last())  # expect: PRF027

h = spark.sql("SELECT * FROM events ORDER BY rand()")  # expect: PRF027

QUERY = """
WITH sample AS (
  SELECT * FROM events
  ORDER BY RANDOM()
)
SELECT * FROM sample
"""
i = spark.sql(QUERY)  # expect: PRF027


def pick(frame: DataFrame, n: int) -> DataFrame:
    return frame.orderBy(F.rand()).collect()[:n]  # expect: PRF027


for day in ["2026-01-01", "2026-01-02"]:
    df.where(F.col("day") == day).orderBy(F.rand()).write.mode("append").saveAsTable("picks")  # expect: PRF027


# The same random order spelled through a name, arithmetic, uuid or an alias.
key = F.rand(seed=7)
j = df.orderBy(key)  # expect: PRF027
k = df.orderBy(F.rand() * 100)  # expect: PRF027
m = df.orderBy(F.uuid())  # expect: PRF027
n = df.orderBy(F.rand().alias("r"))  # expect: PRF027
o = df.orderBy((F.lit(1) + F.rand()).desc())  # expect: PRF027
p = spark.sql("SELECT * FROM events ORDER BY uuid()")  # expect: PRF027
q = spark.sql("SELECT * FROM events ORDER BY rand() * 100 DESC")  # expect: PRF027

# A cap that is not right on the sort: Spark still sorts every row.
r = df.orderBy(F.rand()).tail(5)  # expect: PRF027
t = spark.sql("SELECT * FROM events ORDER BY rand() LIMIT ALL")  # expect: PRF027
