from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import *

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

# Aggregates written once for every column.
a = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).collect()[0]
b = df.select(*[F.count(F.when(F.isnan(c), c)).alias(c) for c in df.columns]).collect()[0]
c = df.select(*(F.expr(f"mean(m.{c}) as {c}") for c in ["x", "y"])).collect()[0]
exprs = [F.max(c) for c in df.columns] + [F.count("*")]
d = df.select(exprs).collect()[0]
e = df.select(F.count("*"), *exprs).collect()[0]
f = df.selectExpr(*[f"max({c}) AS {c}" for c in df.columns]).collect()[0]
top = F.max("x")
g = df.select(top).collect()[0]

# The star import's max / min over column names, with arithmetic around them.
h = df.select((max("Close") - min("Close")).alias("spread")).collect()[0]["spread"]
i = df.select(round(sum(col("x")), 2)).collect()[0][0]

# A one-row view.
df.selectExpr("avg(x)", "min(x)").createOrReplaceTempView("answers")
j = spark.sql("SELECT * FROM answers").select("avg(x)").collect()[0][0]
k = spark.sql("SELECT n FROM (SELECT count(*) AS n FROM t) s").collect()[0][0]


# A fitted model scores the rows it is given.
def predict(model, data):
    one = spark.createDataFrame([data])
    prediction_df = model.transform(one)
    return prediction_df.select("prediction").collect()[0][0]


# The deprecated spelling, from the star import.
m = df.select(countDistinct("label")).collect()[0][0]
