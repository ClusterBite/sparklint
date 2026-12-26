from pyspark.sql import Column, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import max, sum
from pyspark.sql.types import IntegerType, StringType

spark = SparkSession.builder.getOrCreate()
df = spark.table("people")


# A UDF takes Columns, but its body runs on Python values.
@F.udf(returnType=IntegerType())
def group(gender, age):
    if gender == "Male" and age <= 30:
        return 0
    if not gender:
        return 1
    return 2 if age else 3


class Buckets:
    @staticmethod
    def index(value, threshold: Column):
        return 1 if value > 1 and value <= threshold else 0


@F.pandas_udf(StringType())
def upper(text):
    return text if text is None or not text.empty else text.str.upper()


index_udf = F.udf(Buckets.index, IntegerType())
a = df.select(group(F.col("gender"), F.col("age")), index_udf("a", "b"), upper(F.col("name")))

# Spark functions named like builtins, called the builtin way: Python numbers.
rows = df.collect()
changed = sum(1 for r in rows if r["n"] == 0)
highest = max([1, 2])
if len(rows) == 2 and changed == 2:
    print("PASS")
if len(rows) == 2 and highest == 2:
    print("PASS")


# The nearest real ones.
def grown_up(gender, age):
    return gender == "Male" and age > 30  # expect: COR002


b = df.filter(grown_up(F.col("gender"), F.col("age")))
c = df.filter(sum("a") > 1 and F.col("b") > 2)  # expect: COR002
