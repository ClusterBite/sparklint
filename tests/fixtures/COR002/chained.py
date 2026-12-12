from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import col

spark = SparkSession.builder.getOrCreate()
df = spark.read.parquet("/data")
low, high = 1, 5
pdf = df.toPandas()

# Python evaluates `a < b < c` as `(a < b) and (b < c)`: the first Column is
# converted to bool, which raises.
a = df.filter(1 < F.col("a") < 5)  # expect: COR002[error] ~"Chained comparison on a Column" help~"col.between(low, high)"
b = df.filter(F.col("start") <= F.col("t") < F.col("end"))  # expect: COR002 ~"Chained comparison"
c = df.filter(0 <= col("x") <= 10 <= col("y"))  # expect: COR002 ~"Chained comparison"
d = df.where(F.col("a") == F.col("b") == F.col("c"))  # expect: COR002 ~"Chained comparison"
e = df.filter(F.col("m")["k"] > 0 and F.col("b"))  # expect: COR002 ~"'and' on Columns"
# Unsafe fixes: a Python name repeated, or a comparison without a Column.
f = df.filter(F.col("a") < low < F.col("b"))  # expect: COR002 ~"Chained comparison"
g = df.filter(F.col("a") < 5 < high)  # expect: COR002 ~"Chained comparison"
# A middle operand over several lines: reported without a fix.
h = df.filter(1 < F.coalesce(  # expect: COR002 ~"Chained comparison"
    F.col("a"), F.lit(0)
) < 5)

# Not reported.
i = df.filter((1 < F.col("a")) & (F.col("a") < 5))
j = df.filter(F.col("a").between(1, 5))
k = 1 < low < high
m = df.filter(1 < 2 < F.col("a"))  # only the last comparison has a Column: it is the value
n = 0 < pdf["a"] < 5  # pandas, not a Column
o = df.filter(F.col("a") > 1 & F.col("b") < 2)  # the precedence case (another rule)
p = F.col("a") in [F.col("b")] in [True]
q = df.filter((F.col("a") < 5) < 6)
