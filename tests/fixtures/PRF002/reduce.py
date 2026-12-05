from functools import reduce
import functools
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("t")
cols = [r.name for r in spark.table("meta").collect()]

# functools.reduce over a column step is the loop in another shape.
out = reduce(lambda acc, c: acc.withColumnRenamed(c, c.lower()), cols, df)  # expect: PRF002[warning] ~"functools.reduce(...withColumnRenamed...) adds one plan node per element"
out = reduce(lambda acc, c: acc.na.fill(0, subset=[c]), cols, df)  # expect: PRF002[warning] ~"(...fill...)"
# A DataFrame method given to reduce.
out = reduce(DataFrame.drop, cols, df)  # expect: PRF002[warning] ~"(...drop...)"
# A few literal items: info, like the loop.
out = functools.reduce(lambda acc, c: acc.drop(c), ["a", "b"], df)  # expect: PRF002[info]
