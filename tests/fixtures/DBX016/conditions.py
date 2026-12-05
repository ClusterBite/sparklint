from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

name = "orders"

# The filter condition held in a Column variable is read through it.
is_orders = F.col("tableName") == name
n = spark.sql("SHOW TABLES IN sales").filter(is_orders).count()  # expect: DBX016
m = spark.sql("SHOW TABLES IN sales").filter(F.col("isTemporary") | is_orders).count()  # expect: DBX016

# Not reported: a condition on other columns through a variable.
temp = F.col("isTemporary") == False  # noqa: E712
k = spark.sql("SHOW TABLES IN sales").filter(temp).count()
