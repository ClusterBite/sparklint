from pyspark.sql import SparkSession
from pyspark.sql.functions import udf

spark = SparkSession.builder.getOrCreate()

before = udf(lambda x: 0, "double")  # expect: UDF007

spark.conf.set("spark.sql.execution.pythonUDF.arrow.enabled", "true")
during = udf(lambda x: 0, "double")

spark.conf.set("spark.sql.execution.pythonUDF.arrow.enabled", "false")
after = udf(lambda x: 0, "double")  # expect: UDF007
