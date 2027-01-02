from pyspark.sql.functions import udf

# Python UDFs are Arrow-optimized by default from Spark 4.2.
zero = udf(lambda x: 0, "double")
