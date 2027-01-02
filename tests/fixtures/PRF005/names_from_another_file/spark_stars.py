from pyspark.sql.functions import *
from pyspark.sql.window import *


def numbered(df):
    return df.withColumn("n", row_number().over(Window.orderBy("day")))  # expect: PRF005
