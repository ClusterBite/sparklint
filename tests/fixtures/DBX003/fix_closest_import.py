import pyspark
import pyspark.sql.functions as F
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

df = spark.read.json("/landing")
# the closest module import spells the fix, not the top-level `import pyspark`
a = df.withColumn("src", pyspark.sql.functions.input_file_name())  # expect: DBX003
b = df.withColumn("src", F.input_file_name())  # expect: DBX003


def shadowed(df, F):
    # `F` is a parameter here: the top-level package import still reaches
    return df.withColumn("src", pyspark.sql.functions.input_file_name())  # expect: DBX003
