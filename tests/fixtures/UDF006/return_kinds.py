from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import udf

spark = SparkSession.builder.getOrCreate()

# Return kinds from the shared Python result table and the type oracle.
is_int = F.udf(lambda x: isinstance(x, int))  # expect: UDF006[warning] ~"returns a non-string"


@udf  # expect: UDF006[warning] ~"returns a non-string"
def word_count(s):
    n = len(s.split())
    return n


@udf  # expect: UDF006[warning] ~"returns a non-string"
def passthrough(x: int):
    return x


@udf  # expect: UDF006[warning] ~"returns a non-string"
def as_list(x) -> "list":
    return helper(x)


# A string held in a name, or only None: StringType is right.
@udf
def label(x):
    s = str(x)
    return s


log_only = F.udf(lambda x: print(x))
