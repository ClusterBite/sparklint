from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# Paths read as exact text: `+` of constants, an f-string with constant holes.
RAW = "/raw"
a = spark.read.csv(RAW + "/a.csv.gz")  # expect: IOD015
b = spark.read.json(f"{RAW}/b.json.gz")  # expect: IOD015


# The extension an f-string ends with is known even when its stem is not.
def daily(day):
    return spark.read.csv(f"/raw/{day}.csv.gz")  # expect: IOD015 ~"/raw/{day}.csv.gz"
