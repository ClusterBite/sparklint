from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
EXT = ".csv.gz"


def load(day):
    # The extension a built path ends with: f-string, +, .format, %.
    a = spark.read.csv(f"/raw/{day}.csv.gz")  # expect: IOD015
    b = spark.read.csv("/raw/" + day + ".csv.gz")  # expect: IOD015
    c = spark.read.csv("/raw/{}.csv.gz".format(day))  # expect: IOD015
    d = spark.read.csv("/raw/%s.csv.gz" % day)  # expect: IOD015
    e = spark.read.csv("/raw/{d}.csv.gz".format(d=day))  # expect: IOD015
    # Nothing after the last hole, or text Python rejects.
    f = spark.read.csv("/raw/" + day)
    g = spark.read.csv("/raw/{}{}.csv.gz".format(day))
    return a, b, c, d, e, f, g
