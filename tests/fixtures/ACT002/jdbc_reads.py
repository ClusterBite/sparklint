from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
TOP = "(SELECT * FROM t ORDER BY d LIMIT 10) q"
OPTIONS = {"url": "u", "dbtable": TOP}
KEY = "dbtable"

# The database returns ten rows, however the reader is told.
r = spark.read.format("jdbc").option("dbtable", TOP)
a = r.load().collect()
a = spark.read.format("jdbc").options(**OPTIONS).load().collect()
a = spark.read.format("jdbc").options(**{"dbtable": TOP}).load().collect()
a = spark.read.format("jdbc").load(dbtable=TOP).collect()
a = spark.read.format("jdbc").option(KEY, TOP).load().collect()
a = spark.read.format("snowflake").option("query", "SELECT * FROM t LIMIT 10").load().collect()


# The same with the frame held in a name: read while the file is still being walked.
def held(url):
    settings = {"url": url, "query": "SELECT * FROM t LIMIT 10"}
    reader = spark.read.format("jdbc").options(**settings)
    top = reader.load()
    return top.collect()


# Settings that cannot be read (credentials) do not repeat the option.
def shared(settings):
    top = spark.read.format("jdbc").options(**settings).option("dbtable", TOP).load()
    late = spark.read.format("jdbc").option("dbtable", TOP).options(**settings).load()
    return top.collect(), late.collect()


# The last option wins: a whole table.
b = spark.read.format("jdbc").option("dbtable", TOP).option("dbtable", "t").load().collect()  # expect: ACT002


# On one path only.
def choose(fast):
    some = spark.read.format("jdbc").option("dbtable", "t")
    some = some.option("dbtable", TOP) if fast else some
    rows = some.load()
    return rows.collect()  # expect: ACT002


# A statement of its own configures the same reader, after the frame was typed or not.
apart = spark.read.format("jdbc").option("dbtable", TOP)
apart.option("dbtable", "t")
whole = apart.load()
b = whole.collect()  # expect: ACT002


# Nothing says what these read.
def opaque(settings):
    rows = spark.read.format("jdbc").options(**settings).load()
    return rows.collect()  # expect: ACT002


# Files have no such option.
b = spark.read.format("csv").option("query", "SELECT * FROM t LIMIT 10").load("p").collect()  # expect: ACT002

# A reader that reaches itself.
loop = spark.read.format("jdbc").option("dbtable", TOP)
for k in ["a", "b"]:
    loop = loop.option(k, "1")
b = loop.load().collect()  # expect: ACT002
