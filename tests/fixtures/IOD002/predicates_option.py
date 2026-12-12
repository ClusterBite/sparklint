from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
url = "jdbc:postgresql://db/x"
props = {"user": "u"}

# Spark has no `predicates` option: only the jdbc() argument splits a read.
a = spark.read.format("jdbc").option("url", url).option("dbtable", "t").option("predicates", "a=1").load()  # expect: IOD002
b = spark.read.options(predicates=["a=1", "a=2"]).jdbc(url, "orders")  # expect: IOD002
c = spark.read.jdbc(url, "orders", properties={"user": "u", "predicates": "a=1"})  # expect: IOD002
d = spark.read.load(format="jdbc", url=url, dbtable="t", predicates="a=1")  # expect: IOD002
# `column` is a jdbc() argument, not an option.
e = spark.read.format("jdbc").option("url", url).option("dbtable", "t").option("column", "id").load()  # expect: IOD002
# predicates=None reads on one connection.
f = spark.read.jdbc(url, "orders", predicates=None, properties=props)  # expect: IOD002

# Not reported: the jdbc() argument, keyword or positional, and a properties dict
# that sets partitionColumn (jdbc() passes properties on as options).
ok1 = spark.read.jdbc(url, "orders", predicates=["a=1", "a=2"], properties=props)
ok2 = spark.read.jdbc(url, "orders", None, None, None, None, ["a=1", "a=2"], props)
ok3 = spark.read.jdbc(url, "orders", predicates=[f"d = '{x}'" for x in range(3)], properties=props)
ok4 = spark.read.jdbc(
    url,
    "orders",
    properties={"partitionColumn": "id", "lowerBound": "1", "upperBound": "9", "numPartitions": "4"},
)
ok5 = spark.read.options(partitionColumn="id", lowerBound=1, upperBound=9, numPartitions=4).jdbc(url, "orders")
