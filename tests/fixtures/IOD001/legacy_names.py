from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# Spark's older provider names and class names of the built-in formats: the same reads.
a = spark.read.format("com.databricks.spark.csv").option("header", "true").option("inferSchema", "true").load("/in.csv")  # expect: IOD001
b = spark.read.format("org.apache.spark.sql.json").load("/in.json")  # expect: IOD001
c = spark.read.format("com.databricks.spark.xml").option("rowTag", "row").load("/in.xml")  # expect: IOD001
d = spark.read.load("/in.json", format="org.apache.spark.sql.execution.datasources.json.JsonFileFormat")  # expect: IOD001
e = spark.read.format("org.apache.spark.sql.parquet").option("mergeSchema", "true").load("/in")  # expect: IOD001
f = spark.readStream.format("com.databricks.spark.csv").option("header", "true").load("/in")  # expect: IOD001

# Traps: a schema is given, the format keeps its schema in the files, or a third-party
# provider (unknown schema handling).
g = spark.read.format("com.databricks.spark.csv").schema("a INT, b STRING").load("/in.csv")
h = spark.read.format("com.databricks.spark.avro").load("/in")
i = spark.read.format("org.apache.spark.sql.parquet").load("/in")
j = spark.read.format("com.example.spark.JsonLike").load("/in")
k = spark.readStream.format("org.apache.spark.sql.execution.datasources.text.TextFileFormat").load("/in")
