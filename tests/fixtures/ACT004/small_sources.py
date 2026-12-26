from delta.tables import DeltaTable
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# A temp view with a limit, read back by name.
spark.sql("SELECT author, n FROM authors ORDER BY n DESC LIMIT 5").createOrReplaceTempView("top5")
names = [r["author"] for r in spark.sql("SELECT author FROM top5").collect()]
names = [r["author"] for r in spark.table("top5").collect()]
names = [r[0] for r in spark.read.table("Top5").where("n > 1").collect()]
spark.sql("CREATE OR REPLACE TEMPORARY VIEW best AS SELECT * FROM authors LIMIT 3")
names = [r[0] for r in spark.sql("SELECT * FROM best").collect()]

# A limit in a subquery or a common table expression.
rows = [r[0] for r in spark.sql("SELECT a FROM (SELECT a FROM t LIMIT 5) s").collect()]
rows = [r[0] for r in spark.sql("WITH s AS (SELECT a FROM t LIMIT 5) SELECT a FROM s").collect()]


# The last n versions of a Delta table, through a helper.
def history(path):
    return DeltaTable.forPath(spark, path).history(60)


for row in history("/gold").where("operation = 'WRITE'").select("version").collect():
    print(row)

# A database's own catalog.
tables = spark.sql("SELECT table_name FROM system.information_schema.tables").collect()
for t in tables:
    print(t)
reader = spark.read.format("jdbc").option("url", "u").option("driver", "d")
mine = reader.option("dbtable", "(select table_name FROM tabs) t").load()
names = [x[0] for x in mine.collect()]
cols = spark.read.format("jdbc").options(url="u", query="select * from information_schema.columns").load()
names = [x[0] for x in cols.collect()]
names = [x[0] for x in spark.read.jdbc("u", "all_tables").collect()]
spark.sql("""
    CREATE OR REPLACE TEMPORARY VIEW lake_tables USING jdbc
    OPTIONS (url "u", dbtable "information_schema.tables")
""")
for t in spark.sql("SELECT table_name FROM lake_tables WHERE x = 1").collect():
    print(t)
