from pyspark.sql import DataFrame, SparkSession

spark = SparkSession.builder.getOrCreate()
sc = spark.sparkContext
orders = spark.table("orders")
TABLE = "orders"

# A source or query whose DataFrame nothing uses: the statement does nothing.
spark.sql("SELECT * FROM orders WHERE amount > 0")  # expect: COR007 ~'Result of spark.sql(…) is discarded — it only defines a DataFrame'
spark.sql(f"SELECT * FROM {TABLE}")  # expect: COR007 ~"only defines a DataFrame"
spark.sql("WITH t AS (SELECT 1 AS a) SELECT a FROM t")  # expect: COR007
spark.sql(sqlQuery="VALUES (1), (2)")  # expect: COR007
spark.table("orders")  # expect: COR007 ~'Result of spark.table("orders") is discarded'
spark.read.table("orders")  # expect: COR007
spark.read.parquet("/data/orders")  # expect: COR007
spark.read.format("csv").option("header", True).load("/data/x.csv")  # expect: COR007
spark.readStream.format("delta").load("/data/stream")  # expect: COR007
spark.range(100)  # expect: COR007
spark.createDataFrame([(1, "a")], "id int, s string")  # expect: COR007
orders.sparkSession.sql("SELECT 1")  # expect: COR007

# RDDs are lazy too.
orders.rdd.map(lambda r: r.id)  # expect: COR007 ~"Result of orders.rdd.map(lambda r: r.id) is discarded — it changes nothing: an RDD is immutable"
orders.rdd.filter(lambda r: r.id > 0).distinct()  # expect: COR007
sc.textFile("/data/log.txt")  # expect: COR007 ~"an RDD is immutable"
sc.parallelize([1, 2, 3])  # expect: COR007


def helper(frame: DataFrame):
    frame.rdd.reduceByKey(lambda a, b: a + b)  # expect: COR007


# Statements that run at the call, effects and used results: not reported.
spark.sql("INSERT INTO orders SELECT * FROM staging")
spark.sql("CREATE TABLE t (a INT)")
spark.sql("OPTIMIZE orders")
spark.sql("SET spark.sql.shuffle.partitions = 8")
spark.sql("SHOW TABLES")
spark.sql("DESCRIBE TABLE orders")
spark.sql("EXPLAIN SELECT 1")
spark.sql("REFRESH TABLE orders")
def run_statement(text):
    spark.sql(text)  # unknown text: may be any statement


spark.sql("SELECT * FROM orders").show()
spark.sql("SELECT * FROM orders").write.saveAsTable("t")
spark.read.parquet("/data/orders").createOrReplaceTempView("o")
spark.table("orders").count()
spark.catalog.listTables()
spark.conf.set("spark.sql.shuffle.partitions", "8")
spark.read.format("csv")  # a reader, not a DataFrame
spark.sparkContext.setLogLevel("WARN")
sc.setCheckpointDir("/chk")
rdd = orders.rdd.map(lambda r: r.id)
rdd.cache()
rdd.persist()
rdd.setName("ids")
rdd.unpersist()
rdd.checkpoint()
rdd.foreach(print)
rdd.count()
x = spark.sql("SELECT 1")
try:
    spark.table("maybe_missing")
except Exception:
    pass


class Thing:
    def map(self, f):
        return self


things = Thing()
things.map(len)
