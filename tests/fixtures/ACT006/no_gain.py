from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
orders = spark.table("orders")

# The code goes on only when there is no row: isEmpty() reads everything too.
assert orders.filter("id IS NULL").count() == 0  # expect: ACT006[info] ~"checks that there are no rows" help~"F.count_if"
assert not orders.filter("id IS NULL").count(), "null ids"  # expect: ACT006[info] ~"checks that there are no rows"
if orders.filter("amount < 0").count() > 0:  # expect: ACT006[info] ~"checks that there are no rows"
    print("bad amounts")
    raise ValueError("bad amounts")
if orders.filter("a < 0").count() or orders.filter("b < 0").count():  # expect: ACT006[info] ~"checks that there are no rows", ACT006[info]
    raise ValueError("bad amounts")
if orders.filter("c < 0").count() == 0:  # expect: ACT006[info] ~"checks that there are no rows"
    print("ok")
else:
    raise ValueError("bad amounts")
dups = orders.groupBy("id").count().filter("count > 1").count()  # expect: ACT006[info] ~"checks that there are no rows"
if dups > 0:
    raise ValueError("duplicates")
nulls = orders.filter("k IS NULL").count()  # expect: ACT006[info] ~"checks that there are no rows"
if nulls:
    raise ValueError("null keys")

# The code needs a row, or goes on either way: isEmpty() stops at the first one.
assert orders.filter("day = 1").count() > 0  # expect: ACT006[warning] ~"scans every row"
if orders.filter("day = 2").count() == 0:  # expect: ACT006[warning] ~"scans every row"
    raise ValueError("no orders")
if orders.filter("day = 3").count() > 0:  # expect: ACT006[warning] ~"scans every row"
    print("orders today")
if spark.conf.get("strict") and orders.filter("day = 4").count() > 0:  # expect: ACT006[warning] ~"scans every row"
    raise ValueError("strict")
today = orders.filter("day = 5").count()  # expect: ACT006[warning] ~"is only used as an emptiness check"
if today == 0:
    raise ValueError("no orders")

# The number comes from the table's log or the file footers.
if orders.count() == 0:  # expect: ACT006[info] ~"file metadata"
    print("first load")
size = spark.read.parquet("/data/orders").count()  # expect: ACT006[info] ~"file metadata"
if size == 0:
    print("first load")
# The change feed has no such number.
changes = spark.read.format("delta").option("readChangeFeed", "true").option("startingVersion", 3).table("orders")
if changes.count() > 0:  # expect: ACT006[warning] ~"scans every row"
    print("changes")
state = spark.read.option("readChangeFeed", "false").table("orders")
if state.count() > 0:  # expect: ACT006[info] ~"file metadata"
    print("rows")


# The count fills the cache that the write reads.
def load(batch, batch_id):
    batch = batch.filter("id IS NOT NULL").persist()
    if batch.count() == 0:
        return
    batch.write.mode("append").saveAsTable("bronze")


def load_held(batch, batch_id):
    batch.persist()
    n = batch.count()
    if n == 0:
        return
    batch.write.mode("append").saveAsTable("bronze")
