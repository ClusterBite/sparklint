from pyspark import pipelines as dp
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

CLICKS = "bronze.Clicks"
LANDING = "/mnt/landing/clicks"


# One source, three spellings: a name held in a constant, backticks, another case.
@dp.table(name="clicks_web")
def clicks_web():
    return spark.readStream.table(CLICKS).where("channel = 'web'")  # expect: DBX017 ~"`bronze.Clicks` is streamed separately by 3"


@dp.table(name="clicks_app")
def clicks_app():
    return spark.readStream.table("`bronze`.`clicks`").where("channel = 'app'")


@dp.table(name="clicks_tv")
def clicks_tv():
    return spark.readStream.table("BRONZE.CLICKS").where("channel = 'tv'")


# One landing folder: a trailing slash, a `path` option, a constant.
@dp.table(name="raw_a")
def raw_a():
    return spark.readStream.format("json").load("/mnt/landing/clicks/")  # expect: DBX017 ~"`/mnt/landing/clicks/`"


@dp.table(name="raw_b")
def raw_b():
    return spark.readStream.format("json").option("path", "/mnt/landing/clicks").load()


@dp.table(name="raw_c")
def raw_c():
    return spark.readStream.format("json").load(LANDING)


# A topic held in a constant.
TOPIC = "orders"


@dp.table(name="o1")
def o1():
    return spark.readStream.format("kafka").option("subscribe", TOPIC).load()  # expect: DBX017 ~"Topic `orders`"


@dp.table(name="o2")
def o2():
    return spark.readStream.format("kafka").option("subscribe", "orders").load()


@dp.table(name="o3")
def o3():
    return spark.readStream.format("kafka").option("subscribe", TOPIC).load()
