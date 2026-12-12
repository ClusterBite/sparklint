from pyspark import SparkConf, SparkContext
from pyspark.sql import SparkSession

# A launch-time setting applies when the session starts: only a later write to the
# SAME builder or SparkConf replaces it. A second builder or another SparkConf
# configures a different (or an already running) session and sets nothing back.
KEY = "spark.driver.maxResultSize"

first = SparkConf().set(KEY, "0")  # expect: CFG017[warning] !~"Set back" !~"Set again"
other = SparkConf().set(KEY, "2g")
sc = SparkContext(conf=first)

spark = SparkSession.builder.config("spark.driver.maxResultSize", "0").getOrCreate()  # expect: CFG017[warning] !~"Set again"
again = SparkSession.builder.config("spark.driver.maxResultSize", "1g").getOrCreate()


def same_chain():
    return (
        SparkSession.builder.config(KEY, "0")  # expect: CFG017[info] later~"Set again later on the same configuration"
        .config(KEY, "2g")
        .getOrCreate()
    )


def same_name():
    conf = SparkConf()
    conf.set(KEY, "0")  # expect: CFG017[info] later~"so this value is replaced"
    conf.set(KEY, "4g")
    return conf


def chain_then_name():
    conf = SparkConf().setAppName("job").set(KEY, "0")  # expect: CFG017[info] later~"Set again"
    conf.set(KEY, "4g")
    return conf
