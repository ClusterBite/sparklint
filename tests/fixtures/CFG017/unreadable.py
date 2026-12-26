# A later value the setting can't take fails when it is read: it replaces nothing.
from pyspark import SparkConf

conf = SparkConf().set("spark.driver.maxResultSize", "0")  # expect: CFG017[warning] !~"Set again"
conf.set("spark.driver.maxResultSize", "abc")
