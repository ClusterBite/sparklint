from pyspark import SparkContext
from pyspark.mllib.clustering import KMeans

# The library needs the context, and so does the word count, which a DataFrame could do.
sc = SparkContext()  # expect: DBX001[warning]
points = sc.textFile("/in/points").map(lambda line: [float(x) for x in line.split()])
model = KMeans.train(points, 3)
sc.textFile("/in/log").map(lambda line: (line, 1)).reduceByKey(lambda a, b: a + b).saveAsTextFile("/out")
