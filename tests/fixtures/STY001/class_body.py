# In a class body the alias is an attribute of the class: no fix, `self.fn` would be left behind.
class Job:
    from pyspark.sql import functions as fn  # expect: STY001

    def run(self, df):
        return df.select(self.fn.col("a"))


class Load(Job):
    def run(self, df):
        return df.select(Job.fn.col("b"))
