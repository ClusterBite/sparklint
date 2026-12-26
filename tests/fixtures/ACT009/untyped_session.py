# SQL through a session of no known type (`self.spark`).
class Table:
    def props(self, key):
        df = self.spark.sql(f"show tblproperties {self.name} ('{key}')")
        return df.select("value").collect()[0][0]

    def last(self):
        df = self.spark.sql(f"SELECT max(run_id) FROM {self.name}")
        return df.collect()[0][0]

    def row(self):
        df = self.spark.sql(f"SELECT run_id FROM {self.name}")
        return df.collect()[0][0]  # expect: ACT009
