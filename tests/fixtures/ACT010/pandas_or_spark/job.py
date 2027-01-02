from results import *


def spark_results(ctx):
    result_df = Result.as_frame(ctx)
    result_df.show()  # expect: ACT010


def a_pair_or_a_frame(ctx):
    data_df = generated(ctx)
    data_df.show()  # expect: ACT010


def used_as_pandas(ctx):
    result_df = Result.as_frame(ctx, pandas=True)
    print(result_df.head())
    result_df.to_csv("a.csv")


def pandas_on_every_path(ctx):
    result_df = always_pandas(ctx)
    result_df.show()


def no_result(ctx):
    done_df = saves(ctx)
    done_df.show()
