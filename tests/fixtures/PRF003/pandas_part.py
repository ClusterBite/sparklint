# A part of a pandas frame is one too, also when only its name is known: `join` there goes
# by the index.
def kept(df_num, names):
    start = True
    for i in names:
        if start:
            df_num_keep = df_num.loc[:, [i]]
            start = False
        else:
            df_num_keep = df_num_keep.join(df_num.loc[:, [i]])
    return df_num_keep
