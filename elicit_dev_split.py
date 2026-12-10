import pandas as pd
DROP_IDS = [25, 51, 138, 157, 410, 446, 817, 917, 933, 1044, 1126, 1140, 1176, 1254, 1350] 


init = pd.read_csv("./data/train.csv", keep_default_na=False)
init = init.drop(init.index[DROP_IDS])
dev = init.sample(frac=0.2, random_state=0)

dev.to_csv("./data/dev.csv")