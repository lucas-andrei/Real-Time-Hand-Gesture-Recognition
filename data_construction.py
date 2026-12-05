import pandas as pd
import numpy as np 
gesturi=('fist', 'one', 'two', 'three', 'four', 'five', 'cool', 'ciocu mic', 'expand', 'like')
X=[]
Y=[]

for i in gesturi:
    nume_fisier=i+".csv"
    df=pd.read_csv(nume_fisier)
    X.append(df)
    Y.extend([i]*len(df))
X=pd.concat(X, ignore_index=True)
X.to_csv("X.csv", index=False)
np.save("Y.npy", Y)