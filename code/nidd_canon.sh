cd ~/sud/cns && mkdir -p data/flows5g_niddc && python code/fiveg/build_nidd.py data/raw/5gnidd/pcap/BS2 data/raw/5gnidd/csv data/flows5g_niddc canon && python -c "
import numpy as np, pandas as pd
a=np.load('data/flows5g_niddc/nidd.npy'); b=np.load('data/flows5g/nidd.npy')
ma=pd.read_csv('data/flows5g_niddc/nidd.csv'); mb=pd.read_csv('data/flows5g/nidd.csv')
same=a.shape==b.shape and (a==b).all() and (ma['class']==mb['class']).all()
print('IDENTICAL_TO_CURRENT', same, a.shape, b.shape)
" && cp data/flows5g_niddc/nidd_canon.npz data/flows5g/ && echo BUILT_CANON
