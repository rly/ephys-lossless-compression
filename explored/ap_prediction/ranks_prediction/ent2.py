import numpy as np
from tap import phases
def ph_for(r,C=384): return (np.arange(C)%32)//2 if 'mohapatra' in r else phases('slot',C)
