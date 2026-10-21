"""Dataset constants and pure metric imports for GRABMyo."""
import numpy as np
from src.core import metric_definitions as metric
from src.analysis import ablation as a
LABELS=np.arange(1,17)
KEEP=np.array(list(range(16))+list(range(17,23))+list(range(25,31)))
GRID=(0.,.2,.4,.6,.8,1.)
RHOS=(.05,.1,.2)
VARIANTS=('SP','SC','TP','TC')
W1=np.arange(10,26)
W2=np.floor(np.arange(16)*35/15+.5).astype(int)
