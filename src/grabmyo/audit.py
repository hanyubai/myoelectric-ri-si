"""GRABMyo WFDB header validation."""
from pathlib import Path
import re
import numpy as np
LABELS=[f'F{i}' for i in range(1,17)]+['U1']+[f'W{i}' for i in range(1,7)]+['U2','U3']+[f'W{i}' for i in range(7,13)]+['U4']
KEEP=[i for i,v in enumerate(LABELS) if not v.startswith('U')]

def parse_header(p):
    lines=Path(p).read_text().splitlines();first=lines[0].split()
    assert len(first)==4 and len(lines)==33
    assert [int(x) for x in first[1:]]==[32,2048,10240]
    gains=[];bases=[];initial=[];sums=[];names=[]
    for line in lines[1:]:
        a=line.split();assert len(a)==9 and a[1]=='16'
        assert a[0]==Path(p).with_suffix('.dat').name
        m=re.fullmatch(r'([\d.Ee+\-]+)\((-?\d+)\)/mV',a[2]);assert m
        gain=float(m[1]);assert np.isfinite(gain) and gain>0
        gains.append(gain);bases.append(int(m[2]));initial.append(int(a[5]));sums.append(int(a[6]));names.append(a[8])
        assert a[3]=='16' and a[4]=='0' and a[7]=='0'
    assert names==LABELS
    assert first[0]==Path(p).stem
    return np.array(gains),np.array(bases),np.array(initial),np.array(sums)
