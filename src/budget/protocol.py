"""DB6 paired-budget index contract loaded from portable generated indices."""
from pathlib import Path
from dataclasses import dataclass
import copy,hashlib,json
import numpy as np
LABELS=(1,3,4,6,9,10,11)
BUDGETS=(1,2)
CAL_REPS=(2,4,6)
TEST_REPS=(8,10,12)

def legacy_modules():
    from src.db6 import indices,recognizers
    from src.prediction import risk_prediction
    return indices,recognizers,risk_prediction

def load_protocol(root):
    root=Path(root).resolve()
    cfg=json.loads((root/'protocol.json').read_text())
    units=(root/'units.json').read_text()
    indices={}
    for path in sorted((root/'sessions').glob('*.npz')):
        with np.load(path,allow_pickle=False) as f:
            indices[path.stem]={k:f[k].copy() for k in f.files}
        for array in indices[path.stem].values():array.flags.writeable=False
    return FrozenProtocol(json.dumps(cfg),digest(root/'protocol.json'),units,indices,root)

def require(ok,message):
    if not ok:raise ValueError(message)

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def rows_digest(rows):
    return hashlib.sha256(np.asarray(rows,dtype='<i8').tobytes()).hexdigest()

@dataclass
class FrozenProtocol:
    config_json:str
    config_sha256:str
    units_json:str
    indices:dict
    root:Path

    def __post_init__(self):
        self._unit_list=json.loads(self.units_json)
        self._by_id={u['unit']:u for u in self._unit_list}

    @property
    def config(self):return json.loads(self.config_json)

    @property
    def units(self):return copy.deepcopy(self._unit_list)

    def unit(self,name):
        require(name in self._by_id,'Unit not in frozen v0.8 plan')
        return copy.deepcopy(self._by_id[name])

    def rows(self,unit):
        u=self.unit(unit) if isinstance(unit,str) else self.unit(unit['unit'])
        idx=self.indices[u['target_session']]
        return dict(unit=u,
                    calibration=idx[u['calibration_full_key']][u['calibration_full_rows']].copy(),
                    half_0=idx[u['calibration_half_key']][u['calibration_half_0_rows']].copy(),
                    half_1=idx[u['calibration_half_key']][u['calibration_half_1_rows']].copy(),
                    test=idx[u['test_key']][u['test_rows']].copy(),
                    sources={s:self.indices[s]['source_full'].copy() for s in u['source_sessions']})

def require_enabled(protocol,runtime,key):
    if not isinstance(runtime,dict) or runtime.get(key) is not True:
        raise PermissionError(f'Execution stage disabled: {key}')
    require(runtime.get('protocol_config_sha256')==protocol.config_sha256,'Runtime not bound to frozen v0.8 config')
    require(runtime.get('data_origin') in ('synthetic_fixture','published_DB6'),'Explicit data origin required')

def validate_index_contract(protocol):
    counts={};pairs={};test_hashes={}
    for u in protocol.units:
        parts=protocol.rows(u['unit']);b=u['budget_seconds']
        require(b in BUDGETS and u['calibration_rep'] in CAL_REPS,'Budget/repetition outside frozen design')
        c,h0,h1,t=[parts[k] for k in ('calibration','half_0','half_1','test')]
        require((len(c),len(h0),len(h1),len(t))==((112,42,42,336) if b==1 else (252,112,112,336)),
                'Window contract mismatch')
        require(set(c[:,3])=={u['calibration_rep']} and set(t[:,3])==set(TEST_REPS),'Target repetition mixing')
        require(rows_digest(c)==u['calibration_window_rows_sha256']
                and rows_digest(t)==u['test_window_rows_sha256'],'Frozen row key mismatch')
        counts[(u['subject'],b)]=counts.get((u['subject'],b),0)+1
        pairs.setdefault(u['pair_id'],{})[b]=c
        test_hashes.setdefault(u['target_session'],set()).add(rows_digest(t))
        for a,z in ((c,t),(h0,h1)):
            require(not np.any((a[:,0,None]<z[None,:,1]) & (z[None,:,0]<a[:,1,None])),
                    'Shared published samples')
    require(len(counts)==20 and set(counts.values())=={18},'Need 18 units per subject per budget')
    require(len(pairs)==180 and all(set(v)=={1,2} and set(map(tuple,v[1]))<=set(map(tuple,v[2]))
                for v in pairs.values()),'Broken paired calibration nesting')
    require(len(test_hashes)==60 and all(len(h)==1 for h in test_hashes.values()),'Common test changed')
    return dict(units=360,units_per_budget=180,paired_units=180,subjects=10,target_sessions=60,
                index_sessions=98,all_pairs_nested=True,all_common_tests_identical=True)
