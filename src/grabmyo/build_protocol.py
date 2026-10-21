"""Deterministic GRABMyo index generation, without manuscript audit dependencies."""
import numpy as np
FS=2048
WINDOW=512
CLASSES=tuple(range(1,17))
DAYS={1:1,2:8,3:29}
W2=np.array([(35*k*2+15)//30 for k in range(16)],dtype=np.int64)

def grid(start,length,label,rep,block=-1):
    # 50ms = 512/5 samples. Round each ideal location independently to nearest
    # integer (half up). Avoid cumulative drift from a fixed 102-sample hop.
    k=np.arange((length-WINDOW)*5//512+1,dtype=np.int64)
    offset=(1024*k+5)//10
    return np.array([(int(start+x),int(start+x+WINDOW),label,rep,block) for x in offset],dtype=np.int64)

def center(seconds):
    n=FS*seconds;start=(10240-n)//2;return start,n

def make_tables(target):
    source=np.concatenate([grid(*center(1),c,r) for c in CLASSES for r in range(1,8)])
    result={'source_full':source}
    if target:
        result['test_full']=source[source[:,3]>=4]
        for seconds in (1,2):
            start,n=center(seconds)
            result[f'calibration_full_{seconds}s']=np.concatenate([grid(start,n,c,r) for c in CLASSES for r in (1,2,3)])
            result[f'calibration_half_{seconds}s']=np.concatenate([grid(start+half*n//2,n//2,c,r,half) for c in CLASSES for r in (1,2,3) for half in (0,1)])
    return result

def check_indices(tables):
    source=tables['source_full'];assert source.shape==(1792,5)
    for c in CLASSES:
        for r in range(1,8):
            z=source[(source[:,2]==c)&(source[:,3]==r)]
            assert len(z)==16 and z[0,0]==4096 and z[-1,1]==6144
            assert np.array_equal(z[:,0]-4096,np.floor(np.arange(16)*FS*.05+.5).astype(int))
    if 'test_full' not in tables:return
    assert tables['test_full'].shape==(1024,5) and set(tables['test_full'][:,3])=={4,5,6,7}
    for seconds in (1,2):
        full=tables[f'calibration_full_{seconds}s'];halves=tables[f'calibration_half_{seconds}s']
        expected=16 if seconds==1 else 36;perhalf=6 if seconds==1 else 16
        assert full.shape==(16*3*expected,5) and halves.shape==(16*3*2*perhalf,5)
        assert set(full[:,3])=={1,2,3}
        for c in CLASSES:
            for r in (1,2,3):
                z=full[(full[:,2]==c)&(full[:,3]==r)]
                half=halves[(halves[:,2]==c)&(halves[:,3]==r)]
                a=half[half[:,4]==0];b=half[half[:,4]==1]
                assert a[:,1].max()<=b[:,0].min()
                assert set(map(tuple,half[:,:4])).issubset(set(map(tuple,z[:,:4])))
                # Independent sample-set check within each physical record.
                assert set(np.concatenate([np.arange(i,j) for i,j in a[:,:2]])).isdisjoint(set(np.concatenate([np.arange(i,j) for i,j in b[:,:2]])))
                if seconds==2:
                    one=tables['calibration_full_1s'];one=one[(one[:,2]==c)&(one[:,3]==r)]
                    np.testing.assert_array_equal(z[10:26],one)
                    assert len(set(W2.tolist()))==16 and W2[0]==0 and W2[-1]==35
                    assert z[W2].shape==(16,5)
    # Calibration/test records differ by trial, irrespective of reused local row numbers.
    assert set(map(tuple,tables['calibration_full_2s'][:,2:4])).isdisjoint(set(map(tuple,tables['test_full'][:,2:4])))
