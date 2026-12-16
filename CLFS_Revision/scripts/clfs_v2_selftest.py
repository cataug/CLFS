#!/usr/bin/env python3
import os,tempfile
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from clfs_v2_core import exact,graph_rank,matrix_score,metrics
from clfs_v2 import manual_arff,preprocess,cuda_available

def main():
    rng=np.random.default_rng(42);x=rng.random((100,25));x[x<.8]=0;s=sp.csr_matrix(x);cfg={'method':'clfs','landmarks':20,'rank':8,'k0':4,'kmax':12,'seed':2}
    a=exact(x,1.,'cpu',True);b=exact(s,1.,'cpu');err=np.nanmax(abs(a['scores']-b['scores']));assert err<1e-10,err;print('PASS dense vs block CSR',err,flush=True)
    for m in ('anchor','nystrom','clfs','clfs_nonnegative','bipartite_adapt','gravity_adapt'):
        r=graph_rank(s,cfg|{'method':m},cert=True);e=matrix_score(x,r['W']);err=np.nanmax(abs(r['scores']-e['scores']));assert err<1e-9,(m,err);print('PASS implicit vs explicit',m,err,flush=True)
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'s.arff';p.write_text('@relation s\n@attribute a numeric\n@attribute b numeric\n@attribute class {yes,no}\n@data\n{0 2,2 no}\n{1 3,2 yes}\n');X,y=manual_arff(p,'class',set());assert sp.issparse(X) and X.shape==(2,2) and list(y)==['no','yes'];assert np.array_equal(X.toarray(),[[2,0],[0,3]])
        p.write_text("@relation s\n@attribute a numeric\n@attribute b {'red','blue'}\n@attribute class {yes,no}\n@data\n1,red,yes\n?,blue,no\n");X,y=manual_arff(p,'class',set());A,_=preprocess(X);assert A.shape==(2,3) and np.isfinite(A.toarray() if sp.issparse(A) else A).all();print('PASS ARFF sparse and mixed',flush=True)
    if cuda_available():
        ac=exact(x,1.,'cuda');assert np.allclose(ac['scores'],a['scores'],atol=1e-9,equal_nan=True);r=graph_rank(x,cfg,'cuda',cert=True);e=matrix_score(x,r['W']);assert np.allclose(r['scores'],e['scores'],atol=1e-9,equal_nan=True);print('PASS CUDA block and CSR factor',flush=True)
    else: print('CUDA not available: CPU selftest complete; CUDA has NOT been tested on this machine',flush=True)
    print('SELFTEST PASSED',flush=True)
if __name__=='__main__':main()
