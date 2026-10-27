import json, sys
from safetensors import safe_open
import torch
d=r'E:\Develop\Projects\dollama\models\anima\golden_a2\anima_io.safetensors'
out=[]
with safe_open(d,'pt') as f:
    keys=list(f.keys())
    tf=[k for k in keys if '_tfbf16_' in k]
    print('n_keys',len(keys),'tfbf16 keys',len(tf))
    for N in (0,15,25,27):
        a=f.get_tensor(f'dit_b{N}_out_f32').double().flatten()
        k=f'dit_b{N}_tfbf16_out_f32'
        if k not in keys: print(N,'MISSING');continue
        b=f.get_tensor(k).double().flatten()
        diff=(a-b).abs(); 
        r=dict(block=N,shape=list(f.get_tensor(k).shape),max_abs=diff.max().item(),ref_absmax=a.abs().max().item(),
          rel_max=diff.max().item()/a.abs().max().item(),rel_l2=(torch.linalg.norm(a-b)/torch.linalg.norm(a)).item(),
          cos=(torch.dot(a,b)/(torch.linalg.norm(a)*torch.linalg.norm(b))).item(),mean_abs=diff.mean().item(),nan=bool(torch.isnan(b).any()))
        print(json.dumps(r)); out.append(r)
json.dump(out,open(r'E:\Develop\dollama-runs\anima-a2\a0p\health.json','w'),indent=1)
