"""The original three genetic-task baseline definitions, without training."""
import numpy as np

def predict(candidate,label,validation,d,tr,val,q):
 base=val['x'][val['label']=='control'] if validation else q['x']
 ctrl=tr['x'][tr['label']=='control'];base=base if len(base) else ctrl
 assert len(base)
 if candidate==0:return base.copy()
 mask=tr['label'].astype(str)==str(label)
 if mask.any():
  target=tr['x'][mask].astype(np.float64).mean(0)
  return target.astype(np.float32)[None] if candidate==1 else np.maximum(0,base+target-ctrl.astype(np.float64).mean(0)).astype(np.float32)
 atoms=str(label).lower().split('+');known=np.char.lower(tr['label'].astype(str))
 assert len(atoms)>1 and all(np.any(known==atom) for atom in atoms)
 anchor=base.astype(np.float64).mean(0) if d=='D036' else ctrl.astype(np.float64).mean(0)
 delta=sum(tr['x'][known==a].astype(np.float64).mean(0)-anchor for a in atoms)
 return np.maximum(0,base+delta*(1 if candidate==1 else .5)).astype(np.float32)
