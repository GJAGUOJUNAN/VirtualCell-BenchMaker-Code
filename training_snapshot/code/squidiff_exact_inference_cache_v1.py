"""CPU inference-only common-subexpression cache. Native files, sampling and RNG are untouched."""
from collections import OrderedDict
import torch

class ExactSquidiffInferenceCache:
 def __init__(self,model,max_bytes=8*1024**3):
  assert type(model).__name__=='MLPModel' and type(model).__module__=='Squidiff.MLPModel'
  assert model.hidden_sizes==2048 and len(model.mlp_blocks)==3
  self.model=model;self.max_bytes=max_bytes;self.cache=OrderedDict();self.last={};self.saved=[];self.bytes=0;self.peak_bytes=0;self.hits=0;self.misses=0;self.calls=0;self.checked_equal_inputs=0
 def signature(self):return tuple((p.data_ptr(),p._version) for p in list(self.model.parameters())+list(self.model.buffers()))
 def __enter__(self):
  assert not self.model.training and not torch.is_grad_enabled()
  self.versions=self.signature();self.original_forward=self.model.forward
  def forward(*args,**kwargs):
   assert not self.model.training and not torch.is_grad_enabled() and self.signature()==self.versions
   t=args[1] if len(args)>1 else kwargs['timesteps'];assert t.device.type=='cpu' and t.ndim==1 and len(t)>0
   assert torch.equal(t,t[0].expand_as(t))
   self.key=(int(t[0]),len(t),str(t.dtype),str(t.device));self.calls+=1
   return self.original_forward(*args,**kwargs)
  self.model.forward=forward
  targets=[('time_embed',self.model.time_embed,'time')]
  for i,b in enumerate(self.model.mlp_blocks):targets.extend([(str(i)+'.time_dense',b.time_dense,'time'),(str(i)+'.zsem_dense',b.zsem_dense,'condition')])
  for name,module,kind in targets:
   original=module.forward;self.saved.append((module,original))
   def cached(x,_name=name,_module=module,_kind=kind,_original=original):
    assert not _module.training and not torch.is_grad_enabled() and x.device.type=='cpu'
    if _kind=='condition':
     old=self.last.get(_name)
     if old is not None and old[0] is x and old[1]==x._version:
      self.hits+=1;return old[2].clone()
     y=_original(x);self.last[_name]=(x,x._version,y.detach().clone());self.misses+=1;return y
    key=(_name,self.key,tuple(x.shape),str(x.dtype),str(x.device))
    old=self.cache.get(key)
    if old is not None:
     assert torch.equal(x,old[0]),'Time-only cache input changed; refuse reuse'
     self.checked_equal_inputs+=1;self.hits+=1;self.cache.move_to_end(key);return old[1].clone()
    y=_original(x);entry=(x.detach().clone(),y.detach().clone());size=sum(v.numel()*v.element_size() for v in entry)
    while self.cache and self.bytes+size>self.max_bytes:
     _,evicted=self.cache.popitem(last=False);self.bytes-=sum(v.numel()*v.element_size() for v in evicted)
    if size<=self.max_bytes:self.cache[key]=entry;self.bytes+=size;self.peak_bytes=max(self.peak_bytes,self.bytes)
    self.misses+=1;return y
   module.forward=cached
  return self
 def __exit__(self,*unused):
  self.model.forward=self.original_forward
  for module,original in self.saved:module.forward=original
  self.cache.clear();self.last.clear();self.bytes=0
