"""Native chemCPA on genuine TCDD descriptors and numeric observed mg/kg doses."""
from dispatch_tcdd_native import run


def adapt(source):
    source=source.replace("+'_initseed_v2'",'')
    start=source.index("requested=list(map(str,panel['roles']['test']['labels']));")
    stop=source.index('  def construct(device):',start)
    source=source[:start]+"""requested=list(map(str,panel['roles']['test']['labels']));names=['tcdd'];asset=F.parents[1]/'assets/TCDD2022/tcdd_embedding.npz';descriptor=np.stack([read(asset)['tcdd']]);assert descriptor.shape==(1,178) and np.isfinite(descriptor).all()
  def encode(labels,device):
   matrix=np.zeros((len(labels),1),np.float32)
   for i,label in enumerate(labels):
    if label=='control':continue
    assert str(label).startswith('TCDD_');matrix[i,0]=float(str(label).split('_',1)[1])
   return torch.tensor(matrix,device=device)
"""+source[stop:]
    return source


if __name__=='__main__':
    run('chemCPA','chemcpa','chemcpa_native_cpu_trial_v2.py',adapt,
        'Input only: one true TCDD molecule, actual mg/kg doses and fresh native CMonge178D RDKit descriptor. Not the published chemCPA embedding checkpoint. Unchanged native ComPert, continuous doser, Gaussian/adversarial objectives, exact Lightning method AST, counted alternating optimizer steps, candidate2LR and201 epochs/budget.')
