"""Native CMonge RDKit+dose contexts, real TCDD structure and physical dose units."""
from dispatch_tcdd_native import run


def adapt(source):
    source=source.replace("+'_sync_v3'",'')
    start=source.index('  def cond(s):')
    stop=source.index('  tl=np.array',start)
    source=source[:start]+"""  def cond(s):
   if s=='control':return 'control'
   return 'tcdd-'+str(int(round(1000*float(str(s).split('_',1)[1]))))
"""+source[stop:]
    start=source.index("  if d=='D015':",source.index('  data=Data()'))
    stop=source.index('  cfg=DotMap',start)
    source=source[:start]+"""  embedding_path=F.parents[1]/'assets/TCDD2022/tcdd_embedding.npz'
  z=read(embedding_path);vector=z['tcdd'];assert vector.shape==(178,);path=out/'rdkit'
  pd.DataFrame([dict(drug='tcdd',smile='',**{'latent_'+str(i):float(v) for i,v in enumerate(vector)})]).to_csv(path,index=False)
  embedding=dict(name='rdkit',checkpoint=True,smile_path=str(path),drug_to_smile_path=str(path),model_dir=str(out),dose_split=True)
"""+source[stop:]
    old="dim_cond=contexts*nfeatures,dim_cond_map=[32],embed_cond_equal=True,context_entity_bonds=[(i*nfeatures,(i+1)*nfeatures) for i in range(contexts)]"
    assert source.count(old)==1
    source=source.replace(old,"dim_cond=179,dim_cond_map=[32,1],embed_cond_equal=False,context_entity_bonds=[(0,178),(178,179)]")
    return source


if __name__=='__main__':
    run('CMonge','cmonge','cmonge_native_trial_v3.py',adapt,
        'Native RDKitEmbedding dose_split=True. Real TCDD178D reference-standardized RDKit vector plus native log(integer dose); actual mg/kg converted to micrograms/kg for the integer-dose API. Native separate drug32/dose1 modality maps and bonds per documented non-shared context branch. Hidden64x4, losses, optimizer, inherited LR,512 batch,10000 iterations, synchronized budget clock unchanged; no new HPO.')
