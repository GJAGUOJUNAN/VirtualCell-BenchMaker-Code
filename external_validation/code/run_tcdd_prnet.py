"""Native PRnet with actual structure/dose and unpaired lineage-matched controls."""
from dispatch_tcdd_native import run


def adapt(source):
    start=source.index("chemfile=R/(")
    stop=source.index('  features={s:encode(s)',start)
    source=source[:start]+"""chemical=json.loads((F.parents[1]/'assets/TCDD2022/chemical_provenance.json').read_text());smiles=chemical[0]['embedding_smiles']
  def encode(s):
   if s=='control':return np.zeros(1024,np.float32)
   assert str(s).startswith('TCDD_');dose=float(str(s).split('_',1)[1])
   return scope['Drug_dose_encoder']([smiles],[dose],num_Bits=1024,comb_num=1)[0].astype(np.float32)
"""+source[stop:]
    old="groups=tr['group'].astype(str);first={}"
    assert source.count(old)==1
    source=source.replace(old,"groups=np.repeat('hepatocyte',len(tr['x']));first={}")
    return source


if __name__=='__main__':
    run('PRnet','prnet','prnet_native_cpu_trial_v3.py',adapt,
        'Input only: true PubChemTCDD molecule and actual mg/kg doses through unchanged native Drug_dose_encoder. Actual hepatocyte lineage is the control-matching context; mouse IDs remain biological split/evaluation units. Native training source/target cell pairing uses different animals and does NOT assert paired-animal observations. Frozen first-control-per-context construction,PGM/GUSS,noise,sampling,architecture,optimizer/scheduler,100 epochs and inherited candidate2LR retained.')
