"""Restyle existing external panels with shared colours and lower-case letters."""
import importlib.util,re,sys,ast
from matplotlib.colors import FuncNorm
from common_v2 import *

DETAILS={
24:('external_validation/figures/plot_ev01.py','Jerber donors and pools',4,'Five models;12 test donors sharing3 pools. All15 cohort seed ratios exceed baseline. Within-donor medians, actual process wall time and recorded RSS retain their original definitions. The observed finite-run frontier is limited to the five model medians; baseline time is unrecorded. Observed-stage prediction on new donors is not an unseen-stage test.'),
25:('external_validation/figures/plot_ev02.py','TCDD mouse response models',5,'Seven response models,63 fits,15 treated mice and3 shared vehicle animals. Three rotating folds share training and validation roles. CPA,scPILOT andscVIDR meet the existing numerical rule; the TCDD study was used in scVIDR development. Restored CellOT,PRnet andchemCPA inference uses original validation-selected weights without optimizer updates. Their missing original training time/RSS stays missing. Native and recovered inference intervals have different output-I/O scope; no hardware-normalized efficiency ranking is made.'),
26:('external_validation/figures/plot_ev03.py','TCDD seen-condition generators',4,'D-SPIN andscDiffusion retain18 fits on the same15 treated test mice and3 shared vehicles. Both satisfy the frozen all-three-seed>1% aggregate rule. Paired mouse error ratios and observed-dose medians preserve all animals and doses. This is seen-condition distribution generation, not unseen-intervention causal GRN validation. Actual CPU/NPU intervals are distinct native implementations; no cross-hardware efficiency inference is added.'),
27:('external_validation/figures/plot_ev04.py','Paired human donor response',4,'Six paired Fergusson donors and eight source-defined cell types. CRISP contributes nine new fits; earlier CMonge is unchanged context and is not counted among147 new fits. Both fail the all-seed advantage rule. Earlier CMonge outcomes were known before CRISP; scGPT pretraining overlap is unknown. The full native feature encoding charge, CPU head interval, separate host processes and NPU allocator peak retain their original scopes. Cells and rotating folds do not increase donor count.'),
28:('external_validation/genetic_followup_20261203/figures/plot_EVG01.py','Atlas genetic response',4,'All18 native fits for six models on eight held-out mice, eight targets and one Flexpool. No model meets the frozen aggregate advantage rule. Cohort ratios, mouse medians and target medians retain distinct aggregation. Notch4* is a genuine intervention whose transcript is absent from the source features. Seed ranges are computational variation; mice are biological test units.'),
29:('external_validation/genetic_followup_20261203/figures/plot_EVG02.py','Atlas measured accuracy and cost',3,'Actual cohort ratios, process wall time, native component intervals and host/NPU memory for all18 fits. The recorded four-candidate baseline portfolio is included with its measured cost. It has lower error and elapsed cost than all six model medians on this panel. Finite-run nondominance is restricted to these observations. Parent RSS and allocated tensors are not total machine/HBM use; no energy or price was measured.'),
30:('external_validation/native_completion_20261204/figures/plot_EVN02_MAP.py','MAP fixed-budget adaptation',4,'Four complete cell-line holdouts, eight culture plates, two known compounds at24h and12 native fits. All fits stop at the inherited1800s CPU budget with an unconverged newly initialized head,2–4 epochs and7–18 updates. Cold preparation bookkeeping charges are separated from actual feature/cache access, optimizer updates and observed launch wall. This does not estimate a fully trained model ceiling, unseen-drug transfer or independent human-donor validation.'),
31:('external_validation/native_completion_20261204/figures/plot_EVN01_CellOracle.py','Exploratory CellOracle all-GEO cohort',4,'Exploratory only, excluded from primary acceptance and primary advantage counts. Twelve all-GEO fits retain the exact13.68–14.82% aggregate seed gains; two of four mutant libraries improve and two worsen in every seed. Original-study low-yield excluded libraries remain in the deposited cohort and are marked/shaded. Exact final author WT inclusion and the adequacy of only two retained KO await unresolved review. Native Tcf4=0 approximates long-TCF4-isoform disruption; numerical suffixes are conservative blocks, not verified sibling pairs. No sample was filtered or refitted after scoring.')}

def ratio_norm(vmin,vmax):
    neg=-np.log2(vmin);pos=np.log2(vmax)
    def forward(v):
        z=np.log2(v);return np.where(z<0,z/neg,z/pos)
    def inverse(z):return 2.**np.where(z<0,z*neg,z*pos)
    return FuncNorm((forward,inverse),vmin=vmin,vmax=vmax)

def main(number):
    path,title,panels,caption=DETAILS[number];source=REPO/path;stage=OUT/'detail_sources'/str(number);stage.mkdir(parents=True,exist_ok=True)
    code=source.read_text(encoding='utf-8');(stage/'original_renderer.py').write_text(code,encoding='utf-8')
    # These replacements change visual style only, not values or aggregation.
    code=code.replace("cmap='YlOrRd'","cmap=SHARED_RATIO").replace('norm=LogNorm(vmin=low,vmax=high)','norm=ratio_norm(vmin=low,vmax=high)')
    code=code.replace("['#326D8B','#F7F8F8','#AE4F63']","[SHARED_GOOD,'#FAFAF8',SHARED_BAD]")
    code=code.replace("['#247F91', '#F7F8F6', '#BA5A4E']","[SHARED_GOOD, '#FAFAF8', SHARED_BAD]")
    if globals().get('VISUAL_REFRESH'):
        class PaletteOnly(ast.NodeTransformer):
            def visit_Assign(self,node):
                if any(isinstance(t,ast.Name) and t.id in ['colors','COLORS'] for t in node.targets) and 'MODEL_COLORS' in ast.unparse(node.value) and 'literal_eval' in ast.unparse(node.value):
                    node.value=ast.Call(func=ast.Name(id='dict',ctx=ast.Load()),args=[ast.Name(id='SHARED_MODEL_COLORS',ctx=ast.Load())],keywords=[])
                return self.generic_visit(node)
        code=ast.unparse(ast.fix_missing_locations(PaletteOnly().visit(ast.parse(code))))
    (stage/'restyled_renderer.py').write_text(code,encoding='utf-8')
    original_multipanel=cns.multipanel
    original_panel=cns.multipanel.panel
    def lower_panel(self,label=None,*args,**kwargs):
        if isinstance(label,str):label=label.lower()
        if isinstance(kwargs.get('below'),str):kwargs['below']=kwargs['below'].lower()
        if globals().get('VISUAL_REFRESH'):
            kwargs['pad_left']=max(kwargs.get('pad_left') or 0,14);kwargs['pad_top']=max(kwargs.get('pad_top') or 0,18)
        return original_panel(self,label,*args,**kwargs)
    if globals().get('VISUAL_REFRESH'):
        from supplement_visual_style import ExternalPanels
        cns.multipanel=ExternalPanels
    else:cns.multipanel.panel=lower_panel
    sys.path.insert(0,str(source.parent))
    if number in [30,31]:sys.path.insert(0,str(REPO/'external_validation/genetic_followup_20261203/figures'))
    if number in [28,29,30,31]:
        import common_plot
        common_plot.OUT=stage;common_plot.style=style;common_plot.CMAP=RATIO;common_plot.COLORS=COLORS
        def exporter(fig,*args,**kwargs):save(fig,number,'external_'+str(number),title,'Existing external-study detail with its unchanged scope.',caption,panels,False)
        common_plot.save=exporter
        if number in [30,31]:
            import common_completion
            common_completion.OUT=stage;common_completion.style=style;common_completion.CMAP=RATIO;common_completion.save=exporter;common_completion.COLORS=COLORS
    namespace={'__file__':str(source),'__name__':'external_detail','SHARED_RATIO':RATIO,'SHARED_GOOD':GOOD,'SHARED_BAD':BAD,'ratio_norm':ratio_norm,'SHARED_MODEL_COLORS':COLORS}
    exec(compile(code,str(source),'exec'),namespace);namespace['OUT']=stage
    if number<28:
        original_save=cns.savefig;done=[False]
        def exporter(path,*args,**kwargs):
            if Path(path).suffix.lower()=='.pdf' and not done[0]:
                done[0]=True;cns.savefig=original_save
                save(kwargs['fig'],number,'external_'+str(number),title,'Existing external-study detail with its unchanged scope.',caption,panels,False)
                cns.savefig=exporter
        cns.savefig=exporter
    oldargv=sys.argv;sys.argv=[str(source)]
    try:namespace['main']()
    finally:
        sys.argv=oldargv;cns.multipanel=original_multipanel;cns.multipanel.panel=original_panel
        if number<28:cns.savefig=original_save
    # Record the already-frozen score tables and native renderer provenance.
    for p in (source.parent/'source_data').glob('*.csv'):read(p)
    record=OUT/'inputs_used.json';items=json.loads(record.read_text(encoding='utf-8'));items[source.relative_to(REPO).as_posix()]=sha(source);record.write_text(json.dumps(items,indent=2),encoding='utf-8')

if __name__=='__main__':main(int(sys.argv[1]))
