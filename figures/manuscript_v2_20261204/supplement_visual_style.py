"""Readable supplemental geometry using the approved main-figure visual language."""
import re,textwrap
import matplotlib
from matplotlib.colors import to_hex
from common_v2 import *
import common_v2 as base
from main_visual_style import COLORS,TASK_COLORS,INK,MUTED,GOOD,BAD,PURPLE,style

CURRENT=None
OUTPUT_NUMBER=None
ORDER=[1,20,21,22,23,36,43,42,41,39,24,25,26,27,28,29,30,31,40,32,33,34,37,2,3,19,38]
RENUMBER={old:i+1 for i,old in enumerate(ORDER)}
def output_number():return OUTPUT_NUMBER or RENUMBER.get(CURRENT,CURRENT)
def main_group(n):return 2 if n<=5 else 3 if n<=9 else 4 if n<=18 else 5 if n<=24 else 6
RATIO=LinearSegmentedColormap.from_list('supp_relative_error',[GOOD,'#FCFCFA',BAD]);RATIO.set_bad(MISSING)
GAP=RATIO.reversed();GAP.set_bad(MISSING)
HEIGHTS={1:260,2:150,19:250,20:225,21:280,22:245,23:175,32:225,33:280,34:250,35:260,36:260,37:235,38:270,39:280,40:280,41:240,42:270,43:250}
HEIGHTS.update({24:240,25:275,26:240,27:265,28:255,29:235,30:245,31:240})
TITLES={1:'Complete original and strong baseline references',2:'Genetic direction: top 10% sensitivity',3:'Measured memory and record coverage',19:'Pareto-optimal models across tasks and budgets',20:'All genetic perturbation seeds',21:'All chemical / stimulus seeds',22:'All dynamics seeds',23:'All regulatory seeds',24:'Jerber: independent donor and pool evidence',25:'TCDD: external mouse-response evidence',26:'TCDD: seen-condition generators',27:'Fergusson: paired human-donor response',28:'Atlas: external genetic response',29:'Atlas: measured prediction and resources',30:'MAP: fixed-budget cell-line adaptation',31:'CellOracle: exploratory all-GEO evidence',32:'Response genes: top 10% sensitivity',33:'Hallmark RNA programs and measurement coverage',34:'Every recorded expression-change correlation',35:'Complete strong-baseline performance matrices',36:'Complete seed and budget agreement',37:'Genetic expression error and direction',38:'Complete measured computation and native trade-offs',39:'Complete external evidence and assessment status',40:'All response endpoints and eligible-program scores',41:'D065: complete donor-resolved evidence',42:'Complete dataset-dependent ranking evidence',43:'All computational seeds for the 14 model–dataset combinations with consistent improvement'}

def set_current(n):
    global CURRENT;CURRENT=int(n)

def figure(height,title):
    h=HEIGHTS.get(CURRENT,230 if CURRENT and 4<=CURRENT<=18 else height)
    n=output_number();fig=cns.figure(180,h,unit='mm');fig.text(.5,.99,'S'+str(n)+' | '+TITLES.get(CURRENT,title),ha='center',va='top',fontsize=14,fontweight='bold',color=INK);fig.text(.5,.958,'Supporting Fig. '+str(main_group(n)),ha='center',fontsize=9,color=MUTED);return fig

def axis(fig,rect,letter,title):
    rect=list(rect)
    if CURRENT==1:
        k=ord(letter)-97;row=k//2;rect=[.135+(k%2)*.48,[.76,.49,.27,.075][row],.35,[.15,.18,.14,.12][row]]
    elif CURRENT==33:rect={'a':[.20,.69,.74,.22],'b':[.20,.17,.74,.43]}.get(letter,rect)
    elif CURRENT==40:rect={'a':[.16,.79,.31,.12],'b':[.64,.79,.30,.12],'c':[.20,.49,.74,.215],'d':[.20,.17,.74,.20]}.get(letter,rect)
    elif CURRENT==39:rect={'a':[.10,.75,.84,.17],'b':[.23,.31,.69,.38],'c':[.16,.09,.74,.065]}.get(letter,rect)
    titles={'The same90 conditions across budgets':'Paired budget states','Every model: counts of datasets in each agreement state':'All models: dataset agreement counts','All50 Hallmark sets: source-backed eligibility':'Eligibility across all 50 Hallmark gene sets','Every eligible program, model and budget':'Every eligible model / program / budget','What each endpoint-matrix cell means':'Endpoint key','All116 comparisons: two different outcomes':'All 116 outcome combinations','Complete endpoint map: every model–dataset–budget combination':'Every response-endpoint comparison','Eligible functional programs: model / baseline change-score MSE':'Every eligible program comparison'}
    title=titles.get(title,title)
    width=max(16,int(rect[2]*80))
    if len(title)>width:title=textwrap.fill(title,width=width)
    ax=fig.add_axes(rect);offset=-19/(fig.get_size_inches()[0]*72*rect[2]);ax.text(offset,1.075,letter,transform=ax.transAxes,fontsize=16,fontweight='bold',color=INK)
    ax.set_title(title,loc='left',fontsize=11.5,pad=17,color=INK);ax.spines[['top','right']].set_visible(False);return ax

def matrix(ax,values,rows,cols,cmap=RATIO,norm=None,annotate=False,fmt=None,fontsize=9,missing='—'):
    return base.matrix(ax,values,rows,cols,cmap=cmap,norm=norm,annotate=annotate,fmt=fmt,fontsize=max(9,fontsize),missing=missing)

def ratio_matrix(ax,frame,rows,cols,annotate=True,upper=6,fontsize=9):
    vals=frame.reindex(index=rows,columns=cols).to_numpy(dtype=float);norm=TwoSlopeNorm(vmin=-1,vcenter=0,vmax=upper)
    mesh=matrix(ax,np.log2(vals),rows,cols,norm=norm,annotate=False)
    if annotate:
        for i in range(len(rows)):
            for j in range(len(cols)):
                v=vals[i,j]
                if np.isfinite(v):
                    s=f'{v:.2g}' if v<100 else f'{v:.0f}' if v<1000 else f'{v/1000:.0f}k'
                    if CURRENT==33 and 0<v<.01:
                        mantissa,exponent=f'{v:.0e}'.split('e');s=f'{mantissa}e{int(exponent)}'
                    if s.startswith('0.'):s=s[1:]
                    tone=norm(np.log2(v));ax.text(j+.5,i+.53,s,ha='center',va='center',fontsize=max(9,fontsize),color='white' if tone<.12 or tone>.88 else INK)
    return mesh

def color_models(ax,models):
    for t,m in zip(ax.get_yticklabels(),models):t.set_color(COLORS[m]);t.set_fontweight('bold')

def colorbar(fig,mesh,rect,label,ticks=None,labels=None):
    if CURRENT==23:rect=[rect[0],.10,rect[2],rect[3]]
    if CURRENT==33:rect=[.34,.075,.50,.011]
    if CURRENT==40:rect=[.31,.074,.54,.011]
    if CURRENT==39:rect=[.30,.24,.56,.009];label='Median seed MSE / strong baseline'
    substitutions={'Seed-mean MSE / strong baseline (log2 colour; numbers retain full magnitude)':'MSE / strong baseline (log2 colour)','Seed-mean program-change MSE / strong baseline':'Program-change MSE / baseline','Recorded delta-profile Pearson correlation':'Saved change-profile Pearson coefficient','Seed-mean program error ratio; grey = unscorable / no eligible program':'Program error ratio; grey = unscorable'}
    label=substitutions.get(label,label)
    if len(label)>68:label=textwrap.fill(label,62)
    cb=base.colorbar(fig,mesh,rect,label,ticks,labels);cb.ax.tick_params(labelsize=9);cb.set_label(label,fontsize=9,labelpad=4);return cb

def foot(fig,text,y=.018):
    text=_clean(text)
    if CURRENT==23:text='All 48 seed-level MSE ratios; validation-selected baselines on D055 and D060.';y=max(y,.033)
    if CURRENT==2:text='Top 10% observed-response genes; 102 seed-level genetic perturbation summaries.';y=max(y,.04)
    if CURRENT==33 and text.startswith('P01'):text='P01–P50: Hallmark identifiers; full names and all 804 seed-level scores are in the source data.'
    if CURRENT==1:text='Column halves: 12 h, then 30 min. Leading zeros omitted in cells; complete values are source data.'
    if CURRENT==32 and 'Quadrants:' in text:text='Cell quadrants: MSE / recall / direction / amplitude; see S19. All 116 cases remain.'
    if len(text)>110:text=textwrap.fill(text,105)
    fig.text(.5,max(y,.022),text,ha='center',va='center',fontsize=9,color=MUTED)

def log_axis(ax,values,label):
    vals=np.asarray(values,dtype=float);vals=vals[np.isfinite(vals)&(vals>0)]
    ax.set_xscale('log');ax.set_xlim(min(.7,vals.min()*.8),max(1.3,vals.max()*1.2));ax.axvline(1,lw=.8,ls='--',color=MUTED);ax.minorticks_off();ax.set_xlabel(label,fontsize=10)

def _clean(text):
    text=base.clean_text(text)
    # Update references to the accepted six-question main narrative.
    text=text.replace('as defined in Figure9','as defined in S40').replace('as Figure9','as S40')
    text=re.sub(r'\bS(\d+)\b',lambda m:'S'+str(RENUMBER.get(int(m[1]),int(m[1]))),text)
    text=text.replace('S2–23','S2–S5')
    text=re.sub(r'\bFigure\s*([4-9])\b',lambda m:'Figure '+str({4:3,5:3,6:5,7:6,8:4,9:5}[int(m[1])]),text)
    return (text
        .replace('fair-condition NA','incomplete evaluation (cNA)')
        .replace('conditional NA','incomplete evaluation (cNA)')
        .replace('Filled circle: 12 h; open triangle: 30 min','Circle: 12 h; triangle: 30 min')
        .replace('Missing fields blank; recorded zeros retained','Missing stays blank; zeros retained'))

class ExternalPanels:
    """Explicit physical geometry for the existing native external renderers.

    Uses cns.figure and public Matplotlib axes. Only panel placement is replaced;
    all native score transformations and plotted artists are retained.
    """
    def __init__(self,*args,title='',**kwargs):
        self.fig=figure(240,title);self.axes={}
    def panel(self,label=None,*args,**kwargs):
        k=len(self.axes);label=(label or chr(97+k)).lower()
        rects=[[.14,.62,.33,.23],[.66,.62,.28,.23],[.14,.22,.33,.24],[.66,.22,.28,.24]]
        if CURRENT==24:rects=[[.10,.64,.37,.22],[.66,.64,.28,.22],[.16,.20,.31,.28],[.67,.20,.27,.28]]
        if CURRENT==25:rects=[[.10,.71,.37,.17],[.66,.71,.28,.17],[.16,.29,.31,.29],[.67,.40,.27,.18],[.14,.055,.80,.13]]
        if CURRENT==27:rects=[[.09,.66,.40,.22],[.68,.66,.26,.22],[.13,.25,.36,.22],[.65,.25,.26,.22]]
        if CURRENT==28:rects=[[.15,.65,.33,.22],[.67,.65,.27,.22],[.16,.25,.32,.24],[.67,.25,.27,.24]]
        if CURRENT==29:rects=[[.14,.61,.78,.25],[.14,.22,.34,.23],[.65,.22,.29,.23]]
        if CURRENT==30:rects=[[.14,.64,.33,.23],[.66,.64,.28,.23],[.14,.20,.33,.22],[.66,.20,.25,.22]]
        ax=self.fig.add_axes(rects[k]);self.axes[label]=ax
        self.fig.text(rects[k][0]-.045,rects[k][1]+rects[k][3]+.043,label,fontsize=16,fontweight='bold',color=INK)
        return ax
    def get_axes(self,label):return self.axes[label.lower()]
    def newline(self,*args,**kwargs):pass

def save(fig,number,slug,title,claim,caption,panels,main=False):
    number=int(number);set_current(number);fig.canvas.draw()
    if number==43:
        # A longer accurate title needs its own band, above the panel legends.
        title=TITLES[43]
        fig.axes[0].set_position([.13,.55,.46,.29])
        fig.axes[1].set_position([.74,.65,.20,.16])
        fig.axes[2].set_position([.27,.12,.66,.30])
        for ax,new in zip(fig.axes[:3],['Budget-paired performance\n90 combinations','Seed agreement','14 combinations meeting the all-seed rule']):
            ax.set_title(new,loc='left',fontsize=11.5,pad=17)
        for legend in fig.legends:
            texts=[t.get_text() for t in legend.get_texts()]
            legend.set_bbox_to_anchor((.72,.52) if '12 h' in texts else (.47,.923))
        caption='a, Ninety model–dataset combinations evaluated under both budgets; points show arithmetic means of three seed ratios and ranges show seed extrema. b, All evaluated combinations: 13/12/65 of 90 at 12 h and 12/10/70 of 92 at 30 min. c, The 14 combinations selected from the evaluated results because all three seeds improved over the comparison baseline under at least one budget. The improvement criterion, rather than these combinations, was specified in advance. Filled circles and open triangles denote 12 h and 30 min. Ranges are computational-seed extrema, not confidence intervals.'
    for a in fig.findobj():
        if isinstance(a,matplotlib.text.Text):
            a.set_fontsize(max(9,a.get_fontsize()));a.set_text(base.clean_text(a.get_text()))
            if re.fullmatch('[a-h]',a.get_text()):a.set_fontsize(16);a.set_fontweight('bold');a.set_color(INK)
    if 24<=number<=31:
        for ax in fig.axes:
            for loc in ['left','center','right']:
                t=ax.get_title(loc=loc)
                if t:
                    ax.set_title(textwrap.fill(t,max(25,int(ax.get_position().width*100))),loc=loc,fontsize=11.5,pad=14,fontweight='bold',color=INK)
            for t in ax.texts:
                s=t.get_text()
                if t.get_position()[1]<0:t.set_va('top')
                if s.startswith('donors ·'):
                    t.set_text(s.replace(' · ','\n'));t.set_y(.51)
                if s=='Validation':t.set_text('Valid.')
                if s=='15 treated test mice + 3 shared vehicle references':t.set_text('15 test mice + 3 shared vehicles')
                # Native cohort annotations stay complete, with line breaks.
                if max(map(len,t.get_text().splitlines() or ['']))>39:
                    t.set_text('\n'.join(textwrap.fill(line,max(22,int(ax.get_position().width*115))) for line in t.get_text().splitlines()))
            if ax.get_xscale()=='log' and len(ax.get_xticks())>5:
                ax.set_xticks(ax.get_xticks()[::2]);ax.minorticks_off()
        for t in fig.texts:
            if len(t.get_text())>85 and t.get_position()[1]<.1:t.set_text(textwrap.fill(t.get_text(),105))
    for a in fig.texts:
        if len(a.get_text())>15 and a.get_position()[1]>.94:
            if a.get_text().startswith('Supporting Fig.'):
                if number==43:a.set_y(.936)
                continue
            a.set_text('S'+str(output_number())+' | '+TITLES.get(number,title));a.set_fontsize(14);a.set_color(INK)
            if number==43:a.set_text(textwrap.fill(a.get_text(),64));a.set_y(.993);a.set_linespacing(1.12)
        if number==43 and a.get_text().startswith('Supporting Fig.'):a.set_y(.936)
    for ax in fig.axes:
        ax.xaxis.label.set_fontsize(10);ax.yaxis.label.set_fontsize(10)
    if number==3:
        fig.axes[1].set_position([.60,.30,.27,.58])
    if number in [30,31]:
        for t in fig.axes[0].texts:
            if t.get_position()[1]<-.4:t.set_y(-.36)
        for t in fig.axes[3].texts:
            if t.get_position()[0]>1 and len(t.get_text())<15:
                t.set_x(1);t.set_ha('right')
    if number==27:
        for t in fig.axes[0].texts:
            if t.get_text().startswith('6 donors'):t.set_y(.72);t.set_va('top')
            if t.get_text().startswith('8 cell types'):t.set_y(.62);t.set_va('top')
        for t in fig.axes[3].texts:
            if re.fullmatch(r'\d+\.\d+',t.get_text()):t.set_text(f'{float(t.get_text()):.1f}')
        caption+=' Donor-by-cell-type annotations are rounded to one decimal for readability; full stored values are unchanged.'
    if number==19:
        fig.axes[1].set_yticklabels([])
    for t in fig.texts:
        if t.get_position()[1]<.1 and len(t.get_text())>100:
            t.set_text('\n'.join(textwrap.fill(line,103) for line in t.get_text().splitlines()));t.set_x(.5);t.set_ha('center')
    bottom=[t for t in fig.texts if t.get_position()[1]<.1 and len(t.get_text())>60]
    if len(bottom)>1:
        height=fig.get_size_inches()[1]*72;cursor=14
        for t in sorted(bottom,key=lambda t:t.get_position()[1]):
            lines=t.get_text().count('\n')+1;t.set_y((cursor+lines*5)/height);t.set_va('center');cursor+=lines*11+6
    # Enlarge the complete eligibility/program maps instead of shrinking their text.
    if number==40:
        for ax in fig.axes:
            txt=ax.get_title()
            if '116' in txt:ax.set_position([.16,.79,.31,.12])
            elif 'cell means' in txt or 'Endpoint key' in txt:ax.set_position([.64,.79,.30,.12])
    fig.canvas.draw()
    if number in [2,23]:
        height_pt=fig.get_size_inches()[1]*72
        for t in fig.texts:
            if t.get_text().startswith('S'+str(output_number())+' | '):t.set_y(1-8/height_pt);t.set_va('top')
            if t.get_text().startswith('Supporting Fig.'):t.set_y(1-34/height_pt);t.set_va('center')
        fig.canvas.draw()
    if number in [2,23,33]:
        from polish_layout import inspect_layout
        inspect_layout(fig,'S'+str(output_number()))
    sizes=[a.get_fontsize() for a in fig.findobj() if isinstance(a,matplotlib.text.Text) and a.get_text().strip()]
    record=OUT/'supplement_visual_profile.json';profile=json.loads(record.read_text()) if record.exists() else {}
    profile[str(output_number())]=dict(minimum_font_pt=min(sizes),model_palette=COLORS,task_palette=TASK_COLORS)
    record.write_text(json.dumps(profile,indent=2),encoding='utf-8')
    base.save(fig,output_number(),slug,title,claim,_clean(caption),panels,False)

def install(module,number):
    set_current(number)
    for key in ['COLORS','TASK_COLORS','INK','MUTED','GOOD','BAD','PURPLE','RATIO','GAP','style','figure','axis','matrix','ratio_matrix','colorbar','foot','save','color_models','log_axis']:
        setattr(module,key,globals()[key])
    return module
