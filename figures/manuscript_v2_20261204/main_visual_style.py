"""Main-only brighter visual language. Existing supplemental assets stay frozen."""
import contextlib
import matplotlib
from matplotlib.colors import to_hex
from common_v2 import *
import common_v2 as base

COLORS=dict(zip(MODELS,['#1874CD','#00A186','#CCA014','#6757D5','#E45576','#38A6D2',
 '#008C95','#D94C80','#7D5AC5','#EF8A24','#536276','#4B9FD1','#809E2F','#AC7349','#3F70BE',
 '#14A98F','#A064BC','#EEA424','#3868BC','#C35490','#BD6D16','#EA8D25','#A56239','#DD5E42']))
TASK_COLORS={'A':'#2878D0','B':'#16A6A0','C':'#EF9B28','D':'#8B5BCB'}
INK='#193B56';MUTED='#536E83';GOOD='#00A989';BAD='#E86062';PURPLE='#8B5BCB'
@contextlib.contextmanager
def style():
    assert cns.__version__=='0.8.0'
    with cns.settings.context(font_family='sans-serif',font_sans_serif=['Arial'],svg_fonttype='none',pdf_fonttype=42,savefig_dpi=600,legend_fontsize=9,title_fontsize=11.5),plt.rc_context({'font.size':10,'axes.labelsize':10,'axes.labelweight':'bold','axes.titleweight':'bold','axes.linewidth':.8,'xtick.labelsize':9,'ytick.labelsize':9,'xtick.major.width':.7,'ytick.major.width':.7,'legend.frameon':False}):yield
def figure(height,title):
    fig=cns.figure(180,height,unit='mm');fig.text(.5,.985,title,ha='center',va='top',fontsize=14,fontweight='bold',color=INK);return fig
def heading(fig,rect,letter,title):
    ax=fig.add_axes(rect);offset=-21/(fig.get_size_inches()[0]*72*rect[2]);ax.text(offset,1.055,letter,transform=ax.transAxes,fontsize=16,fontweight='bold',color=INK)
    ax.set_title(title,loc='left',fontsize=11.5,pad=11,color=INK);ax.spines[['top','right']].set_visible(False);return ax
def foot(fig,text,y=.018):fig.text(.5,y,text,ha='center',va='center',fontsize=9,color=MUTED)
def board_key(fig,x=.5,y=.94):
    fig.legend(handles=[Line2D([],[],marker='o' if b=='best' else '^',ls='',color=INK,mfc=INK if b=='best' else 'white',label=BOARD_LABEL[b],markersize=6) for b in BOARDS],loc='center',bbox_to_anchor=(x,y),ncol=2,fontsize=9)
def color_models(ax,models):
    for tick,m in zip(ax.get_yticklabels(),models):tick.set_color(COLORS[m]);tick.set_fontweight('bold')
def save(fig,number,slug,title,claim,caption,panels,main=True):
    # Main-only minimum lettering size; layout is adjusted in main_six.py.
    fig.canvas.draw()
    for a in fig.findobj():
        if isinstance(a,matplotlib.text.Text):
            a.set_fontsize(max(9,a.get_fontsize()))
            if a.get_text() in list('abcde'):
                a.set_fontsize(16);a.set_fontweight('bold');a.set_color(INK)
    if number==1:
        fills={'#e1e6e9':'#285D83','#a9dcdd':'#AFE9ED','#dce9d8':'#CDF0EA','#d1e6f8':'#D8EAFD','#e1d9f2':'#DECEF8','#f3d6df':'#FED6DF','#f8dac8':'#FFE1AF'}
        for patch in fig.axes[0].patches:
            color=to_hex(patch.get_facecolor()).lower()
            if color in fills:patch.set_facecolor(fills[color]);patch.set_linewidth(.8)
        changes={'Comparison rules and score coverage':'Fair comparison and budget selection','Validation-based selection':'Validation selection','3 candidates per board':'3 candidates / board','3 seeds per selection':'3 seeds / selection','Model vs simple baselines':'Model vs baselines','Pair-common test conditions':'Pair-common tests','96 definitions · 92 applicable · 4 native NA · 6 fair-condition NA; no imputation':'96 definitions · 92 applicable · 4 native NA · 6 fair-condition NA','Biological units are retained where available. Computational seeds are not biological replicates.':'Biological units follow source metadata. Computational seeds are not biological replicates.'}
        for t in list(fig.axes[0].texts):
            raw=t.get_text();t.set_text(changes.get(raw,raw));x,y=t.get_position()
            # Panel letters belong to the three section bands; the two rule
            # cards are children of b and carry titles only.
            if raw in ['b','c'] and 90<y<105:t.remove();continue
            if raw=='d' and abs(y-58.58)<.12:t.set_text('c')
            if raw=='24 models · 15 datasets' and y>100:t.set_text('24 models\n15 datasets');t.set_position((x,140.3));t.set_fontsize(9.4)
            if any(abs(y-v)<.12 for v in [159.58,111.38,58.58]):t.set_color('white');t.set_fontsize((14 if abs(y-159.58)<.12 else 12) if len(raw)>1 else 16)
            elif t.get_fontweight()=='bold' and len(raw)>1:t.set_fontsize(max(9.5,t.get_fontsize()))
        fig.axes[0].text(8,111.38,'b',va='center',fontsize=16,fontweight='bold',color='white')
        panels=3
        caption='a, Evaluation pipeline. b, Task-matched comparisons and independent budget configuration, including validation-selected and default branches. c, Three linked evidence streams. '
        caption+='Eleven datasets select among three candidates using validation error; D008, D027, D048 and D059 use default candidate 0. Three final computational seeds are evaluated per budget. Four native NA and six incomplete evaluations (cNA) are distinguished.'
    fig.canvas.draw()
    if number==2:
        from polish_layout import inspect_layout
        inspect_layout(fig,'Fig2')
    profile=OUT/'main_visual_profile.json';records=json.loads(profile.read_text()) if profile.exists() else {}
    sizes=[a.get_fontsize() for a in fig.findobj() if isinstance(a,matplotlib.text.Text) and a.get_text().strip()]
    records[str(number)]=dict(minimum_font_pt=min(sizes),width_mm=round(fig.get_size_inches()[0]*25.4,3),height_mm=round(fig.get_size_inches()[1]*25.4,3),task_palette=TASK_COLORS,model_palette=COLORS)
    profile.write_text(json.dumps(records,indent=2),encoding='utf-8')
    base.save(fig,number,slug,title,claim,caption,panels,main)
