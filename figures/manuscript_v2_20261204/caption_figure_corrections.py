"""Presentation corrections supported by the server-verified Methods; no score changes."""

def comparison_rules(ax,ns):
    section,card,chip,arrow,center=[ns[k] for k in ['section','labeled_card','chip','arrow','center']]
    section(ax,107.8,'Matched comparisons and budget-specific configuration')
    card(ax,5,63.4,83,40.8,'Same-task comparisons','b')
    card(ax,92,63.4,83,40.8,'Two independent budget boards','c')
    for x,fill,title,scope,metric in [
        (9,ns['TEAL'],'Model vs baselines','Matched test conditions','Relative MSE'),
        (47,ns['LAVENDER'],'Model vs model','Pair-common tests','Difference in MSE gain')]:
        chip(ax,x,88.4,36.8,6.4,title,fill,size=7,weight='bold')
        arrow(ax,(x+18.4,88.1),(x+18.4,85.9))
        chip(ax,x,79.6,36.8,6,scope,'#F3F6F8')
        arrow(ax,(x+18.4,79.3),(x+18.4,77.3));center(ax,x+18.4,74,metric,size=6.7)
    center(ax,46.5,69.5,'Relative MSE = model MSE / comparison baseline MSE',size=6.25)
    for x,title,color in [(97,'12 h board',ns['PINK']),(136.3,'30 min board',ns['BLUE'])]:
        chip(ax,x,90,34.5,6.4,title,color,size=7,weight='bold')
        ax.plot([x+17.25,x+17.25],[89.9,89.1],color=ns['EDGE'],lw=.8)
    ax.plot([114.25,153.55],[89.1,89.1],color=ns['EDGE'],lw=.8)
    arrow(ax,(133.5,89.1),(133.5,88.65))
    chip(ax,120.5,84,26,4.5,'Validation set?','white',size=6.7)
    for x,label,fill in [(97,'Validation available\nBest of 3 candidates',ns['GREEN']),
                         (136.3,'No validation\nDefault candidate 0',ns['PEACH'])]:
        arrow(ax,(133.5,83.8),(x+17.25,82))
        chip(ax,x,73.5,34.5,8.2,label,fill,size=6.7)
    center(ax,114.25,70.5,'11 datasets',size=6.6)
    center(ax,153.55,70.5,'4 datasets',size=6.6)
    center(ax,133.5,67.6,'Evaluate 3 final seeds per budget',size=6.6)
