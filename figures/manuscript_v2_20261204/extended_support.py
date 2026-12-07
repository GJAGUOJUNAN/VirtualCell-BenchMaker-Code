"""Preserve complete former main-panel matrices and measured efficiency in supplement."""
import sys
import main_comparisons as compare
import main_priority as priority
from common_v2 import save

SPEC={35:(compare,'fig2'),36:(compare,'fig3'),37:(compare,'fig6'),38:(compare,'fig7'),39:(priority,'fig8'),40:(priority,'fig9')}
def main(number):
    module,function=SPEC[number];original=module.save
    def exporter(fig,old_number,slug,title,claim,caption,panels,main=True):
        caption=caption.replace('Figure4','Figure4').replace('Figure9','Supplementary Figure S40')
        save(fig,number,slug,title,claim,caption,panels,False)
    module.save=exporter
    try:getattr(module,function)()
    finally:module.save=original
if __name__=='__main__':
    for n in (sys.argv[1:] or range(35,41)):main(int(n))
