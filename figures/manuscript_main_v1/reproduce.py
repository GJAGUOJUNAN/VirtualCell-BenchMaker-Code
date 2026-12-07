"""Generate figures from frozen files; no training or model evaluation entry points."""
import argparse
import importlib

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--cost-atlas",action="store_true",help="Also regenerate the 15 existing cost-atlas pages")
    parser.add_argument("--external-only",action="store_true",help="Render only multi-model Figure8 and the eight-figure bundle")
    args=parser.parse_args()
    if args.external_only:
        importlib.import_module("figure_8").main()
        return
    for i in range(1,8):
        importlib.import_module(f"figure_{i}").main()
    import supplementary
    supplementary.full_performance()
    supplementary.top10_direction()
    supplementary.memory_records()
    if args.cost_atlas:
        importlib.import_module("build_cost_atlas").main()
    importlib.import_module("render_review").main()
    importlib.import_module("verify_outputs").main()

if __name__=="__main__":
    main()
