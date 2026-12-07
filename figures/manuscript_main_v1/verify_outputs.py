"""Check figure files, frozen-input identity and displayed source-table anchors."""
import hashlib
import importlib.metadata
import json
import platform
import struct
import xml.etree.ElementTree as ET
from pypdf import PdfReader
from common import *


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    original=json.loads((OUT/"input_snapshot.json").read_text(encoding="utf-8"))
    identity=[]
    for entry in original["inputs"]:
        path=PROJECT/Path(entry["path"].replace("\\","/"))
        actual=sha(path)
        assert actual==entry["sha256"],f"Frozen input changed: {path}"
        identity.append(dict(path=entry["path"],sha256=actual,unchanged=True))
    mains=json.loads((OUT/"captions.json").read_text(encoding="utf-8"))
    supplements=json.loads((OUT/"supplementary_captions.json").read_text(encoding="utf-8"))
    checks=[]
    assert len(mains)==7 and sum(r["panels"] for r in mains)==32 and len(supplements)==18
    for r in mains+supplements:
        path=OUT/f"{r['stem']}.pdf"
        reader=PdfReader(path)
        assert len(reader.pages)==1
        page=reader.pages[0]
        width=float(page.mediabox.width)*25.4/72
        height=float(page.mediabox.height)*25.4/72
        assert abs(width-180)<.01 and abs(height-r["height_mm"])<.01
        assert len(page.images)==0,f"Raster in {path}"
        svg=ET.parse(path.with_suffix(".svg")).getroot()
        image_count=sum(el.tag.endswith("}image") for el in svg.iter())
        text_count=sum(el.tag.endswith("}text") for el in svg.iter())
        assert image_count==0 and text_count>20
        png=path.with_suffix(".png").read_bytes()
        pixels=struct.unpack(">II",png[16:24])
        assert abs(pixels[0]-180/25.4*600)<1 and abs(pixels[1]-r["height_mm"]/25.4*600)<1
        metadata=OUT/"render_metadata"/f"{r['stem']}.json"
        if metadata.exists():
            m=json.loads(metadata.read_text(encoding="utf-8"))
            assert len(m["panels"])==r["panels"],(r["stem"],m["panels"])
        assert len(r["caption"].split())<350
        checks.append(dict(figure=r["number"],stem=r["stem"],width_mm=width,height_mm=height,
                           panels=r["panels"],pdf_raster_images=0,svg_image_elements=0,
                           svg_text_elements=text_count,png_pixels=pixels,caption_words=len(r["caption"].split())))
    for name,n in [("main_figures.pdf",7),("main_figures_with_legends.pdf",7),
                   ("supplementary_figures.pdf",18),("supplementary_with_legends.pdf",18)]:
        reader=PdfReader(OUT/name)
        assert len(reader.pages)==n and all(len(p.images)==0 for p in reader.pages)
    coverage=pd.read_csv(SOURCE/"figure_1_coverage.csv")
    assert coverage.defined_models.sum()==192
    assert coverage.scored_models.sum()==182 and coverage.native_na.sum()==8 and coverage.conditional_na_models.sum()==2
    totals=pd.read_csv(SOURCE/"figure_2_baseline_totals.csv")
    expected={("best","original"):(27,90),("best","strong"):(13,90),
              ("budget","original"):(27,92),("budget","strong"):(12,92)}
    for row in totals.itertuples(): assert (row.count,row.scored)==expected[row.board,row.baseline]
    pairs=pd.read_csv(SOURCE/"figure_3_budget_pairs.csv")
    assert len(pairs)==90
    subset=pd.read_csv(SOURCE/"figure_3_stable_subset.csv")
    assert len(subset)==28 and len(subset[["model","dataset"]].drop_duplicates())==14
    atlas=pd.read_csv(SOURCE/"figure_4_reversal_atlas.csv")
    assert atlas.records.sum()==84
    assert list(pd.read_csv(SOURCE/"figure_4_thresholds.csv").reversals)==[86,84,73]
    contrast=pd.read_csv(SOURCE/"figure_4_pair_contrast.csv")
    assert len(contrast)==8 and (contrast.low_pp<=contrast.gap_pp).all() and (contrast.high_pp>=contrast.gap_pp).all()
    donors=read_donors()
    assert len(donors)==120
    donor_checks={}
    for board,expected_wins in [("best",[11,11,11]),("budget",[11,0,0])]:
        rows=donors[(donors.model=="scChronos")&(donors.board==board)]
        values=np.array([rows[f"mse_seed_{s}"].to_numpy()/rows.baseline_mse.to_numpy() for s in SEEDS])
        wins=(values<1).sum(axis=1).tolist()
        assert wins==expected_wins
        donor_checks[board]=wins
        if board=="best": assert np.all(values<1,axis=0).sum()==11
    genetics=pd.read_csv(SOURCE/"figure_6_direction_records.csv")
    assert len(genetics)==204 and len(genetics[genetics.fraction==.05])==102
    case=genetics[(genetics.dataset=="D045")&(genetics.model=="GPerturb")]
    assert set(case.conditions)=={672}
    assert np.isclose(case.mse_gain_pct.min(),1.303587490689062)
    assert np.isclose(case.mse_gain_pct.max(),1.9426394930323054)
    costs=pd.read_csv(SOURCE/"figure_7_all_observed_costs.csv")
    assert len(costs)==182 and costs.dataset.nunique()==15
    assert costs.npu_memory_records.sum()==414
    assert set(costs.loc[~costs.common_workload,"dataset"])=={"D036","D045"}
    front=pd.read_csv(SOURCE/"figure_7_pareto_points.csv")
    assert not front.dataset.isin(["D036","D045"]).any()
    limits=pd.read_csv(SOURCE/"figure_7_panel_limits.csv")
    assert len(limits)==8 and limits.all_seed_range_endpoints_within_axes.all()
    full=pd.read_csv(SOURCE/"figure_S1_all_model_conditions.csv")
    assert len(full)==192 and full.status.value_counts().to_dict()=={"scored":182,"native NA":8,"conditional NA":2}
    assert full.loc[full.status!="scored","relative_mse"].isna().all()
    resources=pd.read_csv(SOURCE/"figure_S3_recorded_resources.csv")
    assert len(resources)==546 and resources.npu_gib.notna().sum()==414 and resources.cpu_cores.eq(8).all()
    closeout=json.loads((REPO/"closeout.json").read_text(encoding="utf-8"))
    assert closeout["fair_condition_na_repeats"]==6 and closeout["final_fairness_audit_complete"] is False
    report=dict(passed=True,scope="Figure-output and source-table checks; no fairness audit or model run",
                main_figures=7,main_panels=32,supplementary_figures=18,scored_repeats=546,
                frozen_inputs=identity,outputs=checks,donor_seed_wins=donor_checks,
                fair_condition_na_repeats=6,final_fairness_audit_complete=False)
    (OUT/"validation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    manifest=dict(date="2026-12-02",timezone="America/Los_Angeles",python=platform.python_version(),
                  environment={k:importlib.metadata.version(k) for k in ["cnsplots","numpy","pandas","matplotlib","PyComplexHeatmap","adjustText","pypdf","reportlab"]},
                  input_sha256=identity,model_colours=MODEL_COLORS,task_colours=TASK_COLORS,
                  output_sha256={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob("*"))
                                 if p.is_file() and p.name!="manifest.json" and "__pycache__" not in p.parts})
    (OUT/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(dict(passed=True,main_figures=7,main_panels=32,supplements=18,
                         unchanged_frozen_inputs=len(identity),vector_only_figures=len(checks))))

if __name__=="__main__":
    main()
