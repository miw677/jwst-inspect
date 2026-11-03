"""Bind actual accepted study evidence for the portable package; no inference."""
from pathlib import Path
import argparse, hashlib, json
HERE=Path(__file__).resolve().parent
OWN=HERE.parent
NODE=OWN.parents[1]/'perception/methodology-correction-001'
def ref(path,package_path):
    path=path.resolve()
    with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest,bytes=path.stat().st_size,package_path=package_path)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['inputs','acceptance','visual-review','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--root-pdf-review',type=Path,default=HERE/'ROOT-PDF-VISUAL-REVIEW-014.json')
    a=p.parse_args();assert not a.output.exists() and a.output.resolve().is_relative_to(HERE.resolve())
    acceptance=json.loads(a.acceptance.read_bytes())
    assert acceptance['independent_scientific_review']=='accepted'
    with a.inputs.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==acceptance['normalized_input_sha256']
    review=Path(acceptance['source_review_receipt']['path'])
    files=[ref(a.inputs,'evidence/NORMALIZED-INPUTS.json'),ref(a.acceptance,'evidence/ROOT-ACCEPTANCE.json'),ref(review,'evidence/ROOT-SOURCE-REVIEW.json'),ref(a.visual_review,'evidence/PDF-VISUAL-REVIEW.json')]
    files.append(ref(a.inputs.parent/'CANDIDATE-RECEIPT.json','evidence/CANDIDATE-RECEIPT.json'))
    files.append(ref(OWN/'review_candidate014.py','evidence/review_candidate014.py'))
    files.append(ref(a.root_pdf_review,'evidence/ROOT-PDF-VISUAL-REVIEW-014.json'))
    files.extend(ref(source,'evidence/cell-sources/'+source.name) for source in sorted((a.inputs.parent/'cell-sources').iterdir()) if source.is_file())
    files.append(ref(OWN/'replay014-enriched/QUALIFIED-PAIRED-REPLAY-INPUTS.json','evidence/QUALIFIED-PAIRED-REPLAY-INPUTS.json'))
    owned=['I4-PT117-ALL85-DATA-ACCEPTANCE-014.json','TRAINING-INPUT-FREEZE-REVIEW-014.json','TRAINING120-AUDIT-014.json','TRAINING120-ATTEMPTS-014.json','TRAINING-AUDITOR-INITIAL-STREAM-CORRECTION-014.json','I4-NATIVE63-INPUT-ACCEPTANCE-014.json','NATIVE63-QUALIFIED-REPLAY-014.json','NATIVE63-REPLAY-RECOUNT-014.json','FINAL20-TECHNICAL-AUDIT-014.json','FINAL20-RECOUNT-INDEX-014.json','FINAL20-PIXEL-AUDIT-014.json','FINAL20-PAIRED-IMAGE-REVIEW-014.json','ROOT-FINAL20-VISUAL-REVIEW-014.json','FIXED85-IMAGE-REVIEW-014.json','LEARNING-CURVES-DATA-AUDIT-014.json','LEARNING-CURVES-REVIEW-014.json','MAIN85-RENDER-TIMING-014.json']
    files.extend(ref(OWN/name,'evidence/'+name) for name in owned)
    files.extend(ref(OWN/'fixed-example014'/name,'evidence/fixed-example/'+name) for name in ['FIXED-EXAMPLE-SUPPLEMENT.json','DISPLAY-DERIVATION.json','class-map.json','FIXED85-REVIEW-SHEET.png'])
    files.extend(ref(HERE/'context014'/name,'evidence/context/'+name) for name in ['ALL85-QUALIFICATION-COMPLETION014.json','STUDY-TIMING-RECEIPT-014.json','COST-LEDGER-SNAPSHOT-014.json','COST-SNAPSHOT-PROVENANCE-014.json','PANEL-HISTORY-CONTEXT.json','ORIGINAL-FLIGHT-CONTEXT.json'])
    files.extend(ref(HERE/name,'evidence/'+name) for name in ['ACTUAL-SUPPLEMENT-014.json'])
    files.extend(ref(NODE/name,'evidence/perception/'+name) for name in ['PROTOCOL-FROZEN033.json','ALL-MODELS-FROZEN120.json','FINAL-PERMIT033.json','MODEL-TRAINING-BUDGET-AND-SELECTION-209.json','NATIVE63-RECOGNITION-215.json'])
    files.append(ref(NODE/'REPRODUCTION-GUIDE-212.md','models/TESTED-RUNTIME.md'))
    curves=NODE/'training-curves193-retained/retained'
    for seed in [50,51]:
        files.extend(ref(curves/f'seed{seed}-learning-curves.{ext}',f'evidence/learning-curves/seed{seed}-learning-curves.{ext}') for ext in ['png','pdf'])
    files.extend(ref(curves/name,'evidence/learning-curves/'+name) for name in ['all-epoch-metrics.csv','LATE11-30-STATISTICS.json','make_training_curves193.py'])
    assert len({r['package_path'] for r in files})==len(files)
    result=dict(schema='actual-study-package-evidence-index-v1',actual_accepted_study=True,files=files,no_raw_or_nonselected_checkpoints_duplicated=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(a.output),files=len(files),bytes=sum(r['bytes'] for r in files))))
if __name__=='__main__':main()
