"""Build the submission from recorded experiment outputs, never invented numbers.

Run with an environment containing reportlab. For optional previews also install
pypdfium2 and Pillow: python scripts/build_report.py --render
"""
from pathlib import Path
import argparse
import csv
import json
import math
import sys
from html import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Flowable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.report_evidence import validate_report_evidence
OUT = ROOT / 'docs' / 'MLME_Assignment_2025em1200261_Nupur_Sudhir_Kale.pdf'
REPO = 'https://github.com/nupurkale78/mlme-credit-risk'
W, H = A4
M = 44
CW = W-2*M
FONT = 'Helvetica'
BOLD = 'Helvetica-Bold'
ITALIC = 'Helvetica-Oblique'
for regular, bold, italic in [('/System/Library/Fonts/Supplemental/Arial.ttf','/System/Library/Fonts/Supplemental/Arial Bold.ttf','/System/Library/Fonts/Supplemental/Arial Italic.ttf')]:
    if Path(regular).exists():
        pdfmetrics.registerFont(TTFont('ReportBody',regular))
        pdfmetrics.registerFont(TTFont('ReportBold',bold))
        pdfmetrics.registerFont(TTFont('ReportItalic',italic))
        pdfmetrics.registerFontFamily('ReportBody',normal='ReportBody',bold='ReportBold',italic='ReportItalic',boldItalic='ReportBold')
        FONT,BOLD,ITALIC='ReportBody','ReportBold','ReportItalic'
ST = {
    'body':ParagraphStyle('body',fontName=FONT,fontSize=10,leading=13.5,spaceAfter=7),
    'small':ParagraphStyle('small',fontName=FONT,fontSize=8.7,leading=11.5,spaceAfter=5),
    'caption':ParagraphStyle('caption',fontName=ITALIC,fontSize=8.6,leading=11.5,spaceAfter=8),
    'h1':ParagraphStyle('h1',fontName=BOLD,fontSize=20,leading=25,spaceAfter=13),
    'h2':ParagraphStyle('h2',fontName=BOLD,fontSize=11.8,leading=15,spaceBefore=7,spaceAfter=7,keepWithNext=True),
    'title':ParagraphStyle('title',fontName=BOLD,fontSize=29,leading=34,spaceAfter=15),
    'kicker':ParagraphStyle('kicker',fontName=BOLD,fontSize=9,leading=12,spaceAfter=12),
    'cell':ParagraphStyle('cell',fontName=FONT,fontSize=9,leading=12,spaceAfter=0),
    'headcell':ParagraphStyle('headcell',fontName=BOLD,fontSize=8.7,leading=11.4,spaceAfter=0),
    'code':ParagraphStyle('code',fontName='Courier',fontSize=8.0,leading=10.5,spaceAfter=5),
}

def p(text,style='body'): return Paragraph(text,ST[style])
def esc(x): return escape(str(x))
def fmt(x,d=3): return 'N/A' if x is None else f'{x:.{d}f}'
def pct(x,d=1): return f'{100*x:.{d}f}%'
def table(rows,widths=None,header=True):
    rendered=[[p(esc(v), 'headcell' if header and i==0 else 'cell') for v in row] for i,row in enumerate(rows)]
    t=Table(rendered,colWidths=widths or [CW/len(rows[0])]*len(rows[0]),hAlign='LEFT',repeatRows=1 if header else 0)
    t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,0),.8,colors.black),('LINEBELOW',(0,-1),(-1,-1),.5,colors.black),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F1F1F1')])]))
    t.spaceAfter=7
    return t

def label(name):
    return {'dummy_prior':'Prior baseline','weighted_logistic':'Weighted logistic','weighted_hgb_leaves_15':'HGB, 15 leaves','weighted_hgb_leaves_31':'HGB, 31 leaves'}[name]

class Architecture(Flowable):
    def __init__(self): Flowable.__init__(self); self.width=CW; self.height=230; self.spaceAfter=6
    def draw(self):
        c=self.canv
        def box(x,y,w,h,lines,fill=False):
            c.setFillColor(colors.HexColor('#ECECEC') if fill else colors.white); c.setStrokeColor(colors.black)
            c.roundRect(x,y,w,h,4,fill=1,stroke=1)
            c.setFillColor(colors.black)
            for i,line in enumerate(lines):
                c.setFont(BOLD if i==0 else FONT,9 if i==0 else 8)
                c.drawCentredString(x+w/2,y+h-14-i*12,line)
        def arrow(x1,y1,x2,y2):
            c.line(x1,y1,x2,y2)
            ang=math.atan2(y2-y1,x2-x1)
            for a in [ang+2.7,ang-2.7]: c.line(x2,y2,x2+5*math.cos(a),y2+5*math.sin(a))
        box(0,169,144,50,['OFFLINE: source + audit','Checksum; features; group split'])
        box(180,169,147,50,['TRAIN / VALIDATE','Fit train only; freeze selection'])
        box(363,169,144,50,['TEST + ARTIFACT','One frozen evaluation','Pipeline, threshold, version'],True)
        arrow(144,194,180,194);arrow(327,194,363,194)
        box(0,85,144,50,['API: request','Record ID + 19 features','Strict schema; null budget'])
        box(180,40,147,95,['SHARED PREDICTOR','Trusted artifact loaded once','Same fitted transformations','Single / vectorized scoring'],True)
        box(363,85,144,50,['API: response','Score, flag, version','Warnings or explicit error'])
        arrow(144,110,180,110);arrow(327,110,363,110)
        arrow(435,169,435,148);arrow(435,148,253,148);arrow(253,148,253,135)
        box(0,0,144,50,['BATCH: JSONL input','Validate every record','Unique IDs; preserve order'])
        box(363,0,144,50,['BATCH: JSONL output','Atomic file replacement','No partial result on failure'])
        c.line(144,25,160,25);c.line(160,25,160,65);arrow(160,65,180,65)
        c.line(327,65,344,65);c.line(344,65,344,25);arrow(344,25,363,25)


class PRPlot(Flowable):
    def __init__(self,curves,prevalence): Flowable.__init__(self);self.curves=curves;self.prevalence=prevalence;self.width=CW;self.height=205
    def draw(self):
        c=self.canv;x0,y0=37,27; ww,hh=CW-160,158
        c.setFont(FONT,8);c.setLineWidth(.4)
        for t in [0,.25,.5,.75,1]:
            c.setStrokeColor(colors.HexColor('#D0D0D0'));c.line(x0,y0+t*hh,x0+ww,y0+t*hh)
            c.setFillColor(colors.black);c.drawRightString(x0-6,y0+t*hh-3,f'{t:.2f}')
            c.drawCentredString(x0+t*ww,y0-12,f'{t:.2f}')
        c.setStrokeColor(colors.black);c.line(x0,y0,x0+ww,y0);c.line(x0,y0,x0,y0+hh)
        c.drawCentredString(x0+ww/2,0,'Recall');c.saveState();c.translate(9,y0+hh/2);c.rotate(90);c.drawCentredString(0,0,'Precision');c.restoreState()
        for i,(name,curve) in enumerate(self.curves.items()):
            dash=[[],[5,2],[2,2],[7,2,1,2]][i]
            c.setDash(dash);c.setLineWidth(1.4 if '15' in name else .9);c.setStrokeColor(colors.black)
            pts=[(0,self.prevalence),(1,self.prevalence)] if name=='dummy_prior' else list(zip(curve['recall'],curve['precision']))
            path=c.beginPath();path.moveTo(x0+pts[0][0]*ww,y0+pts[0][1]*hh)
            stride=max(1,len(pts)//600)
            for a,b in pts[1::stride]:path.lineTo(x0+a*ww,y0+b*hh)
            path.lineTo(x0+pts[-1][0]*ww,y0+pts[-1][1]*hh);c.drawPath(path)
            yy=174-i*22;c.line(CW-111,yy,CW-85,yy);c.setFont(FONT,8);c.drawString(CW-80,yy-3,label(name))
        c.setDash([])

class LatencyPlot(Flowable):
    def __init__(self,rows): Flowable.__init__(self);self.rows=rows;self.width=CW;self.height=170
    def draw(self):
        c=self.canv; groups={}
        for row in self.rows: groups.setdefault(int(row['concurrency']),[]).append(float(row['latency_ms']))
        mx=max(1e-9,max(max(v) for v in groups.values()));x0,y0=38,26;ww=CW-60;hh=120
        c.setFont(FONT,8);c.setLineWidth(.4)
        for t in [0,.5,1]:
            c.setStrokeColor(colors.HexColor('#D0D0D0'));c.line(x0,y0+hh*t,x0+ww,y0+hh*t);c.setFillColor(colors.black);c.drawRightString(x0-6,y0+hh*t-2,f'{t:.2f}')
        for j,(con,vals) in enumerate(groups.items()):
            c.setStrokeColor(colors.black);c.setDash([] if j==0 else [5,2]);c.setLineWidth(1.2)
            vals=sorted(vals);path=c.beginPath();path.moveTo(x0,y0)
            for i,v in enumerate(vals):path.lineTo(x0+ww*v/mx,y0+hh*(i+1)/len(vals))
            c.drawPath(path);c.drawString(x0+10+j*160,y0+hh+10,f'Concurrency {con}'+(' (solid)' if j==0 else ' (dashed)'))
        c.setDash([]);c.setStrokeColor(colors.black);c.line(x0,y0,x0+ww,y0)
        for f in [0,.25,.5,.75,1]:c.drawCentredString(x0+ww*f,y0-11,f'{mx*f:.0f}')
        c.drawCentredString(x0+ww/2,0,'In-process API latency (ms); empirical cumulative distribution')

def footer(canvas,doc):
    canvas.saveState();canvas.setFillColor(colors.black);canvas.setStrokeColor(colors.black);canvas.setLineWidth(.4);canvas.line(M,H-31,W-M,H-31)
    canvas.setFont(FONT,7.5);canvas.drawString(M,H-23,'MACHINE LEARNING MODEL ENGINEERING | GRADED ASSIGNMENT 1')
    canvas.line(M,31,W-M,31);canvas.drawString(M,20,'Nupur Sudhir Kale | 2025em1200261');canvas.drawRightString(W-M,20,f'{doc.page}');canvas.restoreState()


def build(publication_complete=False):
    validate_report_evidence(ROOT)
    metrics=json.loads((ROOT/'results/training_metrics.json').read_text())
    bench=json.loads((ROOT/'results/benchmark.json').read_text())
    curves=json.loads((ROOT/'results/training_pr_curves.json').read_text())
    robustness=json.loads((ROOT/'results/robustness.json').read_text())
    drift_reference=json.loads((ROOT/'results/drift_reference.json').read_text())
    drift_shifted=json.loads((ROOT/'results/drift_shifted.json').read_text())
    raw=list(csv.DictReader((ROOT/'results/benchmark.csv').open()))
    audit=metrics['audit'];sel=metrics['selection'];selected=sel['selected_model'];test=metrics['test'][selected]
    cm=test['confusion_matrix'];ci=metrics['selected_model_ap_ci'];parts=audit['splits']
    checks_path=ROOT/'results/verification.json'
    checks=json.loads(checks_path.read_text()) if checks_path.exists() else None
    story=[]
    def add(t,s='body'):story.append(p(t,s))
    def head(t):add(t,'h1')
    def sub(t):add(t,'h2')
    def new():story.append(PageBreak())
    add('BITS PILANI - WORK INTEGRATED LEARNING PROGRAMMES','kicker')
    story.append(Spacer(1,19))
    add('A mini production<br/>payment-risk system','title')
    add('Leakage controls, reproducible learning, validated serving and empirical operational evaluation','h2')
    story.append(Spacer(1,15))
    story.append(table([['Student','Nupur Sudhir Kale'],['Student ID','2025em1200261'],['Course','Machine Learning Model Engineering'],['Assignment','Graded Assignment 1 | 20 marks'],['Submission date','1 December 2026']],widths=[112,CW-112],header=False))
    story.append(Spacer(1,17))
    add('PUBLIC CODE REPOSITORY' if publication_complete else 'PUBLIC REPOSITORY - CODE PUBLICATION PENDING','kicker')
    add(f'<link href="{REPO}"><u>{REPO}</u></link>','body')
    sub('Executive summary')
    add('This project implements an end-to-end review-prioritization prototype using historical credit-card records. A checksum-verified data pipeline separates customers and identical predictor profiles before preprocessing. Four predeclared models are compared, all serving transformations are serialized, and the selected model is exposed through a validated REST API.')
    add(f'<b>{label(selected)}</b> was selected using validation average precision (AP). On {test["n"]:,} held-out records, AP is <b>{fmt(test["average_precision"])}</b>, versus a prevalence baseline of {fmt(test["prevalence"])}. At the validation-selected threshold, recall is {pct(test["recall"])} and precision is {pct(test["precision"])}. Under the explicitly hypothetical FP + 5 FN cost, test loss is {fmt(test["cost_per_1000"],1)} units per 1,000 records.')
    add(f'The in-process API experiment measures {sum(v["requests"] for v in bench["phases"]):,} requests across two concurrency settings. At concurrency 1, p95 latency is {fmt((bench["phases"][0]["success_latency"] or {}).get("p95_ms"),2)} ms; observed throughput is {fmt(bench["phases"][0]["successful_requests_per_second"],1)} requests/s. A separate vectorized batch experiment measures file-to-file throughput. These local measurements exclude remote transport and are not production capacity guarantees.')
    add('<b>Decision boundary.</b> The output is an uncalibrated review score, not a loan approval, a calibrated default probability, or evidence of present-day validity. Forward-time validation and outcome-linked monitoring remain prerequisites for deployment.','small')
    new()
    head('1. Problem and data contract')
    sub('1.1 Operational objective')
    add('At a common month-end observation cutoff, prioritize customers for a payment-support review using information available up to that cutoff. An API request contains one customer snapshot; a response supplies a score, a review flag and an explicit model version. A second implemented path scores JSONL files in vectorized batches, preserving record IDs and writing outputs atomically. Human review determines any subsequent action. No claim is made that the model itself changes default outcomes.')
    add('<b>Formulation:</b> x belongs to a 19-dimensional feature space; y is 1 for default payment next month and 0 otherwise. The model produces s(x) in [0,1]. A review flag is d(x) = 1[s(x) &gt;= t]. Ranking quality is evaluated with AP; the operating threshold t minimizes validation FP + 5 FN.')
    add('The factor 5 is an illustrative missed-case penalty, not a measured monetary loss. True outreach cost, recoverability, reviewer capacity and false-alert harm would need stakeholder estimates. Section 4 includes cost-ratio sensitivity rather than presenting this assumption as a business fact.')
    sub('1.2 Dataset and scope')
    add('The open UCI Default of Credit Card Clients dataset contains 30,000 Taiwanese client records and 23 original explanatory variables. It provides April-September 2005 financial histories and a next-month default target [1]. The source is licensed CC BY 4.0. The original ZIP is verified against a fixed SHA-256 digest before its XLS member is parsed.')
    story.append(table([['Input group','Count','Reason for inclusion / treatment'],['Credit limit: LIMIT_BAL','1','Capacity context; positive amount in NT dollars.'],['Repayment states: PAY_0, PAY_2...PAY_6','6','Recent payment behavior; categorical, not a continuous distance.'],['Bill statements: BILL_AMT1...BILL_AMT6','6','Outstanding balances; negative credit balances are allowed.'],['Past payments: PAY_AMT1...PAY_AMT6','6','Actual payment behavior observed before the target month.']],widths=[175,48,CW-223]))
    sub('1.3 Deliberate exclusions and interpretation')
    add('ID is kept only for provenance and split membership. SEX, EDUCATION, MARRIAGE and AGE are excluded from prediction to reduce direct dependence on demographic attributes. This does not establish fairness: financial variables may still act as proxies. The target is never included in the feature matrix.')
    add('The observed repayment codes include -2 and 0, although the source description does not fully explain their semantics. They are retained as distinct tokens rather than relabeled or merged without evidence. No ordinal distance is imposed by one-hot encoding.','small')
    new()
    head('2. Leakage audit and partitioning')
    sub('2.1 Why a cross-sectional split is appropriate')
    add('Every record describes a customer at the same historical cutoff. Monthly columns are past features, not independently dated prediction rows. A split that treats monthly feature columns as independent prediction dates would invent temporal validation. This experiment estimates generalization to other customer profiles at that cutoff; it cannot estimate future-period stability.')
    add('A SHA-256 fingerprint of the final 19 predictors defines a group without using the target. StratifiedGroupKFold uses five folds, shuffle=True and seed 42; folds 2-4 form training, fold 1 validation and fold 0 test. This approximates a 60/20/20 split while keeping identical predictor profiles together. Stratification is approximate because group integrity takes priority [2].')
    story.append(table([['Partition','Records','Defaults','Prevalence']]+[[k.capitalize(),f'{v["rows"]:,}',f'{v["positives"]:,}',pct(v['prevalence'],2)] for k,v in parts.items()],widths=[150,100,100,CW-350]))
    sub('2.2 Executed checks')
    story.append(table([['Leakage route','Guard / observed evidence'],['Identifiers and repeated profiles',f'{audit["unique_ids"]:,} unique IDs; {audit["duplicate_profile_groups"]:,} repeated-profile groups contain {audit["rows_in_duplicate_profile_groups"]:,} rows. Zero profile-group overlap across partitions.'],['Conflicting repeated labels',f'{audit["conflicting_label_groups"]:,} groups contain both targets. They are retained, assigned wholly to one partition and never resolved by target-informed deletion.'],['Learned preprocessing','All medians, categorical modes, encoder vocabularies and logistic scaling are fitted using training rows only. The exported imputer statistics match training medians.'],['Model / threshold selection','Validation AP selects the model. Validation cost selects thresholds. The selection JSON is written before test scoring.'],['Source integrity / missingness',f'Checksum and 30,000-row contract validated; observed source missing cells: {audit["source_missing_values"]}.'],['Independent result retention','All rows are retained. Split IDs/fingerprints, fitted statistics and held-out predictions are saved for inspection.']],widths=[145,CW-145]))
    add('Conservative grouping is not proof that equal feature profiles identify the same person. It prevents a particularly easy memorization route; unobserved household or account relationships cannot be audited because they are absent. Grouping choices were fixed before model comparison.','small')
    new()
    head('3. Learning and selection protocol')
    sub('3.1 One serialized pipeline per candidate')
    add('Numeric variables use training-median imputation. The logistic model additionally uses training-fitted StandardScaler. Repayment codes use most-frequent imputation followed by OneHotEncoder(handle_unknown="ignore", sparse_output=False). Tree models retain numeric magnitudes without scaling. ColumnTransformer drops every column outside the explicit feature contract.')
    story.append(table([['Candidate','Predeclared configuration','Fit time'],['Prior baseline','DummyClassifier(strategy="prior"); constant training prevalence.',f'{metrics["fit_seconds"]["dummy_prior"]:.2f} s'],['Weighted logistic','C=1; balanced weights; max_iter=2,000.',f'{metrics["fit_seconds"]["weighted_logistic"]:.2f} s'],['HGB, 15 leaves','150 iterations; rate 0.06; 15 leaves; min leaf 30; L2=1.',f'{metrics["fit_seconds"]["weighted_hgb_leaves_15"]:.2f} s'],['HGB, 31 leaves','Same settings; 31 leaves tests added tree complexity.',f'{metrics["fit_seconds"]["weighted_hgb_leaves_31"]:.2f} s']],widths=[107,CW-168,61]))
    add('Both learned families use class_weight="balanced". For class c, weight w(c) = n / (2 n(c)); only the training label counts determine weights. This gives the minority outcome greater influence without duplicating observations. HGB early stopping is disabled, so no implicit random internal holdout replaces the declared validation protocol.')
    sub('3.2 Locked selection and operating threshold')
    add('The candidate with highest validation AP wins. For each candidate, the threshold search evaluates distinct validation scores plus the no-review policy; the decision rule is score &gt;= threshold. It minimizes FP + 5 FN. Ties select the greatest threshold, giving fewer review flags. Ratios 1 and 10 are selected separately on validation for the sensitivity analysis.')
    add('The selected pipeline is not refitted on train+validation, avoiding an unexamined score-distribution shift after threshold tuning. The final artifact contains the fitted pipeline, feature order, threshold, version and training ranges; metadata records checksum, parameters, software versions and reference statistics. Serving never retrains the model.')
    sub('3.3 Metrics and uncertainty')
    add('<b>AP</b> is the sum of precision weighted by recall increments, using scikit-learn average_precision_score; it is not trapezoidal PR-AUC [3]. A constant prior has AP equal to outcome prevalence. ROC-AUC is secondary. Macro-F1 balances class-wise F1, while precision, recall, flag rate and FP + 5 FN expose operational consequences.')
    add(f'The {ci["repetitions"]}-replicate group bootstrap resamples held-out predictor-profile groups. Its 95% percentile interval describes conditional test-sample uncertainty for this fitted model; it excludes uncertainty from retraining, dataset shift and threshold selection. Weighted scores are uncalibrated, so Brier loss is reported diagnostically, not as proof of probability validity.','small')
    new()
    head('4. Held-out results and trade-offs')
    story.append(table([['Model','Val AP','Test AP','ROC-AUC','Macro-F1','Cost / 1k']]+[[label(n),fmt(metrics['validation'][n]['average_precision']),fmt(v['average_precision']),fmt(v['roc_auc']),fmt(v['f1_macro']),fmt(v['cost_per_1000'],1)] for n,v in metrics['test'].items()],widths=[135,61,61,70,74,CW-401]))
    add('Table 1. Every test value uses the same held-out partition and its own validation-selected threshold. Model selection used validation AP only; test results did not change the selection. Cost uses FP + 5 FN.','caption')
    story.append(PRPlot(curves,test['prevalence']))
    add(f'Figure 1. Test precision-recall curves. Selected model AP {fmt(test["average_precision"])}; 95% group-bootstrap interval [{fmt(ci["lower_95"])}, {fmt(ci["upper_95"])}]. A constant prior has AP equal to prevalence ({fmt(test["prevalence"])}).','caption')
    add(f'Validation AP {fmt(metrics["validation"][selected]["average_precision"])} falls to test AP {fmt(test["average_precision"])}; the decline warns against treating validation performance as guaranteed. The fixed selection was retained.<br/><b>Operating point:</b> threshold {fmt(test["threshold"],5)} gives TN={cm["tn"]:,}, FP={cm["fp"]:,}, FN={cm["fn"]:,}, TP={cm["tp"]:,}. Recall is {pct(test["recall"])}; precision is {pct(test["precision"])}; {pct(test["flag_rate"])} of records enter review. Thus {cm["fp"]:,} non-defaulting clients would be flagged and {cm["fn"]:,} defaults missed. Brier loss is {fmt(test["brier_uncalibrated"])} on uncalibrated weighted scores.')
    story.append(table([['FN:FP assumption','Val-chosen threshold','Test recall','Test review rate','Cost / 1k']]+[[f'{r}:1',fmt(v['threshold'],4),pct(v['recall']),pct(v['flag_rate']),fmt(v['cost_per_1000'],1)] for r,v in metrics['cost_sensitivity'].items()],widths=[103,126,82,97,CW-408]))
    add(f'At 5:1, total loss is {test["cost_fp_plus_fn_weight"]:,.0f}, versus {metrics["test_naive_policies"]["flag_all_cost_5"]:,} for reviewing everyone and {metrics["test_naive_policies"]["flag_none_cost_5"]:,} for reviewing nobody. Sensitivity-row losses have different weights and should not be compared as identical monetary quantities.','small')
    baseline=metrics['test']['weighted_logistic']
    add(f'Compared with weighted logistic regression, HGB gains {fmt(test["average_precision"]-baseline["average_precision"])} AP and reduces the stated cost by {pct(1-test["cost_per_1000"]/baseline["cost_per_1000"])}. The extra complexity yields a modest improvement; these point differences do not establish statistically significant superiority.','small')
    new()
    head('5. Production design and serving')
    story.append(Architecture())
    add('Figure 2. API and batch interfaces use the same fitted predictor. API middleware records system logs. A separate drift CLI compares reference/current datasets; it is not wired to live request data. Outcome collection, alert routing and rollout orchestration remain proposed.','caption')
    sub('5.1 Decoupled and explicit interfaces')
    story.append(table([['Interface','Contract'],['GET /health','200: process is alive. This does not assert that the model loaded.'],['GET /ready','200: artifact checks and a synthetic smoke prediction passed; returns model version. Otherwise 503.'],['POST /predict','record_id plus all 19 named features; response includes risk_score, flag_for_review, threshold, model_version and warnings.'],['Validation failure','422: malformed, absent or extra fields; invalid types; nonfinite values; invalid category or numeric bounds.'],['Scoring failure','500 SCORING_FAILED; explicit defer_for_manual_review action. No fabricated score.'],['Unavailable artifact','503 MODEL_UNAVAILABLE; readiness fails while liveness stays available.']],widths=[121,CW-121]))
    add('Predictor loads joblib once at startup, checks feature order, binary classes and threshold, then runs a schema-valid synthetic request through the fitted pipeline and output checks. The smoke score is discarded. The service accepts no uploaded model or user-specified artifact path. joblib is executable serialization: load only trusted local artifacts.')
    add('A structured request log records a generated request ID, route, status, duration and model version. Feature values and full payloads are omitted. The scorer checks finite normalized outputs. Scores stay in [0,1]; a no-review cutoff may be the next representable float above 1. OpenAPI documentation is available at /docs.','small')
    new()
    head('5.2 Measured runtime performance')
    add(f'The benchmark executes {bench["phases"][0]["requests"]:,} in-process API requests at each of concurrency 1 and 8, after {bench["warmup_per_phase"]} warm-up requests per phase. FastAPI TestClient exercises the ASGI stack with {bench["distinct_payloads"]} distinct held-out predictor records. Socket binding was unavailable in the execution environment; these are explicitly not network HTTP round trips.')
    story.append(table([['Concurrency','p50 (ms)','p95 (ms)','p99 (ms)','Success/s','Errors']]+[[v['concurrency'],fmt((v['success_latency'] or {}).get('p50_ms'),2),fmt((v['success_latency'] or {}).get('p95_ms'),2),fmt((v['success_latency'] or {}).get('p99_ms'),2),fmt(v['successful_requests_per_second'],1),f'{v["errors"]}/{v["requests"]}'] for v in bench['phases']],widths=[83,82,82,82,94,CW-423]))
    story.append(LatencyPlot(raw))
    add('Figure 3. Empirical latency distributions retain individual measured requests. Percentiles use NumPy linear interpolation. The table reports successful-request latency; JSON also stores all-attempt percentiles and error rates.','caption')
    sub('Measurement boundary and environment')
    env=bench['environment']
    add(f'Latency includes client serialization, routing, validation, thread dispatch, preprocessing, inference and response parsing/contract checks; it excludes TCP, TLS and proxy/network latency. Platform: {esc(env["platform"])}; machine: {esc(env["machine"])}; logical CPUs: {env["logical_cpus"]}; Python: {esc(env["python"].split()[0])}; model: {bench["model_version"]}. Thread controls and package versions are recorded in the benchmark JSON.')
    first, second = (phase['success_latency'] for phase in bench['phases'])
    comparison = ('Concurrency 8 has higher p95 latency than concurrency 1; this is consistent with dispatch/serialization contention, but the experiment does not isolate its cause.' if first and second and second['p95_ms'] > first['p95_ms'] else 'Observed concurrency effects apply only to this measured workload; no causal bottleneck diagnosis is established.')
    add(comparison + ' This closed-loop, warm benchmark does not establish saturation capacity or an SLO; a 1,000-request p99 remains tail-sensitive. Network load testing, cold starts and replica scaling remain unmeasured.')
    sub('Batch throughput: measured file-to-file path')
    story.append(table([['Records / run','Median records/s','Median elapsed (ms)']]+[[f'{v["records"]:,}',f'{v["median_records_per_second"]:,.0f}',fmt(v['elapsed_ms']['p50_ms'],2)] for v in bench['batch']['sizes']],widths=[142,183,CW-325]))
    add('Each size has one warm-up and five timed runs. Timing includes JSONL reading, schema checks, vectorized inference, serialization, fsync and atomic output replacement; process startup and artifact loading are excluded. Five runs support a median comparison, not a reliable tail estimate.','small')
    sub('Edge cases exercised')
    add('All 19 keys are required. Up to three nulls use train-fitted imputation; missing PAY_0 also prompts an advisory to obtain the value or review manually. Excess nulls, strings, booleans and nonfinite values are rejected. Valid payment codes absent from training produce all-zero indicators plus a warning. Negative bills are allowed; negative payments are rejected. Batch output is atomic, rejects duplicate IDs and preserves order.')

    new()
    head('5.3 Monitoring and reliability')
    sub('Implemented monitoring primitive')
    add('The drift CLI checks 13 numeric predictors using training-reference quantile bins, smoothed PSI, KS effect/p-value and null rates. Tied values at bin boundaries have separate bins so zero-heavy payments do not hide shifts. Bins include tails and never fit current data. PSI/KS require 500 non-null values per feature in each window; null-rate checks require 500 total rows per window. Insufficient data is explicit. Categorical monitoring is proposed separately.')
    max_reference_psi=max(entry['psi'] for entry in drift_reference['features'].values() if entry['psi'] is not None)
    shifted_limit=drift_shifted['features']['LIMIT_BAL']; shifted_bill=drift_shifted['features']['BILL_AMT1']
    add(f'PSI sums (current share - reference share) x log(current share / reference share) across bins. Provisional triggers are PSI >=0.20, KS D >=0.10 or null-rate change >=0.05. Floating-point boundary tolerance is explicit. Holm-adjusted p-values are diagnostic. Training versus validation has maximum PSI {fmt(max_reference_psi,6)}. The training-only LIMIT_BAL x3 intervention gives PSI {fmt(shifted_limit["psi"],6)}; {pct(shifted_bill["current_null_rate"],2)} imposed BILL_AMT1 nulls trigger an alert. This demonstrates detector behavior, not real temporal drift.')
    story.append(table([['Signal and window','Proposed trigger','Owner and response'],['Serving, 5-minute window','p95 > 100 ms or 5xx > 1%, with at least 100 requests, for 2 consecutive windows.','On-call engineer: inspect dependency load; shed excess traffic; route unavailable scoring to manual review.'],['Data, daily >=500 rows','PSI >=0.20 or sustained KS effect; missing-rate rise >=5 percentage points; any schema violation tracked.','Data owner: inspect source/schema change, segment and compare valid cohorts before changing a model.'],['Labels after next-month maturity','Monthly mature cohort plus 30-day reconciliation; >=1,000 labels and >=100 per class. AP falls >=0.05 or cost/1k rises >=20% for two cohorts.','Model owner: examine label delay, class mix and uncertainty; start a controlled retraining investigation.'],['Prediction distribution, daily','Review rate changes >10 percentage points against the expected cohort; investigate with input drift.','Operations owner: check reviewer capacity and prevalence; avoid silently raising thresholds.']],widths=[130,185,CW-315]))
    sub('Failure path, retraining and rollback')
    add('Malformed requests receive 422 and must be corrected by the caller; blindly retrying is inappropriate. An unavailable or failing model explicitly abstains and asks for manual review. A proposed gateway applies bounded retries only to transient failures, rate limits requests and caps request-body size. The local service is bound to loopback; authenticated TLS ingress is a deployment requirement, not implemented here.')
    add('Drift does not establish concept drift and never triggers automatic promotion. A candidate retrains on an approved mature-label window, passes leakage/schema tests and a forward-time holdout, and is compared on ranking, operational cost and subgroup performance. A human approves a canary; a regression restores the last validated artifact and threshold together. Versioned scores and delayed labels make incidents auditable.','small')
    new()
    head('6. Reproducibility and repository')
    add(f'<b>{"Public source" if publication_complete else "Repository (code publication pending)"}:</b> <link href="{REPO}"><u>{REPO}</u></link>')
    if publication_complete:
        add('The personal repository nupurkale78 contains source, tests, pinned dependencies and recorded evidence. Run from the repository root with Python 3.11. Training uses seed 42 and one native thread. Results reproduce for the stated software/data versions; timings vary by host.')
    else:
        add('<b>Publication status:</b> the public repository exists under nupurkale78, but code upload is pending. The prepared local project includes source, tests, pinned dependencies and experimental evidence. Publish that project before using the clone instructions or submitting this report; the repository link alone is not yet sufficient for evaluation.')
    if checks:
        add(f'Verification: {checks["tests_passed"]} behavior tests passed. An independent training replay exactly reproduced selection, validation/test metrics and bootstrap intervals.','small')
        ci=checks.get('ci')
        if ci and ci.get('conclusion')=='success':
            add(f'Fresh-install check: {esc(ci["os"])} / Python {esc(ci["python"])} passed package installation, dataset download, training, {ci["tests_passed"]} tests and monitoring at commit <font name="Courier">{esc(ci["commit"][:7])}</font>. <link href="{esc(ci["url"])}"><u>Successful public CI run</u></link>.','small')
    sub('6.1 Minimal reproduction' if publication_complete else '6.1 Reproduction after code publication')
    for cmd in ['git clone https://github.com/nupurkale78/mlme-credit-risk.git','cd mlme-credit-risk','python3.11 -m venv .venv','source .venv/bin/activate','python -m pip install -r requirements.txt','python scripts/download_data.py','export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1','python -m src.train','python -m pytest -q','OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m uvicorn \\\n  serving.app:app --host 127.0.0.1 --port 8000']:
        add(esc(cmd).replace('\n','<br/>'),'code')
    add('Run the following in a second activated terminal. The curl example needs the server; the measured ASGI/batch experiment runs independently without a socket:','small')
    for cmd in ['curl -s http://127.0.0.1:8000/predict -H "Content-Type: application/json" \\\n  --data @data/example_request.json','python -m serving.benchmark --transport asgi --heldout --batch ' + chr(92) + chr(10) + '  --requests 1000 --concurrency 1 8']:
        add(esc(cmd).replace('\n','<br/>'),'code')
    sub('6.2 Evidence map')
    story.append(table([['Path','Purpose'],['src/data_pipeline.py; src/train.py','Checksum validation, explicit partitions, fitted preprocessing and model export.'],['src/evaluate.py; src/monitor.py','Metrics/threshold policies and a standalone drift-check CLI.'],['serving/; tests/','Decoupled scorer, strict HTTP contracts, benchmark and behavior tests.'],['data/split_manifest.csv','Record IDs, feature fingerprints and fixed fold assignments.'],['results/training_metrics.json','Audit, selection, validation/test metrics, uncertainty and cost sensitivity.'],['results/benchmark.json / .csv','Benchmark context, percentiles, throughput and per-request timings.'],['artifacts/metadata.json','Feature order, model/version metadata, parameters and checksum.']],widths=[190,CW-190]))
    add('The exact source ZIP digest is:<br/><font name="Courier" size="8">'+audit['dataset_sha256']+'</font>. The downloader rejects changed source bytes. Missing local artifacts are rebuilt by training; independent scoring reloads the saved pipeline. The PDF builder checks artifact hashes, frozen choices and raw timing consistency; stale or mismatched evidence stops generation.','small')
    new()
    head('7. Interpretation and limitations')
    sub('Validation robustness: acceptance is not accuracy')
    add(f'After selection, the same {robustness["n"]:,} validation records were scored with simulated null patterns (seed {robustness["seed"]}). Model and threshold were unchanged; no test rows were scored. These are descriptive diagnostics on selection-used data, not a new unbiased evaluation.','small')
    scenarios=robustness['scenarios']
    display_scenarios=[('Complete inputs','complete'),('Three random fields null','random_3_null_per_row'),('PAY_0 null','PAY_0_null'),('Latest-month triplet null','latest_month_triplet_null')]
    story.append(table([['Validation scenario','AP','Recall','Flag flips']]+[[name,fmt(scenarios[key]['metrics']['average_precision']),pct(scenarios[key]['metrics']['recall']),pct(scenarios[key]['decision_flip_rate'])] for name,key in display_scenarios],widths=[218,78,101,CW-397]))
    add('The triplet is PAY_0, BILL_AMT1 and PAY_AMT1. Losing these three fields changes one in five flags and sharply reduces recall, despite satisfying the null-count contract. A critical-feed outage should trigger a proposed data-quality/manual-review gate; automatic imputation alone is insufficient. These simulated patterns do not establish robustness to real deployment missingness.','small')
    importance=robustness['permutation_importance']['features']
    add(f'Validation permutation sensitivity is largest for {esc(importance[0]["feature"])}: mean AP decrease {fmt(importance[0]["mean_ap_decrease"])} over five shuffles, versus {fmt(importance[1]["mean_ap_decrease"])} for {esc(importance[1]["feature"])}. This supports monitoring recent payment-state availability. Correlated features make marginal importance non-causal; shuffle variation is not a confidence interval.','small')
    sub('What remains unproven')
    add('One historical population and cutoff cannot validate present-day or future-cohort performance, geographic transfer or causal benefit from outreach. The bootstrap is conditional on one fit/split; the small candidate search does not establish an optimal model.','small')
    add('Balanced scores require independent calibration and proper scoring rules before probability-consuming use. The cost ratio is hypothetical and reviewer capacity is not optimized. Demographic exclusion does not establish fairness: representative cohorts and subgroup error/cost evaluation are still needed. This is a human-review prototype, not an automated lending system.','small')
    add('Verification boundary: the public CI run in Section 6 verifies a fresh online package installation and reproducibility on Ubuntu. Recorded serving timings remain in-process ASGI and file-to-file batch; network HTTP latency, cold starts and deployed monitoring were not measured.','small')
    sub('References')
    refs=[
    ('1','Yeh, I. (2009). Default of Credit Card Clients. UCI Machine Learning Repository. Dataset and CC BY 4.0 license.','https://doi.org/10.24432/C55S3H'),
    ('2','Scikit-learn 1.5 documentation. StratifiedGroupKFold: class-aware folds with non-overlapping groups.','https://scikit-learn.org/1.5/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html'),
    ('3','Scikit-learn 1.5 documentation. average_precision_score: non-interpolated AP definition.','https://scikit-learn.org/1.5/modules/generated/sklearn.metrics.average_precision_score.html'),
    ('4','FastAPI documentation. Request Body: Pydantic model validation and generated API schema.','https://fastapi.tiangolo.com/tutorial/body/'),
    ('5','Project source and experiment outputs. Reproduction commands, metadata, tests and raw evidence; repository publication status is stated in Section 6.','https://github.com/nupurkale78/mlme-credit-risk')]
    for n,title,url in refs:add(f'[{n}] {esc(title)} <link href="{url}"><u>Open reference</u></link>.','small')
    sub('Development transparency')
    add('AI assistance was used in implementation and technical writing. Dataset and library sources are attributed above. All quantitative results in this report are generated by executed project code; proposed deployment controls are explicitly distinguished from tested local behavior. This report does not claim unaided authorship.','small')
    OUT.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(OUT),pagesize=A4,rightMargin=M,leftMargin=M,topMargin=47,bottomMargin=43,title='Mini Production Payment-Risk System',author='Nupur Sudhir Kale',subject='Machine Learning Model Engineering - Graded Assignment 1')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    if not 6 <= doc.page <= 10:
        raise ValueError(f'Report has {doc.page} pages; expected the 6-10 page submission budget')
    print(OUT)


def render():
    import pypdfium2 as pdfium
    from PIL import Image,ImageOps,ImageDraw
    directory=ROOT/'docs/figures/rendered';directory.mkdir(parents=True,exist_ok=True)
    pdf=pdfium.PdfDocument(str(OUT));thumbs=[]
    for i,page in enumerate(pdf):
        im=page.render(scale=1.3).to_pil();im.save(directory/f'page_{i+1:02}.png')
        thumb=im.copy();thumb.thumbnail((300,425));tile=Image.new('RGB',(320,455),'#d7d7d7');tile.paste(thumb,((320-thumb.width)//2,10));ImageDraw.Draw(tile).text((10,435),f'Page {i+1}',fill='black');thumbs.append(tile)
    sheet=Image.new('RGB',(320*5,455*math.ceil(len(thumbs)/5)),'white')
    for i,thumb in enumerate(thumbs):sheet.paste(thumb,((i%5)*320,(i//5)*455))
    sheet.save(ROOT/'docs/figures/report_contact_sheet.png')
    print('Pages:',len(pdf))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--render',action='store_true');parser.add_argument('--publication-complete',action='store_true');args=parser.parse_args()
    build(publication_complete=args.publication_complete)
    if args.render:render()
