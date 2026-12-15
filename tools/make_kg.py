"""Generate data/kg_seed.json: a seed bilingual diabetes-awareness knowledge graph.

Facts are paraphrased from public guideline recommendations (ADA Standards of Care
2026, WHO). They must be reviewed by clinicians before any publication claims them
as validated; the 'reviewed' flag is False for every edge.
"""
import json
from pathlib import Path

SOURCES = {
    "ADA26-S2": "ADA Standards of Care in Diabetes-2026, Sec. 2: Diagnosis and Classification of Diabetes",
    "ADA26-S3": "ADA Standards of Care in Diabetes-2026, Sec. 3: Prevention or Delay of Diabetes and Associated Comorbidities",
    "ADA26-S5": "ADA Standards of Care in Diabetes-2026, Sec. 5: Facilitating Positive Health Behaviors and Well-being",
    "ADA26-S6": "ADA Standards of Care in Diabetes-2026, Sec. 6: Glycemic Goals, Hypoglycemia, and Hyperglycemic Crises",
    "ADA26-S10": "ADA Standards of Care in Diabetes-2026, Sec. 10: Cardiovascular Disease and Risk Management",
    "ADA26-S11": "ADA Standards of Care in Diabetes-2026, Sec. 11: Chronic Kidney Disease and Risk Management",
    "ADA26-S12": "ADA Standards of Care in Diabetes-2026, Sec. 12: Retinopathy, Neuropathy, and Foot Care",
    "ADA26-S15": "ADA Standards of Care in Diabetes-2026, Sec. 15: Management of Diabetes in Pregnancy",
    "WHO11": "WHO 2011: Use of Glycated Haemoglobin (HbA1c) in the Diagnosis of Diabetes Mellitus",
    "WHO16": "WHO 2016: Global Report on Diabetes",
}

# id: (type, label_en, label_hi, label_hinglish, synonyms_en, gloss_en, gloss_hi)
N = {}
def node(i, t, en, hi, hl, syn=(), gloss_en="", gloss_hi=""):
    N[i] = dict(id=i, type=t, label_en=en, label_hi=hi, label_hl=hl, synonyms_en=list(syn),
                gloss_en=gloss_en, gloss_hi=gloss_hi)

# Conditions
node("dm", "Condition", "diabetes", "मधुमेह", "sugar ki bimari", ["diabetes mellitus", "high blood sugar disease"],
     "a long-term condition in which blood sugar stays higher than normal", "ऐसी लंबी बीमारी जिसमें खून में शुगर सामान्य से ज़्यादा रहती है")
node("t1dm", "Condition", "type 1 diabetes", "टाइप 1 मधुमेह", "type 1 sugar", ["type 1 diabetes mellitus", "insulin-dependent diabetes", "t1dm", "juvenile diabetes"],
     "diabetes caused by loss of the body's own insulin production", "शरीर का अपना इंसुलिन बनना बंद होने से होने वाला मधुमेह")
node("t2dm", "Condition", "type 2 diabetes", "टाइप 2 मधुमेह", "type 2 sugar", ["type 2 diabetes mellitus", "t2dm", "non-insulin-dependent diabetes", "adult-onset diabetes"],
     "the most common type, linked to insulin resistance", "सबसे आम प्रकार, जिसमें शरीर इंसुलिन का ठीक से उपयोग नहीं करता")
node("gdm", "Condition", "gestational diabetes", "गर्भावधि मधुमेह", "pregnancy mein sugar", ["gestational diabetes mellitus", "gdm", "diabetes in pregnancy"],
     "diabetes first found during pregnancy", "गर्भावस्था के दौरान पहली बार पाया गया मधुमेह")
node("pre", "Condition", "prediabetes", "पूर्व-मधुमेह", "pre-diabetes", ["pre-diabetes", "impaired fasting glucose", "impaired glucose tolerance", "borderline diabetes", "impaired fasting glycaemia"],
     "blood sugar higher than normal but not in the diabetes range", "शुगर सामान्य से ज़्यादा, पर अभी मधुमेह की सीमा से कम")
node("hypo", "Condition", "hypoglycemia", "हाइपोग्लाइसीमिया", "sugar kam hona", ["low blood sugar", "hypoglycaemia", "low blood glucose"],
     "blood sugar that is too low", "खून में शुगर का बहुत कम हो जाना")
node("dka", "Condition", "diabetic ketoacidosis", "डायबिटिक कीटोएसिडोसिस", "DKA", ["dka", "ketoacidosis"],
     "a dangerous emergency caused by lack of insulin", "इंसुलिन की कमी से होने वाली खतरनाक आपात स्थिति")
# Risk factors
node("obesity", "RiskFactor", "overweight and obesity", "मोटापा", "motapa", ["obesity", "overweight", "excess weight", "high bmi", "body mass index"],
     "carrying more body weight than is healthy", "स्वस्थ से ज़्यादा वज़न")
node("famhx", "RiskFactor", "family history of diabetes", "मधुमेह का पारिवारिक इतिहास", "parivar mein sugar", ["family history", "first-degree relative with diabetes", "parent with diabetes"], "", "")
node("inactivity", "RiskFactor", "physical inactivity", "शारीरिक निष्क्रियता", "kasrat na karna", ["sedentary lifestyle", "lack of exercise", "inactivity"], "", "")
node("age", "RiskFactor", "older age", "बढ़ती उम्र", "badhti umar", ["age", "aging", "older adults"], "", "")
node("gdmhx", "RiskFactor", "history of gestational diabetes", "गर्भावधि मधुमेह का इतिहास", "pehle pregnancy mein sugar", ["previous gestational diabetes"], "", "")
node("htn", "RiskFactor", "high blood pressure", "उच्च रक्तचाप", "high BP", ["hypertension", "high bp", "elevated blood pressure"], "", "")
node("lipids", "RiskFactor", "low HDL cholesterol or high triglycerides", "कम एचडीएल या अधिक ट्राइग्लिसराइड", "cholesterol gadbad", ["dyslipidemia", "low hdl", "high triglycerides"], "", "")
node("pcos", "RiskFactor", "polycystic ovary syndrome", "पॉलीसिस्टिक ओवरी सिंड्रोम", "PCOS", ["pcos", "polycystic ovarian syndrome"], "", "")
node("asian", "RiskFactor", "South Asian or Asian ancestry", "दक्षिण एशियाई मूल", "Asian log", ["asian", "south asian", "indian ancestry", "asian american"], "", "")
node("cvdhx", "RiskFactor", "history of cardiovascular disease", "हृदय रोग का इतिहास", "dil ki bimari ka itihas", ["history of heart disease"], "", "")
# Symptoms
node("polyuria", "Symptom", "frequent urination", "बार-बार पेशाब आना", "baar baar peshab", ["polyuria", "urinating often", "frequent urination"], "", "")
node("polydipsia", "Symptom", "excessive thirst", "बहुत प्यास लगना", "bahut pyaas", ["polydipsia", "increased thirst", "excessive thirst"], "", "")
node("wtloss", "Symptom", "unexplained weight loss", "बिना कारण वज़न घटना", "vazan ghatna", ["unexplained weight loss", "weight loss"], "", "")
node("blurred", "Symptom", "blurred vision", "धुंधला दिखना", "dhundhla dikhna", ["blurred vision", "blurry vision"], "", "")
node("fatigue", "Symptom", "tiredness", "थकान", "thakaan", ["fatigue", "tiredness"], "", "")
node("slowheal", "Symptom", "slow-healing sores", "घाव का देर से भरना", "ghaav der se bharna", ["slow healing", "slow-healing wounds"], "", "")
# Complications
node("retino", "Complication", "diabetic retinopathy", "डायबिटिक रेटिनोपैथी", "aankh ke parde ko nuksan", ["retinopathy", "eye damage", "diabetic eye disease"],
     "damage to the back of the eye caused by diabetes", "मधुमेह से आँख के पर्दे को होने वाला नुकसान")
node("ckd", "Complication", "diabetic kidney disease", "मधुमेह जनित गुर्दा रोग", "kidney kharab hona", ["nephropathy", "kidney disease", "chronic kidney disease", "diabetic nephropathy"], "", "")
node("neuro", "Complication", "diabetic neuropathy", "डायबिटिक न्यूरोपैथी", "pairon mein sunnapan", ["neuropathy", "nerve damage", "peripheral neuropathy"], "", "")
node("footulcer", "Complication", "diabetic foot ulcer", "मधुमेह से पैर का घाव", "pair ka ghaav", ["foot ulcer", "foot ulcers", "amputation"], "", "")
node("cvd", "Complication", "heart disease and stroke", "हृदय रोग और स्ट्रोक", "dil ki bimari, stroke", ["cardiovascular disease", "heart attack", "stroke", "heart disease"], "", "")
# Tests
node("a1c", "DiagnosticTest", "HbA1c test", "एचबीए1सी जाँच", "HbA1c test", ["hba1c", "a1c", "glycated hemoglobin", "glycated haemoglobin", "glycosylated hemoglobin", "hemoglobin a1c"],
     "a blood test that shows average blood sugar over the past 2 to 3 months", "खून की जाँच जो पिछले 2 से 3 महीनों की औसत शुगर बताती है")
node("fpg", "DiagnosticTest", "fasting plasma glucose test", "खाली पेट प्लाज़्मा ग्लूकोज़ जाँच", "khali pet sugar test", ["fasting plasma glucose", "fasting blood sugar", "fasting glucose", "fpg"],
     "blood sugar measured after at least 8 hours without food", "कम से कम 8 घंटे बिना खाए मापी गई शुगर")
node("ogtt", "DiagnosticTest", "oral glucose tolerance test", "मौखिक ग्लूकोज़ सहनशीलता जाँच", "glucose peekar test", ["ogtt", "glucose tolerance test", "2-hour plasma glucose", "75-g ogtt"],
     "blood sugar measured 2 hours after drinking 75 g of glucose", "75 ग्राम ग्लूकोज़ पीने के 2 घंटे बाद मापी गई शुगर")
node("rpg", "DiagnosticTest", "random plasma glucose test", "किसी भी समय की शुगर जाँच", "random sugar test", ["random plasma glucose", "random blood sugar", "random glucose"], "", "")
node("uacr", "DiagnosticTest", "urine albumin and eGFR tests", "पेशाब में एल्ब्यूमिन और ईजीएफआर जाँच", "kidney test", ["urine albumin", "uacr", "egfr", "albuminuria", "kidney function test"], "", "")
node("eyeexam", "DiagnosticTest", "dilated eye examination", "आँखों की विस्तृत जाँच", "aankh ki jaanch", ["eye exam", "retinal exam", "dilated eye exam", "fundus examination"], "", "")
node("footexam", "DiagnosticTest", "foot examination", "पैरों की जाँच", "pair ki jaanch", ["foot exam", "foot examination", "monofilament test"], "", "")
# Lifestyle factors
node("activity", "LifestyleFactor", "physical activity", "शारीरिक गतिविधि", "roz chalna, vyayam", ["exercise", "physical activity", "walking", "aerobic activity"], "", "")
node("wtloss_i", "LifestyleFactor", "weight loss", "वज़न कम करना", "vazan kam karna", ["losing weight", "weight reduction", "weight management"], "", "")
node("diet", "LifestyleFactor", "healthy eating pattern", "संतुलित आहार", "santulit khana", ["healthy diet", "diet", "nutrition", "eating pattern", "medical nutrition therapy"], "", "")
node("smoking", "LifestyleFactor", "tobacco use", "तंबाकू सेवन", "tambaku", ["smoking", "tobacco", "cigarettes"], "", "")
node("dsmes", "LifestyleFactor", "diabetes self-management education", "मधुमेह स्व-प्रबंधन शिक्षा", "sugar ki dekhbhal seekhna", ["dsmes", "self-management education", "diabetes education"], "", "")
# Red flags
node("rf_hypo", "RedFlag", "signs of low blood sugar (shaking, sweating, confusion)", "कम शुगर के लक्षण (काँपना, पसीना, भ्रम)", "sugar kam hone ke lakshan",
     ["shakiness", "sweating", "confusion", "hypoglycemia symptoms"], "", "")
node("rf_severe_hypo", "RedFlag", "severe low blood sugar needing help from another person", "गंभीर हाइपोग्लाइसीमिया", "behoshi, daura",
     ["unconsciousness", "seizure", "severe hypoglycemia", "passing out"], "", "")
node("rf_dka", "RedFlag", "signs of diabetic ketoacidosis (vomiting, abdominal pain, fast breathing)", "डीकेए के लक्षण (उल्टी, पेट दर्द, तेज़ साँस)", "ulti, pet dard, tez saans",
     ["vomiting", "abdominal pain", "fruity breath", "rapid breathing", "ketones"], "", "")
node("rf_foot", "RedFlag", "foot wound that is not healing or looks infected", "पैर का संक्रमित या न भरने वाला घाव", "pair ka ghaav na bharna",
     ["foot infection", "non-healing foot wound", "gangrene"], "", "")
# Populations
node("preg", "Population", "pregnant people", "गर्भवती महिलाएँ", "pregnant mahilaayein", ["pregnancy", "pregnant women", "pregnant"], "", "")
node("asian_adults", "Population", "Asian adults", "एशियाई वयस्क", "Asian log", ["asian americans", "asian adults"], "", "")
node("adults", "Population", "adults", "वयस्क", "bade log", ["all adults", "adults"], "", "")

# Thresholds: id -> (test, condition, comparator, value_text, unit, alt)
TH = {}
def th(i, test, cond, text_en, text_hi, values, unit, rel="indicates"):
    TH[i] = dict(test=test, cond=cond, text_en=text_en, text_hi=text_hi, values=values, unit=unit, rel=rel)
    node(i, "Threshold", text_en, text_hi, text_en, [], "", "")

th("th_a1c_dm", "a1c", "dm", "HbA1c of 6.5% or higher", "HbA1c 6.5% या उससे अधिक", [6.5, 48], "% (48 mmol/mol)")
th("th_a1c_pre", "a1c", "pre", "HbA1c of 5.7% to 6.4%", "HbA1c 5.7% से 6.4%", [5.7, 6.4, 39, 47], "% (39-47 mmol/mol)")
th("th_fpg_dm", "fpg", "dm", "fasting plasma glucose of 126 mg/dL (7.0 mmol/L) or higher", "खाली पेट शुगर 126 mg/dL (7.0 mmol/L) या अधिक", [126, 7.0], "mg/dL")
th("th_fpg_pre", "fpg", "pre", "fasting plasma glucose of 100 to 125 mg/dL (5.6 to 6.9 mmol/L)", "खाली पेट शुगर 100 से 125 mg/dL", [100, 125, 5.6, 6.9], "mg/dL")
th("th_ogtt_dm", "ogtt", "dm", "2-hour plasma glucose of 200 mg/dL (11.1 mmol/L) or higher during a 75-g OGTT", "OGTT में 2 घंटे की शुगर 200 mg/dL या अधिक", [200, 11.1, 75, 2], "mg/dL")
th("th_ogtt_pre", "ogtt", "pre", "2-hour plasma glucose of 140 to 199 mg/dL (7.8 to 11.0 mmol/L) during a 75-g OGTT", "OGTT में 2 घंटे की शुगर 140 से 199 mg/dL", [140, 199, 7.8, 11.0, 75, 2], "mg/dL")
th("th_rpg_dm", "rpg", "dm", "random plasma glucose of 200 mg/dL (11.1 mmol/L) or higher with classic symptoms", "लक्षणों के साथ किसी भी समय की शुगर 200 mg/dL या अधिक", [200, 11.1], "mg/dL")
th("th_hypo1", "rpg", "hypo", "glucose below 70 mg/dL (3.9 mmol/L) is level 1 hypoglycemia", "70 mg/dL से कम शुगर (स्तर 1 हाइपोग्लाइसीमिया)", [70, 3.9, 54, 1], "mg/dL")
th("th_hypo2", "rpg", "hypo", "glucose below 54 mg/dL (3.0 mmol/L) is level 2 hypoglycemia", "54 mg/dL से कम शुगर (स्तर 2 हाइपोग्लाइसीमिया)", [54, 3.0, 2], "mg/dL")
th("th_a1c_goal", "a1c", "dm", "an HbA1c goal below 7% is appropriate for many nonpregnant adults with diabetes", "कई वयस्कों के लिए HbA1c लक्ष्य 7% से कम", [7], "%", rel="goal")

E = []
def edge(h, r, t, src, note_en="", note_hi=""):
    E.append(dict(h=h, r=r, t=t, sources=src if isinstance(src, list) else [src], reviewed=False,
                  text_en=note_en, text_hi=note_hi))

for c in ("t1dm", "t2dm", "gdm"):
    edge(c, "isA", "dm", "ADA26-S2")
for rf in ("obesity", "famhx", "inactivity", "age", "gdmhx", "htn", "lipids", "pcos", "asian", "cvdhx", "pre"):
    edge(rf, "riskFactorFor", "t2dm", ["ADA26-S2", "WHO16"])
edge("smoking", "riskFactorFor", "t2dm", "ADA26-S5")
edge("obesity", "riskFactorFor", "gdm", "ADA26-S15")
edge("pre", "mayProgressTo", "t2dm", ["ADA26-S3", "ADA26-S2"])
edge("gdm", "mayProgressTo", "t2dm", ["ADA26-S15", "ADA26-S2"], "People who had gestational diabetes have a higher lifelong risk of type 2 diabetes.")
for s in ("polyuria", "polydipsia", "wtloss", "blurred"):
    edge("dm", "presentsWith", s, "ADA26-S2", "")
for s in ("fatigue", "slowheal"):
    edge("dm", "presentsWith", s, "WHO16")
for comp in ("retino", "ckd", "neuro", "cvd", "footulcer"):
    edge("dm", "mayLeadTo", comp, ["ADA26-S10", "ADA26-S11", "ADA26-S12", "WHO16"])
edge("neuro", "mayLeadTo", "footulcer", "ADA26-S12")
for t in ("a1c", "fpg", "ogtt", "rpg"):
    edge("dm", "diagnosedBy", t, ["ADA26-S2"] + (["WHO11"] if t == "a1c" else []))
for t in ("a1c", "fpg", "ogtt"):
    edge("pre", "diagnosedBy", t, "ADA26-S2")
edge("gdm", "diagnosedBy", "ogtt", "ADA26-S15", "Pregnant people not previously diagnosed are tested for gestational diabetes at 24-28 weeks of gestation.")
for i, d in TH.items():
    special = d["cond"] == "hypo" or d["rel"] == "goal"
    src1 = "ADA26-S6" if special else ["ADA26-S2"] + (["WHO11"] if i == "th_a1c_dm" else [])
    txt = (d["text_en"][0].upper() + d["text_en"][1:] + ".") if special else ""
    edge(d["test"], "hasThreshold", i, src1, txt)
    edge(i, d["rel"] if d["rel"] == "goal" else "indicates", d["cond"], "ADA26-S6" if special else "ADA26-S2", txt)
edge("activity", "reducesRiskOf", "t2dm", ["ADA26-S3", "ADA26-S5"], "At least 150 minutes per week of moderate-intensity physical activity, such as brisk walking, is recommended.")
edge("wtloss_i", "reducesProgressionOf", "pre", "ADA26-S3", "In people with prediabetes and overweight, losing about 7% of body weight through a structured lifestyle program lowers the risk of type 2 diabetes.")
edge("diet", "reducesRiskOf", "t2dm", ["ADA26-S3", "ADA26-S5"])
edge("activity", "reducesProgressionOf", "pre", "ADA26-S3")
edge("smoking", "worsens", "cvd", "ADA26-S5", "People with diabetes are advised not to use tobacco.")
edge("dsmes", "improves", "dm", "ADA26-S5", "All people with diabetes should take part in diabetes self-management education and support.")
edge("retino", "detectedBy", "eyeexam", "ADA26-S12", "People with type 2 diabetes should have a dilated eye examination at diagnosis and then regularly, at least every 1-2 years if no retinopathy is found.")
edge("ckd", "detectedBy", "uacr", "ADA26-S11", "Urine albumin and estimated glomerular filtration rate (eGFR) should be checked at least once a year.")
edge("footulcer", "preventedBy", "footexam", "ADA26-S12", "A comprehensive foot examination is recommended at least once a year.")
edge("neuro", "detectedBy", "footexam", "ADA26-S12")
edge("dm", "urgentSign", "rf_hypo", "ADA26-S6", "Shakiness, sweating and confusion can be signs of low blood sugar and need prompt treatment.")
edge("dm", "urgentSign", "rf_severe_hypo", "ADA26-S6", "Severe hypoglycemia with confusion or unconsciousness requiring another person's help is an emergency.")
edge("t1dm", "urgentSign", "rf_dka", "ADA26-S6", "Vomiting, abdominal pain and rapid breathing with high blood sugar can signal diabetic ketoacidosis, an emergency.")
edge("dm", "urgentSign", "rf_foot", "ADA26-S12", "A foot wound that is not healing or looks infected needs prompt medical attention.")
edge("hypo", "occursIn", "dm", "ADA26-S6", "Low blood sugar (hypoglycemia) can occur in people with diabetes, especially those using insulin or certain other glucose-lowering medicines.")
edge("preg", "modifiesAdviceFor", "dm", "ADA26-S15")
edge("adults", "screeningRecommended", "t2dm", "ADA26-S2", "Testing for prediabetes and type 2 diabetes is recommended for all adults starting at age 35, and earlier for adults with overweight or obesity and one or more risk factors; if results are normal, testing is repeated at least every 3 years.")
edge("asian_adults", "screeningRecommended", "t2dm", "ADA26-S2", "For Asian American individuals, testing is recommended at a lower body mass index cut-off of 23 kg/m2 rather than 25 kg/m2.")
edge("pre", "monitoredBy", "a1c", "ADA26-S2", "People with prediabetes should be tested at least once a year.")
edge("htn", "worsens", "cvd", "ADA26-S10", "For many people with diabetes the blood pressure goal is below 130/80 mmHg.")

# default verbalisations
REL_EN = {"isA": "is a type of", "riskFactorFor": "is a risk factor for", "mayProgressTo": "may progress to",
          "presentsWith": "can cause", "mayLeadTo": "can lead to", "diagnosedBy": "can be diagnosed with",
          "hasThreshold": "has the guideline cut-off", "indicates": "indicates", "goal": "is a common treatment goal in",
          "reducesRiskOf": "lowers the risk of", "reducesProgressionOf": "can slow progression of",
          "worsens": "worsens", "improves": "helps manage", "detectedBy": "is detected by", "preventedBy": "is prevented with",
          "urgentSign": "has the urgent warning sign", "modifiesAdviceFor": "changes advice for", "screeningRecommended": "should be tested for",
          "monitoredBy": "is monitored with", "occursIn": "can occur in"}
for e in E:
    if not e["text_en"]:
        h, t = N[e["h"]]["label_en"], N[e["t"]]["label_en"]
        if e["r"] == "indicates":
            e["text_en"] = f"An {h} indicates {t}." if h.lower().startswith(("hba1c", "a1c")) else f"A {h} indicates {t}."
        elif e["r"] == "hasThreshold":
            e["text_en"] = f"Guideline cut-off for the {h}: {t}."
        else:
            e["text_en"] = f"{h[0].upper() + h[1:]} {REL_EN[e['r']]} {t}."
    if not e["text_hi"]:
        e["text_hi"] = f"{N[e['h']]['label_hi']} → {N[e['t']]['label_hi']}"

kg = dict(version="seed-0.1", note="Seed graph for the DiaSetu experiments. Facts paraphrased from ADA Standards of Care 2026 and WHO documents; NOT yet clinician-reviewed.",
          sources=SOURCES, nodes=list(N.values()), edges=E, thresholds=TH)
out = Path(__file__).resolve().parents[1] / "data" / "kg_seed.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(kg, ensure_ascii=False, indent=1))
print(f"nodes={len(N)} edges={len(E)} thresholds={len(TH)} -> {out}")
