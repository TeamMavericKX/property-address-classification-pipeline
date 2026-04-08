<h1 align="center">Property Address Classification Pipeline</h1>

<p align="center">
  <em>An end-to-end ML pipeline for classifying Indian property addresses into predefined categories</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/License-MIT-green?logo=opensourceinitiative&logoColor=white" alt="License">
  <img src="https://img.shields.io/badge/Macro_F1-0.88-blueviolet" alt="Macro F1">
  <img src="https://img.shields.io/badge/Accuracy-89.62%25-success" alt="Accuracy">
</p>

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [The Challenge: Why This Problem Is Hard](#the-challenge-why-this-problem-is-hard)
- [Approach: How I Solved It](#approach-how-i-solved-it)
  - [Phase 1: Deep Forensic Data Analysis](#phase-1-deep-forensic-data-analysis)
  - [Phase 2: 13-Step Text Preprocessing Pipeline](#phase-2-13-step-text-preprocessing-pipeline)
  - [Phase 3: Hybrid Feature Engineering](#phase-3-hybrid-feature-engineering)
  - [Phase 4: Model Training & Selection](#phase-4-model-training--selection)
  - [Phase 5: Robustness & Security Audit](#phase-5-robustness--security-audit)
- [Pipeline Architecture](#pipeline-architecture)
- [Results](#results)
- [Data Challenges & Solutions](#data-challenges--solutions)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Key Design Decisions](#key-design-decisions)
- [Author](#author)

---

## Problem Statement

Classify raw Indian property address strings into one of five categories:

| Category | Training Samples | Description | Example Pattern |
|---|---|---|---|
| `flat` | 3,260 (34.5%) | Apartments, flats in residential buildings/societies | "Flat No 301, 3rd Floor, A-Wing, ABC CHS" |
| `houseorplot` | 2,868 (30.4%) | Individual houses, plots, duplexes, villas | "Plot No 107, Scheme Jamana Vihar, Jaipur" |
| `others` | 1,221 (12.9%) | Ambiguous, incomplete, or unclassifiable addresses | "Test", `{"status": "error"}`, "Na Na" |
| `commercial unit` | 1,088 (11.5%) | Shops, stalls, offices, showrooms | "Shop No 850, Shradhha Complex, First Floor" |
| `landparcel` | 1,005 (10.6%) | Raw land, agricultural land, survey-number entries | "Sy. No. 1388/1, Mandal Mangalagiri, Village Chebrolu" |

---

## The Challenge: Why This Problem Is Hard

Indian property addresses are not structured data — they are free-text strings filled with:

- **Mixed casing** — some all-lowercase, some Title Case, no consistency
- **Embedded newlines and tabs** — 14.5% of entries had `\n` or `\t` mid-string
- **Non-ASCII characters** — smart quotes, en-dashes, Devanagari/Bengali script fragments, replacement characters
- **Placeholder garbage** — `Na Na Na`, `{"status": "error"}`, `"Test"`, `"Not Available"`, `"top up"`
- **Dozens of abbreviations** — `Sy. No.`, `R.S. No.`, `T.P.`, `F.P.`, `C.S. No.`, `Ofc`, `Nr`, `Opp`, `Vill`, `Dist`, `Teh`
- **PIN codes** mixed into text (6,367 entries with 6-digit codes)
- **Long numeric sequences** — plot/survey/khasra numbers that don't generalize
- **Extreme length variation** — from 4 characters (`"Test"`) to 724 characters (full legal deed text)
- **Label noise** — "flat" appearing in `houseorplot` entries (legitimate: "flat number" in a plot deed), "shop" in street names

The two hardest classification boundaries:
1. **`landparcel` vs `houseorplot`** — Both share land vocabulary (survey numbers, khasra, village, mandal). The difference: `landparcel` = raw land with NO structure. `houseorplot` = land WITH a dwelling mentioned.
2. **`others` vs everything** — Defined by the *absence* of clear signals. Short, vague, broken entries.

---

## Approach: How I Solved It

### Phase 1: Deep Forensic Data Analysis

Before writing any model code, I performed a thorough forensic analysis:

- Catalogued every type of noise across 9,442 training samples
- Built keyword frequency tables per category to quantify discriminative power
- Found near-perfect signals: `flat` → flat (97%+), `shop` → commercial unit (97%+)
- Found dangerous ambiguity: `plot` appears heavily in 3+ categories, `survey` in 4 categories
- Analyzed the `others` class composition: JSON errors, bare city names, incomplete addresses, property numbers only

---

### Phase 2: 13-Step Text Preprocessing Pipeline

Each step was designed for a specific noise pattern discovered in Phase 1:

| Step | What It Does | Why |
|---|---|---|
| 1 | JSON garbage detection | 5 entries are literally `{"status": "error"}` |
| 2 | Unicode NFKD normalization | Decompose smart quotes, ligatures |
| 3 | Smart quote → ASCII | `" "` → `"`, `' '` → `'` |
| 4 | Strip non-ASCII | Remove Indic script fragments that won't generalize |
| 5 | Lowercase | Unify mixed casing |
| 6 | Whitespace normalization | Collapse `\n`, `\r`, `\t`, multi-spaces |
| 7 | Na placeholder removal | Standalone "Na" tokens (NOT "Nagar") |
| 8 | Abbreviation normalization | 30+ patterns: `Sy. No.` → `survey_no`, etc. |
| 9 | PIN code removal | 6-digit codes = geographic noise |
| 10 | Long number removal | Plot/survey numbers (4+ digits) don't generalize |
| 11 | Punctuation cleanup | Keep hyphens ("flat-301", "a-wing") |
| 12 | Final whitespace cleanup | Trim and collapse |
| 13 | Near-empty detection | <3 chars after cleaning → `garbage_entry` |

---

### Phase 3: Hybrid Feature Engineering

Combined statistical text features with domain expertise:

**TF-IDF Features (5,000 dimensions)**
- Unigrams + bigrams capture phrases like "flat no", "shop no", "plot no"
- Sublinear TF scaling prevents high-frequency terms from dominating
- Min DF=3, Max DF=95% for noise/ubiquity filtering

**23 Hand-Crafted Domain Features**

| Feature Group | Features | What They Detect |
|---|---|---|
| Flat indicators | `has_flat`, `has_wing`, `has_apartment`, `has_chs`, `has_floor`, `has_tower` | Apartment/society language |
| House indicators | `has_house`, `has_plot`, `has_scheme` | Residential plot/dwelling language |
| Commercial indicators | `has_shop`, `has_office`, `has_complex_market` | Commercial property language |
| Land indicators | `has_khasra`, `has_survey`, `has_mouza`, `has_gat_gut`, `has_land_terms` | Revenue/land record language |
| Structure signal | `has_any_structure` | **KEY**: Distinguishes `landparcel` (no structure) from `houseorplot` (has dwelling) |
| Meta features | `is_garbage`, `text_length`, `word_count`, `digit_ratio`, `has_unit` | Address quality signals |

---

### Phase 4: Model Training & Selection

4 models trained with balanced class weights:
1. **Logistic Regression** — linear baseline
2. **Linear SVM** — often best for high-dimensional sparse text
3. **Random Forest** (300 trees) — captures non-linear interactions
4. **Gradient Boosting** (200 estimators) — sequential error correction

Best model selected by **Macro F1** (ensures minority classes get fair weight), then fine-tuned via **GridSearchCV** with stratified cross-validation.

---

### Phase 5: Robustness & Security Audit

- 8-point vulnerability audit (data leakage, edge cases, prediction consistency, code quality)
- 20+ adversarial edge case stress test
- Injection pattern testing (SQL, XSS, template injection)
- Overfitting analysis and cross-validation stability check

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["🔤 Raw Address\nText"] --> B["🧹 13-Step\nPreprocessing"]
    B --> C["⚙️ Feature\nEngineering"]
    C --> D["🤖 Model\nTraining"]
    D --> E["📊 Evaluation\n& Selection"]
    E --> F["🎯 Prediction"]

    style A fill:#4A90D9,stroke:#2C5F8A,color:#fff
    style B fill:#E67E22,stroke:#BA6418,color:#fff
    style C fill:#27AE60,stroke:#1E8449,color:#fff
    style D fill:#8E44AD,stroke:#6C3483,color:#fff
    style E fill:#E74C3C,stroke:#C0392B,color:#fff
    style F fill:#2ECC71,stroke:#27AE60,color:#fff
```

<table>
<tr>
<td width="50%">

**Preprocessing** (13 steps)
- Unicode normalization → ASCII encoding
- Lowercase → Whitespace normalization
- Na removal → Abbreviation normalization
- PIN code removal → Number removal
- Garbage detection

</td>
<td width="50%">

**Feature Engineering** (hybrid)
- TF-IDF: 5,000 features, bigrams, sublinear TF
- 23 domain-specific keyword features
- StandardScaler on keyword features
- Sparse matrix concatenation

</td>
</tr>
</table>

---

## Results

### Model Comparison

| Model | Macro F1 | Accuracy |
|---|---|---|
| Logistic Regression | 0.86 | 0.88 |
| Linear SVM | 0.87 | 0.89 |
| **Random Forest** | **0.88** | **0.8962** |
| Gradient Boosting | 0.87 | 0.89 |

> **Best Model**: Random Forest — selected by Macro F1, fine-tuned via GridSearchCV with stratified cross-validation.

### Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

### Model Comparison Chart

![Model Comparison](model_comparison.png)

### Per-Class F1 Scores

![Per-Class F1](per_class_f1.png)

### Confidence Distribution

![Confidence Distribution](confidence_distribution.png)

---

## Data Challenges & Solutions

| Issue | Count | Solution |
|---|---|---|
| JSON error strings (`{"status": "error"}`) | 5 | Detected and mapped to `garbage_entry` token |
| Embedded newlines/tabs | 1,370 (14.5%) | Normalized to single spaces |
| Multiple consecutive spaces | 747 (7.9%) | Collapsed to single space |
| Very short addresses (<20 chars) | 30 | Kept as-is; model learns `others` pattern |
| Non-ASCII characters (smart quotes, Indic) | 152 | Unicode NFKD + ASCII encoding |
| "Na" placeholders | 25+ heavy cases | Standalone "Na" tokens removed |
| 6-digit PIN codes | 6,367 | Removed (geographic noise, not property-type signal) |
| Long number sequences (4+ digits) | Many | Removed (plot/survey numbers don't generalize) |
| All-lowercase entries | 1,438 (15.2%) | Entire corpus lowercased for consistency |
| Very long addresses (>500 chars) | 90 | Kept; TF-IDF handles naturally |

---

## Repository Structure

```
property-address-classification-pipeline/
├── data/
│   ├── task_dataset - training_dataset.csv     # 9,442 training samples
│   └── task_dataset - validation_dataset.csv   # 2,361 validation samples
├── best_model/
│   ├── classifier_model.pkl                    # Trained classifier
│   ├── tfidf_vectorizer.pkl                    # Fitted TF-IDF vectorizer
│   ├── label_encoder.pkl                       # Fitted label encoder
│   └── keyword_scaler.pkl                      # Fitted feature scaler
├── property_address_classifier.ipynb           # Full pipeline notebook
├── predict.py                                  # Standalone prediction script
├── approach.txt                                # Methodology report
├── confusion_matrix.png                        # Confusion matrix heatmap
├── model_comparison.png                        # Model comparison chart
├── per_class_f1.png                            # Per-class F1 scores
├── confidence_distribution.png                 # Prediction confidence distribution
├── AI_ML intern Assignment.pdf                 # Original assignment brief
├── LICENSE
└── README.md
```

---

## Quick Start

### Prerequisites

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### Run Predictions

```python
from predict import predict

addresses = [
    "Flat-301, Floor-3, A-Wing, Sarthana Jakatnaka Surat 395006",
    "Plot No. 107, Scheme Jamana Vihar, Jagatpura, Jaipur",
    "Shop No 850, Shradhha Complex, First Floor, Rajkot",
    "Sy. No. 1388/1, Mandal Mangalagiri, Near Old Shiv Mandir",
    "Test entry with nothing useful",
]

results = predict(addresses)
for addr, category in zip(addresses, results):
    print(f"{category:20s} | {addr}")
```

### Reproduce the Full Pipeline

1. Open `property_address_classifier.ipynb`
2. Ensure the CSV files are in the `data/` directory (or adjust paths)
3. Run all cells sequentially
4. Trained model and artifacts will be saved to `best_model/`

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| **Classical ML over Deep Learning** | 9,442 samples is too small for transformers. TF-IDF + domain features outperforms — faster, interpretable, no GPU |
| **Balanced class weights (not SMOTE)** | Native sklearn parameter, simpler and more robust than synthetic oversampling |
| **Abbreviation normalization** | 30+ Indian property abbreviations carry classification signal when unified |
| **PIN code removal** | Geographic signal adds noise for property-*type* classification |
| **No stop word removal** | Would remove "no" (as in "Plot No", "Flat No") — a critical classification term |
| **Structure-presence feature** | Key discriminator between `landparcel` and `houseorplot` |
| **Macro F1 for model selection** | Ensures minority classes get equal importance |

---

<p align="center">
  <strong>Built with</strong><br>
  Python · scikit-learn · pandas · NumPy · matplotlib · seaborn
</p>

<p align="center">
  <strong>Author</strong><br>
  <a href="https://github.com/KishoreMuruganantham">Kishore Muruganantham</a><br>
  kishore.muruganantham@gmail.com
</p>
