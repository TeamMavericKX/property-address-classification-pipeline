# Property Address Classification Pipeline

An end-to-end machine learning pipeline for classifying Indian property addresses into predefined categories. This repository contains the complete project: data, exploratory analysis, preprocessing, feature engineering, model training, evaluation, and deployment-ready artifacts.

## Problem Statement

Classify raw Indian property address strings into one of five categories:

| Category | Training Samples | Description | Example Pattern |
|---|---|---|---|
| `flat` | 3,260 (34.5%) | Apartments, flats in residential buildings/societies | "Flat No 301, 3rd Floor, A-Wing, ABC CHS" |
| `houseorplot` | 2,868 (30.4%) | Individual houses, plots, duplexes, villas | "Plot No 107, Scheme Jamana Vihar, Jaipur" |
| `others` | 1,221 (12.9%) | Ambiguous, incomplete, or unclassifiable addresses | "Test", `{"status": "error"}`, "Na Na" |
| `commercial unit` | 1,088 (11.5%) | Shops, stalls, offices, showrooms | "Shop No 850, Shradhha Complex, First Floor" |
| `landparcel` | 1,005 (10.6%) | Raw land, agricultural land, survey-number entries | "Sy. No. 1388/1, Mandal Mangalagiri, Village Chebrolu" |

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

## Approach: How I Solved It

### Phase 1: Deep Forensic Data Analysis

Before writing any model code, I performed a thorough forensic analysis:

- Catalogued every type of noise across 9,442 training samples
- Built keyword frequency tables per category to quantify discriminative power
- Found near-perfect signals: `flat` -> flat (97%+), `shop` -> commercial unit (97%+)
- Found dangerous ambiguity: `plot` appears heavily in 3+ categories, `survey` in 4 categories
- Analyzed the `others` class composition: JSON errors, bare city names, incomplete addresses, property numbers only

### Phase 2: 13-Step Text Preprocessing Pipeline

Each step was designed for a specific noise pattern discovered in Phase 1:

| Step | What It Does | Why |
|---|---|---|
| 1 | JSON garbage detection | 5 entries are literally `{"status": "error"}` |
| 2 | Unicode NFKD normalization | Decompose smart quotes, ligatures |
| 3 | Smart quote -> ASCII | `\u201c \u201d` -> `"`, `\u2018 \u2019` -> `'` |
| 4 | Strip non-ASCII | Remove Indic script fragments that won't generalize |
| 5 | Lowercase | Unify mixed casing |
| 6 | Whitespace normalization | Collapse `\n`, `\r`, `\t`, multi-spaces |
| 7 | Na placeholder removal | Standalone "Na" tokens (NOT "Nagar") |
| 8 | Abbreviation normalization | 30+ patterns: `Sy. No.` -> `survey_no`, etc. |
| 9 | PIN code removal | 6-digit codes = geographic noise |
| 10 | Long number removal | Plot/survey numbers (4+ digits) don't generalize |
| 11 | Punctuation cleanup | Keep hyphens ("flat-301", "a-wing") |
| 12 | Final whitespace cleanup | Trim and collapse |
| 13 | Near-empty detection | <3 chars after cleaning -> `garbage_entry` |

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

### Phase 4: Model Training & Selection

4 models trained with balanced class weights:
1. **Logistic Regression** — linear baseline
2. **Linear SVM** — often best for high-dimensional sparse text
3. **Random Forest** (300 trees) — captures non-linear interactions
4. **Gradient Boosting** (200 estimators) — sequential error correction

Best model selected by **Macro F1** (ensures minority classes get fair weight), then fine-tuned via **GridSearchCV** with stratified cross-validation.

### Phase 5: Robustness & Security Audit

- 8-point vulnerability audit (data leakage, edge cases, prediction consistency, code quality)
- 20+ adversarial edge case stress test
- Injection pattern testing (SQL, XSS, template injection)
- Overfitting analysis and cross-validation stability check

## Pipeline Architecture

```
Raw Address Text
       |
       v
[Text Preprocessing — 13-step pipeline]
  Unicode normalization -> ASCII encoding -> Lowercase
  Whitespace normalization -> Na removal -> Abbreviation normalization
  PIN code removal -> Number removal -> Garbage detection
       |
       v
[Feature Engineering — Hybrid approach]
  TF-IDF (5000 features, bigrams, sublinear TF)
  + 23 domain-specific keyword features
  + StandardScaler on keyword features
  -> Sparse matrix concatenation
       |
       v
[Model Training & Selection]
  4 models compared -> Best selected by Macro F1
  -> GridSearchCV hyperparameter tuning
  -> Stratified cross-validation
       |
       v
[Evaluation & Audit]
  Classification report + Confusion matrix
  Per-class F1 + Confidence distribution
  Overfitting check + CV stability
  Edge case stress test + Security audit
       |
       v
[Artifacts]
  classifier_model.pkl + tfidf_vectorizer.pkl
  label_encoder.pkl + keyword_scaler.pkl
  predict.py (standalone inference)
```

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
│   └── keyword_scaler.pkl                     # Fitted feature scaler
├── property_address_classifier.ipynb           # Full pipeline notebook
├── predict.py                                  # Standalone prediction script
├── approach.txt                                # Methodology report
├── confusion_matrix.png                        # Confusion matrix heatmap
├── model_comparison.png                        # Model comparison chart
├── per_class_f1.png                            # Per-class F1 scores
├── AI_ML intern Assignment.pdf                 # Original assignment brief
├── LICENSE
└── README.md
```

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

## Author

**Kishore Muruganantham**
- GitHub: [@KishoreMuruganantham](https://github.com/KishoreMuruganantham)
- Email: kishore.muruganantham@gmail.com
