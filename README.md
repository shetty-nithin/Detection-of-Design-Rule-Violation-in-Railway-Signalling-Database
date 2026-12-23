# Detection-of-Design-Rule-Violation-in-Railway-Signalling-Database

A decision-support prototype that reads a railway signalling project database (XML), represents it as a graph, and ranks the objects most likely to violate each design rule.

> **Triage, not approval.** The tool points a verification engineer to where to look first. A low score never certifies a design.

---

## Table of Contents

- [Motivation](#motivation)
- [Architecture](#architecture)
- [XML Reader](#xml-reader)
- [Graph Construction](#graph-construction)
- [Model](#model)
- [Training](#training)
- [Scoring a New Project](#scoring-a-new-project)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)

---

## Motivation

A signalling project database holds hundreds of objects (signals, tracks, platforms, blocks, routes etc...) linked by references. A design guideline defines many rules over these objects, and verification engineers check them manually, rule by rule. This is slow, repetitive and depends on individual experience.

The objective of this project is to learn, from previously verified projects, what a rule violation looks like in the database, and to point the verifier to the suspect objects of a new project.

The system takes **only the project database (XML)** as input.

---

## Architecture

```
                           SyDB XML
                               |
                               v
                          XML READER
                               |
                               v
                     ONE TABLE PER SECTION
                               |
                               v
                        GRAPH BUILDER
                               |
              +----------------+----------------+
              v                                 v
        OBJECT FEATURES                     TYPED EDGES
    (one vector per node)           (references + track order)
              |                                 |
              +----------------+----------------+
                               v
                    2-LAYER RELATIONAL GCN
                               |
                               v
               RULE EMBEDDING + FiLM + SCORE HEAD
                               |
                               v
                   SCORE PER OBJECT PER RULE
                               |
              +----------------+----------------+
              v                                 v
       MAX OVER OBJECTS                  RANKED SUSPECT LIST
        = RULE SCORE                      (score.py -> Excel)
              |
              v
     BCE LOSS vs OK / NOK LABEL
```

---

## XML Reader

`sydb/loader.py` turns each first-level XML section (Signals, Tracks, Platforms, ...) into a table: one row per object, one column per field.

| XML construct | Becomes |
|---|---|
| `<Signal ID="12" Name="S12">` | columns `.ID`, `.Name` |
| `<Kp Value="5"/>` | column `Kp.Value` |
| `<ESP_ID_List><ESP_ID>2</ESP_ID><ESP_ID>7</ESP_ID></ESP_ID_List>` | `ESP_ID_List = "2;7"` |
| `<PSD_ID_Not_Defined>0</PSD_ID_Not_Defined>` | `PSD_ID` = missing (no reference) |

Cleaning: administrative sections are excluded, the text `None` and empty strings become missing values, duplicate column names are made unique, and empty rows are dropped. A pickle cache makes repeated loads instant.

Loaded on the four real projects, about 40,000 objects in total, each project in under a second.

| Project | Size (MB) | Sections kept | Objects | Columns |
|---|---|---|---|---|
| abidjan | 4.4 | 84 | 7,821 | 1,494 |
| bhopal | 7.4 | 104 | 10,234 | 1,690 |
| indore | 8.2 | 101 | 12,841 | 1,642 |
| lyon | 6.9 | 94 | 9,337 | 1,549 |

Run `python show_loader.py --data data` to see the reader in action.

---

## Graph Construction

`sydb/graph.py` builds one heterogeneous graph per project.

**Nodes:** every object of every section.

**Node features** (names, IDs and free text are never used):

| Column type | Feature |
|---|---|
| numeric | robust z-score (median/MAD, clipped to ±10) + missing flag |
| boolean | 0/1 + missing flag |
| category | rarity `-ln(frequency) / 3` + missing flag |
| reference | present flag + resolved flag (does the ID exist?) |
| geometry (5) | KP order sign, log length, length mismatch, relative position in track, outside-track flag |

**Edges:**

- Typed reference edges, inferred from `*_ID` / `*_ID_List` columns, each with a reverse edge. The target section is inferred from the data (at least 90 % of the values must exist as IDs in that section) and from the column name. If it stays ambiguous, no edge is made.
- `next` / `prev` edges between neighbouring objects along each track, with the signed log distance as edge attribute.

**Shared schema:** one schema is learned from all projects together, so every project has the same feature layout and a trained model can be applied to a new project.

---

## Model

`sydb/model.py`, plain PyTorch (no graph library needed).

1. **Per-table encoder:** a linear layer maps each section's feature vector to a common size `d`.
2. **2-layer R-GCN:** relation-specific message passing with basis decomposition (8 bases), an edge-attribute term, mean aggregation, residual connection and LayerNorm. After two layers every object knows its 2-hop neighbourhood.
3. **Rule conditioning:** each rule has a learned embedding. FiLM uses it to scale and shift the object embeddings (`h * (1 + gamma) + beta`).
4. **Score head:** a small MLP gives one score per object per rule.

One network serves all rules. A new rule needs only a new embedding.

---

## Training

`train.py`. Labels are **per rule per project** (OK / NOK), not per object. Training therefore uses multiple-instance pooling:

```
rule score = max over objects of the object score
loss       = binary cross-entropy(rule score, OK/NOK label)   (labelled rules only)
```

A rule is violated if at least one object violates it. Training pushes up the best object on NOK rules and pushes down every object on OK rules.

Small-data safeguards: basis decomposition, weight decay, dropout, a small hidden size, gradient clipping, and a final bias that starts at "OK".

---

## Scoring a New Project

`score.py` takes only the new XML and writes an Excel file:

- **Summary:** per rule, the highest object score and a tier (`SUSPECT` ≥ 0.5, `NEEDS REVIEW` ≥ 0.1, otherwise `likely OK`).
- **Suspects:** the top objects per rule, with section, object name and score.

If the new project lacks sections the model was trained on, they are filled as empty and a warning is printed.

---

## Installation

```bash
git clone https://github.com/shetty-nithin/Detection-of-Design-Rule-Violation-in-Railway-Signalling-Database
cd sydb_gnn
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requirements: `torch`, `pandas`, `numpy`, `scikit-learn`, `openpyxl`.

Place each project under `data/<name>/` with exactly these file names (the folder is git-ignored because the data is confidential):

```
data/<name>/sydb.xml
data/<name>/labels.xlsx        A = rule, B = OK / NOK, C = comment
```

---

## Usage

```bash
# 1. Look at the XML reader
python show_loader.py --data data

# 2. Train and evaluate
python train.py --data data --out runs/real
#    options: --epochs 30 --seeds 3 --d 32 --lr 0.002
#             --exclude_rules Rule_A,Rule_B   (rules that need customer documents)

# 3. Score a new project (no labels needed)
python score.py --sydb NEW_PROJECT.xml --model runs/real --out suspects.xlsx --top 15
```

Training writes `model.pt`, `spec.pkl`, `predictions.csv`, `results.txt` and `results.json` into `runs/real/`. Keep `model.pt` and `spec.pkl` together: the weights only work with the feature layout stored in `spec.pkl`.

---
