# SecureWatch IDS 🛡️
**Team Firewall — Cyber Defence Innovation Hackathon 2026**
York St John University, London | 22nd June 2026 | 09:00 – 17:00

> A network intrusion detection dashboard powered by Isolation Forest ML,
> built on real CICIDS2017 traffic data.

---

## Quick Start

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd firewall-ids

# 2. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Download CICIDS2017 dataset — place here:
#    data/raw/Wednesday-workingHours.pcap_ISCX.csv
#    Source: https://www.unb.ca/cic/datasets/ids-2017.html
#    Download: MachineLearningCSV.zip → extract Wednesday file

# 5. Train the model (run ONCE)
cd models
python train_model.py
cd ..

# 6. Launch the dashboard
streamlit run dashboard.py
```

Opens at **http://localhost:8501**

---

## Project Structure

```
firewall-ids/
│
├── data/
│   ├── raw/                    ← Place CICIDS CSV here
│   └── processed/              ← Auto-generated after training
│
├── models/
│   ├── train_model.py          ← Run once before demo
│   └── *.pkl                   ← Auto-generated model artefacts
│
├── src/
│   ├── preprocessor.py         ← Cleans CICIDS network data
│   └── detector.py             ← Isolation Forest detection engine
│
├── dashboard.py                ← Main Streamlit app
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Team Roles

| Member | Role | Owns |
|--------|------|------|
| Member 1 | ML Engineer | `src/detector.py`, `models/train_model.py` |
| Member 2 | Data Engineer | `src/preprocessor.py` |
| Member 3 | Frontend Lead | `dashboard.py` |
| Member 4 | Security Analyst | Severity thresholds, attack scenarios, testing |
| Member 5 | Presenter & Docs | README, slides, demo script, judge Q&A |

---

## How It Works

```
CICIDS2017 CSV
      ↓
preprocessor.py        Clean → Scale → Split
      ↓
train_model.py         Isolation Forest trains on benign traffic only
      ↓
detector.py            Flags anomalous flows → assigns severity
      ↓
dashboard.py           6 interactive panels visualising detections
```

---

## Dataset

Download **`MachineLearningCSV.zip`** from the CICIDS website.
Use **Wednesday** + **Friday** day files for best attack variety:

| File | Attacks Covered |
|------|----------------|
| `Wednesday-workingHours.pcap_ISCX.csv` | DoS ×4, Heartbleed |
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | DDoS, Port Scan, Botnet |

To combine both files before training, edit `RAW_DATA_PATH` in
`models/train_model.py` and run:

```python
import pandas as pd
wed = pd.read_csv('data/raw/Wednesday-workingHours.pcap_ISCX.csv')
fri = pd.read_csv('data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv')
combined = pd.concat([wed, fri], ignore_index=True)
combined.columns = combined.columns.str.strip()
combined.to_csv('data/raw/combined_training.csv', index=False)
```

---

## Tuning the Model

Edit thresholds in `src/detector.py`:

```python
# More sensitive (more alerts, higher false positive risk)
NetworkDetector(contamination=0.08)

# Less sensitive (fewer alerts, may miss subtle attacks)
NetworkDetector(contamination=0.03)
```

---

## Judge Q&A

**Why Isolation Forest?**
Rule-based systems only catch known attack patterns. Isolation Forest
learns what normal traffic looks like and detects novel threats —
including zero-day attacks that have never been seen before.

**Why not live packet capture?**
We work from pre-recorded CICIDS data for reliability. In production,
we would integrate with Zeek or Wireshark to feed live flows into
the same pipeline.

**What is your false positive rate?**
We tune the contamination parameter to the actual attack rate in the
dataset, minimising false positives. A high FPR causes alert fatigue —
analysts stop trusting the system.

**How would this scale?**
The model retrains periodically on new traffic. Deploy the pipeline
on cloud infrastructure (Azure/AWS) for horizontal scaling to
enterprise traffic volumes.

---

## Useful Commands

```bash
# Preprocess only
python src/preprocessor.py

# Train model
python models/train_model.py

# Run detector smoke test
python src/detector.py

# Launch dashboard
streamlit run dashboard.py
```
