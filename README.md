# SecureWatch 🛡️
### Apex Cybernetics — Cyber Defence Innovation Hackathon 2026

A unified dashboard combining **network intrusion detection** (Theme 2)
and **secure document monitoring** (Theme 4) into one correlated
security view.

---

## Quick Start

```bash
# 1. Clone and enter the repo
git clone <your-repo-url>
cd apex-cybernetics-securewatch

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the CICIDS2017 dataset and place a day-file here:
#    data/raw/Wednesday-workingHours.pcap_ISCX.csv
#    (Source: https://www.unb.ca/cic/datasets/ids-2017.html)

# 5. Train the network detection model (run once)
cd models
python train_model.py
cd ..

# 6. Launch the dashboard
streamlit run dashboard.py
```

The dashboard opens automatically in your browser at `http://localhost:8501`.

---

## Project Structure

```
apex-cybernetics-securewatch/
├── data/
│   ├── raw/              # Place downloaded CICIDS CSVs here
│   └── processed/        # Auto-generated cleaned data
├── models/
│   ├── train_model.py    # Run this once to train + save the model
│   └── *.pkl             # Auto-generated trained model + scaler
├── src/
│   ├── document_simulator.py   # Generates synthetic document logs
│   ├── preprocessor.py         # Cleans CICIDS network data
│   └── detector.py             # Both detection layers + correlation engine
├── dashboard.py           # Main Streamlit app — run this to demo
├── requirements.txt
└── README.md
```

---

## Team

| Member | Role | Owns |
|---|---|---|
| 1 | ML Engineer | `detector.py` (NetworkDetector), model tuning |
| 2 | Data Engineer | `preprocessor.py`, `document_simulator.py` |
| 3 | Frontend Lead | `dashboard.py` layout & visuals |
| 4 | Security Analyst | Attack scenarios, alert thresholds, `detector.py` (severity logic) |
| 5 | Presenter & Docs | This README, slide deck, demo script |

---

## How It Works

1. **Network Layer** — Isolation Forest trained on CICIDS2017 traffic
   flags anomalous connections (port scans, DDoS, brute force).
2. **Document Layer** — Z-score + rule-based detection flags suspicious
   file access (off-hours, bulk downloads, large transfers, sensitive docs).
3. **Correlation Engine** — Links document alerts to nearby network
   alerts within a 60-minute window, surfacing one unified incident
   instead of disconnected signals.

---

## Known Limitations (be upfront about these with judges)

- Document access logs are **synthetically generated**, not from a real
  enterprise system — this is a proof of concept.
- We work from **pre-recorded CICIDS CSV data**, not live packet capture.
- Correlation logic uses a simple time-window match rather than deep
  behavioural correlation used in production SIEM tools.

---

## Useful Commands

```bash
# Re-run document log generation only
python src/document_simulator.py

# Re-run preprocessing + scaler fitting only
python src/preprocessor.py

# Re-train the model after changing parameters
python models/train_model.py
```
