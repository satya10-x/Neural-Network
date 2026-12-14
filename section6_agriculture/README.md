# Section 6: Intelligent Agriculture — Multi-Sensor Crop Growth & Stress Prediction

## Overview
This project builds an end-to-end, leak-free experimental benchmark investigating whether multi-sensor environmental and canopy measurements can predict crop biomass accumulation and stage-adjusted low-growth alerts (`suboptimal_growth`), and how performance degrades under realistic missingness and sensor faults.

## Verified Real Public Dataset
- **Name:** *Dwarf tomato trials in a research vertical farm facility: climate, yield and crop related data* (Righini, I., Karpe, M., & Marcelis, L. F. M., Wageningen University & Research)
- **URL:** https://data.4tu.nl/datasets/1ab846cb-c590-4220-9da7-f17e2217f96c/1 (`DOI: 10.4121/1ab846cb-c590-4220-9da7-f17e2217f96c.v1`)
- **License:** CC BY 4.0
- **Size:** 465 destructive crop samples joined with 40,046 hourly indoor microclimate sensor records across **14 cultivar-trial runs** (`Red` F12414 & `Orange` F13469B) inside **7 independent climate chambers** over 2021–2022.
- **Splitting:** All train/validation/test splits and 3-fold CV group strictly by `chamber_id` (`4` train / `1` val / `2` test) so no chamber's sensor stream ever appears in both training and evaluation.

## Setup
```bash
python3 -m pip install -r requirements.txt
```

## Run Commands & Approximate CPU Runtime (Apple M1)
1. **Run unit tests (`6` verification checks):**
   ```bash
   python3 -m unittest test_agri.py -v
   ```
   *(Approx. ~4–8 seconds)*

2. **Quick smoke benchmark (`2` seeds, compact missingness/noise sweep):**
   ```bash
   python3 -u main.py --quick
   ```
   *(Approx. ~30–60 seconds)*

3. **Medium benchmark (`5` seeds, full mechanisms/imputation/ablations/generalization):**
   ```bash
   python3 -u main.py --medium
   ```
   *(Approx. ~2–4 minutes)*

4. **Full benchmark (`7` seeds, denser permutation importance):**
   ```bash
   python3 -u main.py --full
   ```
   *(Approx. ~4–7 minutes)*

5. **Interactive Decision-Support Demo:**
   ```bash
   python3 -u main.py --demo
   ```

## Outputs
All CSV tables, `hardware_info.json`, and 300-DPI PNG plots are written to `results/`.
