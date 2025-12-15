# Unit Commitment with Renewable Uncertainty

**Assignment 2 - Course 46750: Optimization in Modern Power Systems**  
**Author:** Andres Ruiz Rada (s247207)  
**Institution:** Technical University of Denmark  
**Date:** Fall 2025

---

## Project Overview

This project implements optimization models for day-ahead unit commitment of a thermal power portfolio with wind generation uncertainty.

### Problem Statement

A power plant portfolio operator must decide:
- **Which thermal units to commit** (turn ON/OFF) for each hour
- **How much power each unit should produce** to meet demand
- **When to start up expensive peaker units** for backup capacity

The challenge: Wind production is uncertain, and commitment decisions must be made 12-18 hours before real-time operation.

### Models Implemented

| Model | Description | Key Feature |
|-------|-------------|-------------|
| **Model 1** | Deterministic UC | Perfect foresight (mean wind forecast) |
| **Model 2** | Stochastic UC | Two-stage with 5 wind scenarios |

---

## Directory Structure

```
assignment2_package/
├── README.md                 # This file
├── uc_models.py             # Main optimization models
├── data/                    # Extracted data files
│   ├── demand_jan15_2021.csv
│   ├── wind_scenarios_jan15_2021.csv
│   ├── generator_parameters.csv
│   ├── scenario_probabilities.csv
│   └── model_parameters.csv
├── figures/                 # Generated figures
│   ├── figure1_commitment_comparison.png
│   ├── figure2_dispatch_costs.png
│   └── figure3_scenario_analysis.png
└── results/                 # Numerical results
    ├── model_comparison_summary.csv
    ├── commitment_schedules.csv
    └── dispatch_deterministic.csv
```

---

## Quick Start

### Prerequisites

```bash
# Python 3.8+
pip install pandas numpy matplotlib gurobipy
```

### Running the Code

```bash

# Run the optimization models
python uc_models.py
```

### Expected Output

```
======================================================================
UNIT COMMITMENT MODELS - ASSIGNMENT 2
======================================================================

[MODEL 1] Deterministic Unit Commitment
    ✓ OPTIMAL SOLUTION FOUND
    - Total Cost:    €589,669.87
    - Fuel Cost:     €581,791.87
    - Startup Cost:  €7,878.00

[MODEL 2] Stochastic Unit Commitment (Two-Stage)
    ✓ OPTIMAL SOLUTION FOUND
    - Expected Cost:      €601,010.97
    - Load Shedding:      12.1 MWh

[COMPARISON]
    HEDGING COST: €11,341.10 (1.9% increase)
    - OCGT: 2h (det) → 5h (stoch) [+3h]
```

---

## System Configuration

### Thermal Generators

| Unit | Capacity | Min Gen | Fuel Cost | Startup Cost | Min Up | Min Down | Role |
|------|----------|---------|-----------|--------------|--------|----------|------|
| Coal | 270 MW | 100 MW | €35/MWh | €5,000 | 6h | 4h | Base load |
| CCGT | 400 MW | 120 MW | €55/MWh | €2,500 | 4h | 3h | Mid-merit |
| OCGT | 90 MW | 20 MW | €95/MWh | €378 | 1h | 1h | Peaker |

**Total thermal capacity:** 760 MW

### Wind Generation

- **Installed capacity:** 200 MW
- **Scenarios:** 5 (based on historical years 2018-2022)
- **Probability:** 20% each (equal weighting)

### Demand Profile

- **Date:** January 15, 2021 (representative winter weekday)
- **Source:** Irish SEM (AI_Demand dataset)
- **Scaled:** 12% of original to match 3-unit system

---

## Data Sources

- **Generator data:** Irish SEM PUBLICGEN dataset (2021 Week 29)
- **Demand data:** AI_Demand_20182030_5base_years.csv
- **Wind data:** ROI_Wind_5base_years_20182030.csv
- **Date used:** January 15, 2021 (representative winter weekday)

---
