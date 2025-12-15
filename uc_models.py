"""
Unit Commitment Models - Assignment 2
=====================================
Course 46750: Optimization in Modern Power Systems
Author: Andres Ruiz Rada (s247207)
Technical University of Denmark - Fall 2025

This script implements two unit commitment models:
- Model 1: Deterministic UC with technical constraints
- Model 2: Two-stage Stochastic UC with wind uncertainty

USAGE:
------
1. First run extract_data.py to generate data files (or use provided data/)
2. Then run this script: python uc_models.py

REQUIREMENTS:
-------------
- Python 3.8+
- gurobipy (Gurobi optimizer with valid license)
- pandas, numpy, matplotlib

OUTPUT:
-------
- Console output with optimization results
- Figures saved to figures/ directory
- Results saved to results/ directory
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import gurobipy as gp
from gurobipy import GRB
import os
import sys

# =============================================================================
# CONFIGURATION
# =============================================================================

DATA_DIR = './data'
FIGURES_DIR = './figures'
RESULTS_DIR = './results'

# Create output directories
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data():
    """
    Load all data from CSV files.
    
    Returns:
        dict: Dictionary containing all model data
    """
    print("\n[DATA] Loading data from CSV files...")
    
    # Check if data directory exists
    if not os.path.exists(DATA_DIR):
        print(f"ERROR: Data directory '{DATA_DIR}' not found!")
        print("Please run 'python extract_data.py' first to generate the data files.")
        sys.exit(1)
    
    # Load demand
    demand_df = pd.read_csv(f'{DATA_DIR}/demand_jan15_2021.csv')
    demand = demand_df['demand_scaled_MW'].values
    
    # Load wind scenarios
    wind_df = pd.read_csv(f'{DATA_DIR}/wind_scenarios_jan15_2021.csv')
    wind_scenarios = {}
    for s in range(1, 6):
        wind_scenarios[s] = wind_df[f'scenario_{s}_MW'].values
    
    # Load generator parameters
    gen_df = pd.read_csv(f'{DATA_DIR}/generator_parameters.csv')
    generators = {}
    for _, row in gen_df.iterrows():
        generators[row['unit']] = {
            'Pmax': row['Pmax_MW'],
            'Pmin': row['Pmin_MW'],
            'cost': row['fuel_cost_EUR_MWh'],
            'startup': row['startup_cost_EUR'],
            'min_up': row['min_up_time_h'],
            'min_down': row['min_down_time_h']
        }
    
    # Load scenario probabilities
    prob_df = pd.read_csv(f'{DATA_DIR}/scenario_probabilities.csv')
    scenario_probs = dict(zip(prob_df['scenario'], prob_df['probability']))
    
    # Load model parameters
    params_df = pd.read_csv(f'{DATA_DIR}/model_parameters.csv')
    params = dict(zip(params_df['parameter'], params_df['value']))
    
    print(f"    ✓ Demand: {len(demand)} hours ({demand.min():.1f} - {demand.max():.1f} MW)")
    print(f"    ✓ Wind scenarios: {len(wind_scenarios)} scenarios")
    print(f"    ✓ Generators: {list(generators.keys())}")
    
    return {
        'demand': demand,
        'generators': generators,
        'wind_scenarios': wind_scenarios,
        'scenario_probs': scenario_probs,
        'wind_capacity': float(params['wind_capacity_MW']),
        'VOLL': float(params['VOLL_EUR_MWh']),
        'T': int(params['time_horizon_hours'])
    }


# =============================================================================
# MODEL 1: DETERMINISTIC UNIT COMMITMENT
# =============================================================================

def solve_deterministic_uc(data, wind_forecast=None):
    """
    Solve deterministic unit commitment with technical constraints.
    
    Mathematical Formulation:
    -------------------------
    min  Σᵢ Σₜ (Cᵢᶠᵘᵉˡ · pᵢₜ + Cᵢˢᵘ · vᵢₜ)
    
    s.t. Σᵢ pᵢₜ + Wₜ ≥ Dₜ                    (power balance)
         Pᵢᵐⁱⁿ · uᵢₜ ≤ pᵢₜ ≤ Pᵢᵐᵃˣ · uᵢₜ    (generation limits)
         vᵢₜ ≥ uᵢₜ - uᵢ,ₜ₋₁                  (startup detection)
         minimum up/down time constraints
    
    Args:
        data: Dictionary with demand, generators, wind data
        wind_forecast: Wind production profile (if None, use mean of scenarios)
    
    Returns:
        Dictionary with results
    """
    T = data['T']
    generators = data['generators']
    demand = data['demand']
    
    # Use mean wind if not specified
    if wind_forecast is None:
        wind_forecast = np.mean(
            [data['wind_scenarios'][s] for s in data['wind_scenarios']], 
            axis=0
        )
    
    # Create model
    m = gp.Model("DeterministicUC")
    m.Params.OutputFlag = 0  # Suppress solver output
    
    units = list(generators.keys())
    
    # =========================
    # DECISION VARIABLES
    # =========================
    u = {}  # Commitment status (binary): 1 if unit i is ON at time t
    p = {}  # Power output (continuous): MW produced by unit i at time t
    v = {}  # Startup indicator (binary): 1 if unit i starts up at time t
    
    for i in units:
        for t in range(T):
            u[i, t] = m.addVar(vtype=GRB.BINARY, name=f"u_{i}_{t}")
            p[i, t] = m.addVar(lb=0, name=f"p_{i}_{t}")
            v[i, t] = m.addVar(vtype=GRB.BINARY, name=f"v_{i}_{t}")
    
    # =========================
    # OBJECTIVE FUNCTION
    # =========================
    # Minimize total cost = fuel cost + startup cost
    fuel_cost = gp.quicksum(
        generators[i]['cost'] * p[i, t] 
        for i in units for t in range(T)
    )
    startup_cost = gp.quicksum(
        generators[i]['startup'] * v[i, t] 
        for i in units for t in range(T)
    )
    m.setObjective(fuel_cost + startup_cost, GRB.MINIMIZE)
    
    # =========================
    # CONSTRAINTS
    # =========================
    for t in range(T):
        # (1) Power balance: generation + wind >= demand
        m.addConstr(
            gp.quicksum(p[i, t] for i in units) + wind_forecast[t] >= demand[t],
            name=f"balance_{t}"
        )
        
        for i in units:
            # (2) Generation limits: Pmin * u <= p <= Pmax * u
            m.addConstr(
                p[i, t] >= generators[i]['Pmin'] * u[i, t], 
                name=f"pmin_{i}_{t}"
            )
            m.addConstr(
                p[i, t] <= generators[i]['Pmax'] * u[i, t], 
                name=f"pmax_{i}_{t}"
            )
            
            # (3) Startup detection: v[t] >= u[t] - u[t-1]
            if t == 0:
                m.addConstr(v[i, t] >= u[i, t], name=f"startup_{i}_{t}")
            else:
                m.addConstr(
                    v[i, t] >= u[i, t] - u[i, t-1], 
                    name=f"startup_{i}_{t}"
                )
            
            # (4) Minimum up time
            min_up = generators[i]['min_up']
            if t >= min_up:
                m.addConstr(
                    gp.quicksum(u[i, tau] for tau in range(t - min_up + 1, t + 1)) 
                    >= min_up * v[i, t],
                    name=f"minup_{i}_{t}"
                )
            
            # (5) Minimum down time
            min_down = generators[i]['min_down']
            if t >= min_down:
                m.addConstr(
                    gp.quicksum(1 - u[i, tau] for tau in range(t - min_down + 1, t + 1)) 
                    >= min_down * (u[i, t-1] - u[i, t] + v[i, t]) if t > 0 else 0,
                    name=f"mindown_{i}_{t}"
                )
    
    # =========================
    # SOLVE
    # =========================
    m.optimize()
    
    if m.Status == GRB.OPTIMAL:
        results = {
            'status': 'optimal',
            'objective': m.ObjVal,
            'commitment': {i: [u[i, t].X for t in range(T)] for i in units},
            'dispatch': {i: [p[i, t].X for t in range(T)] for i in units},
            'startup': {i: [v[i, t].X for t in range(T)] for i in units},
            'wind_used': wind_forecast,
            'demand': demand,
            'fuel_cost': sum(
                generators[i]['cost'] * p[i, t].X 
                for i in units for t in range(T)
            ),
            'startup_cost': sum(
                generators[i]['startup'] * v[i, t].X 
                for i in units for t in range(T)
            ),
            'solve_time': m.Runtime,
            'num_variables': m.NumVars,
            'num_constraints': m.NumConstrs
        }
    else:
        results = {'status': 'infeasible'}
    
    return results


# =============================================================================
# MODEL 2: STOCHASTIC UNIT COMMITMENT
# =============================================================================

def solve_stochastic_uc(data):
    """
    Solve two-stage stochastic unit commitment with wind uncertainty.
    
    Two-Stage Formulation:
    ----------------------
    Stage 1 (here-and-now): Commitment decisions uᵢₜ, vᵢₜ
                           Made BEFORE wind uncertainty is revealed
                           Same for all scenarios (non-anticipativity)
    
    Stage 2 (wait-and-see): Dispatch decisions pᵢₜₛ
                           Made AFTER wind is observed
                           Can be different for each scenario
    
    Mathematical Formulation:
    -------------------------
    min  Σᵢ Σₜ Cᵢˢᵘ · vᵢₜ + Σₛ πₛ [Σᵢ Σₜ Cᵢᶠᵘᵉˡ · pᵢₜₛ + Σₜ VOLL · ℓₜₛ]
    
    s.t. Σᵢ pᵢₜₛ + Wₜₛ + ℓₜₛ ≥ Dₜ           ∀t,s (power balance)
         Pᵢᵐⁱⁿ · uᵢₜ ≤ pᵢₜₛ ≤ Pᵢᵐᵃˣ · uᵢₜ   ∀i,t,s (generation limits)
         + technical constraints on uᵢₜ, vᵢₜ
    
    Args:
        data: Dictionary with demand, generators, wind scenarios
    
    Returns:
        Dictionary with results
    """
    T = data['T']
    generators = data['generators']
    demand = data['demand']
    wind_scenarios = data['wind_scenarios']
    scenario_probs = data['scenario_probs']
    VOLL = data['VOLL']
    
    # Create model
    m = gp.Model("StochasticUC")
    m.Params.OutputFlag = 0
    
    units = list(generators.keys())
    scenarios = list(wind_scenarios.keys())
    
    # =========================
    # STAGE 1 VARIABLES (scenario-independent)
    # =========================
    u = {}  # Commitment (binary)
    v = {}  # Startup indicator
    
    for i in units:
        for t in range(T):
            u[i, t] = m.addVar(vtype=GRB.BINARY, name=f"u_{i}_{t}")
            v[i, t] = m.addVar(vtype=GRB.BINARY, name=f"v_{i}_{t}")
    
    # =========================
    # STAGE 2 VARIABLES (scenario-dependent)
    # =========================
    p = {}   # Power output per scenario
    ls = {}  # Load shedding per scenario
    
    for s in scenarios:
        for i in units:
            for t in range(T):
                p[i, t, s] = m.addVar(lb=0, name=f"p_{i}_{t}_{s}")
        for t in range(T):
            ls[t, s] = m.addVar(lb=0, name=f"ls_{t}_{s}")
    
    # =========================
    # OBJECTIVE FUNCTION
    # =========================
    expected_cost = gp.LinExpr()
    
    # Startup costs (same across scenarios - Stage 1 decision)
    startup_cost = gp.quicksum(
        generators[i]['startup'] * v[i, t] 
        for i in units for t in range(T)
    )
    expected_cost += startup_cost
    
    # Expected fuel costs and load shedding penalty (Stage 2)
    for s in scenarios:
        prob = scenario_probs[s]
        fuel_cost_s = gp.quicksum(
            generators[i]['cost'] * p[i, t, s] 
            for i in units for t in range(T)
        )
        ls_cost_s = gp.quicksum(VOLL * ls[t, s] for t in range(T))
        expected_cost += prob * (fuel_cost_s + ls_cost_s)
    
    m.setObjective(expected_cost, GRB.MINIMIZE)
    
    # =========================
    # CONSTRAINTS
    # =========================
    
    # Stage 2 constraints (per scenario)
    for s in scenarios:
        wind = wind_scenarios[s]
        for t in range(T):
            # Power balance (with load shedding for feasibility)
            m.addConstr(
                gp.quicksum(p[i, t, s] for i in units) + wind[t] + ls[t, s] >= demand[t],
                name=f"balance_{t}_{s}"
            )
            
            for i in units:
                # Generation limits (linked to Stage 1 commitment)
                m.addConstr(
                    p[i, t, s] >= generators[i]['Pmin'] * u[i, t], 
                    name=f"pmin_{i}_{t}_{s}"
                )
                m.addConstr(
                    p[i, t, s] <= generators[i]['Pmax'] * u[i, t], 
                    name=f"pmax_{i}_{t}_{s}"
                )
    
    # Stage 1 technical constraints (scenario-independent)
    for i in units:
        for t in range(T):
            # Startup detection
            if t == 0:
                m.addConstr(v[i, t] >= u[i, t], name=f"startup_{i}_{t}")
            else:
                m.addConstr(
                    v[i, t] >= u[i, t] - u[i, t-1], 
                    name=f"startup_{i}_{t}"
                )
            
            # Minimum up time
            min_up = generators[i]['min_up']
            if t >= min_up:
                m.addConstr(
                    gp.quicksum(u[i, tau] for tau in range(t - min_up + 1, t + 1)) 
                    >= min_up * v[i, t],
                    name=f"minup_{i}_{t}"
                )
            
            # Minimum down time
            min_down = generators[i]['min_down']
            if t >= min_down:
                m.addConstr(
                    gp.quicksum(1 - u[i, tau] for tau in range(t - min_down + 1, t + 1)) 
                    >= min_down * (u[i, t-1] - u[i, t] + v[i, t]) if t > 0 else 0,
                    name=f"mindown_{i}_{t}"
                )
    
    # =========================
    # SOLVE
    # =========================
    m.optimize()
    
    if m.Status == GRB.OPTIMAL:
        # Calculate load shedding per scenario
        load_shedding = {
            s: [ls[t, s].X for t in range(T)]
            for s in scenarios
        }
        total_ls = sum(sum(load_shedding[s]) for s in scenarios)
        
        results = {
            'status': 'optimal',
            'objective': m.ObjVal,
            'commitment': {i: [u[i, t].X for t in range(T)] for i in units},
            'startup': {i: [v[i, t].X for t in range(T)] for i in units},
            'dispatch': {
                s: {i: [p[i, t, s].X for t in range(T)] for i in units}
                for s in scenarios
            },
            'load_shedding': load_shedding,
            'total_load_shedding': total_ls,
            'wind_scenarios': wind_scenarios,
            'demand': demand,
            'scenario_probs': scenario_probs,
            'startup_cost': sum(
                generators[i]['startup'] * v[i, t].X 
                for i in units for t in range(T)
            ),
            'expected_fuel_cost': sum(
                scenario_probs[s] * sum(
                    generators[i]['cost'] * p[i, t, s].X 
                    for i in units for t in range(T)
                )
                for s in scenarios
            ),
            'solve_time': m.Runtime,
            'num_variables': m.NumVars,
            'num_constraints': m.NumConstrs
        }
    else:
        results = {'status': 'infeasible'}
    
    return results


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def create_figure1_commitment_comparison(det_results, stoch_results, save_path):
    """
    Figure 1: Commitment Schedule Comparison (Gantt chart style)
    Shows which units are committed in each hour for both models.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    
    units = list(det_results['commitment'].keys())
    T = len(det_results['commitment'][units[0]])
    
    colors = {'Coal': '#8B4513', 'CCGT': '#4169E1', 'OCGT': '#FF6347'}
    
    # Deterministic
    ax1 = axes[0]
    for idx, unit in enumerate(units):
        commitment = det_results['commitment'][unit]
        for t in range(T):
            if commitment[t] > 0.5:
                ax1.barh(idx, 1, left=t, height=0.6, color=colors[unit], 
                        edgecolor='black', linewidth=0.5)
    
    ax1.set_yticks(range(len(units)))
    ax1.set_yticklabels(units)
    ax1.set_ylabel('Generator')
    ax1.set_title('Model 1: Deterministic Unit Commitment\n(Perfect Wind Forecast)', 
                  fontsize=11, fontweight='bold')
    ax1.set_xlim(-0.5, T-0.5)
    ax1.grid(axis='x', alpha=0.3)
    ax1.text(0.98, 0.95, f"Total Cost: €{det_results['objective']:,.0f}", 
             transform=ax1.transAxes, ha='right', va='top', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Stochastic
    ax2 = axes[1]
    for idx, unit in enumerate(units):
        commitment = stoch_results['commitment'][unit]
        for t in range(T):
            if commitment[t] > 0.5:
                ax2.barh(idx, 1, left=t, height=0.6, color=colors[unit], 
                        edgecolor='black', linewidth=0.5)
    
    ax2.set_yticks(range(len(units)))
    ax2.set_yticklabels(units)
    ax2.set_ylabel('Generator')
    ax2.set_xlabel('Hour of Day')
    ax2.set_title('Model 2: Stochastic Unit Commitment\n(Wind Uncertainty with 5 Scenarios)', 
                  fontsize=11, fontweight='bold')
    ax2.set_xlim(-0.5, T-0.5)
    ax2.set_xticks(range(0, T, 2))
    ax2.grid(axis='x', alpha=0.3)
    ax2.text(0.98, 0.95, f"Expected Cost: €{stoch_results['objective']:,.0f}", 
             transform=ax2.transAxes, ha='right', va='top', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Highlight differences with red stars
    for idx, unit in enumerate(units):
        det_comm = det_results['commitment'][unit]
        stoch_comm = stoch_results['commitment'][unit]
        for t in range(T):
            if abs(det_comm[t] - stoch_comm[t]) > 0.5:
                ax2.plot(t + 0.5, idx, 'r*', markersize=15, zorder=5)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Saved: {save_path}")


def create_figure2_dispatch_and_costs(det_results, stoch_results, data, save_path):
    """
    Figure 2: Dispatch Profiles and Cost Breakdown
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    units = list(det_results['dispatch'].keys())
    T = len(det_results['dispatch'][units[0]])
    hours = np.arange(T)
    
    colors = {'Coal': '#8B4513', 'CCGT': '#4169E1', 'OCGT': '#FF6347', 'Wind': '#32CD32'}
    
    # Left: Stacked generation
    ax1 = axes[0]
    bottom = np.zeros(T)
    for unit in units:
        dispatch = np.array(det_results['dispatch'][unit])
        ax1.fill_between(hours, bottom, bottom + dispatch, 
                         label=unit, color=colors[unit], alpha=0.8)
        bottom += dispatch
    
    wind = det_results['wind_used']
    ax1.fill_between(hours, bottom, bottom + wind, 
                     label='Wind', color=colors['Wind'], alpha=0.8)
    ax1.plot(hours, data['demand'], 'k--', linewidth=2, label='Demand')
    
    ax1.set_xlabel('Hour of Day')
    ax1.set_ylabel('Power (MW)')
    ax1.set_title('Generation Dispatch Profile\n(Deterministic Model)', 
                  fontsize=11, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.set_xlim(0, T-1)
    ax1.grid(alpha=0.3)
    
    # Right: Cost breakdown
    ax2 = axes[1]
    det_fuel = det_results['fuel_cost']
    det_startup = det_results['startup_cost']
    stoch_fuel = stoch_results['expected_fuel_cost']
    stoch_startup = stoch_results['startup_cost']
    
    x = np.array([0, 1])
    width = 0.35
    
    ax2.bar(x, [det_fuel, stoch_fuel], width, label='Fuel Cost', 
            color='#4169E1', edgecolor='black')
    ax2.bar(x, [det_startup, stoch_startup], width, 
            bottom=[det_fuel, stoch_fuel], label='Startup Cost', 
            color='#FF6347', edgecolor='black')
    
    ax2.set_ylabel('Cost (€)')
    ax2.set_title('Cost Breakdown Comparison', fontsize=11, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(['Deterministic\n(Model 1)', 'Stochastic\n(Model 2)'])
    ax2.legend()
    
    for i, (fuel, startup) in enumerate([(det_fuel, det_startup), (stoch_fuel, stoch_startup)]):
        total = fuel + startup
        ax2.annotate(f'€{total:,.0f}', xy=(i, total), ha='center', va='bottom',
                    fontsize=10, fontweight='bold')
    
    cost_diff = stoch_results['objective'] - det_results['objective']
    ax2.annotate(f'Δ = €{cost_diff:,.0f}\n(hedging cost)', 
                xy=(0.5, max(det_results['objective'], stoch_results['objective']) * 0.8),
                ha='center', fontsize=9, style='italic',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Saved: {save_path}")


def create_figure3_scenario_analysis(stoch_results, data, save_path):
    """
    Figure 3: Scenario Analysis (4-panel figure)
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    scenarios = list(stoch_results['dispatch'].keys())
    units = list(stoch_results['dispatch'][scenarios[0]].keys())
    T = len(stoch_results['demand'])
    hours = np.arange(T)
    
    # Top left: Wind scenarios
    ax1 = axes[0, 0]
    for s in scenarios:
        wind = stoch_results['wind_scenarios'][s]
        prob = stoch_results['scenario_probs'][s]
        ax1.plot(hours, wind, linewidth=2, alpha=0.7, 
                label=f'Scenario {s} (p={prob:.2f})')
    mean_wind = np.mean([stoch_results['wind_scenarios'][s] for s in scenarios], axis=0)
    ax1.plot(hours, mean_wind, 'k--', linewidth=2.5, label='Mean')
    ax1.set_xlabel('Hour of Day')
    ax1.set_ylabel('Wind Power (MW)')
    ax1.set_title('Wind Production Scenarios', fontsize=11, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(alpha=0.3)
    ax1.set_xlim(0, T-1)
    
    # Top right: OCGT dispatch
    ax2 = axes[0, 1]
    for s in scenarios:
        dispatch = stoch_results['dispatch'][s]['OCGT']
        ax2.plot(hours, dispatch, linewidth=2, alpha=0.7, label=f'Scenario {s}')
    ax2.set_xlabel('Hour of Day')
    ax2.set_ylabel('OCGT Dispatch (MW)')
    ax2.set_title('Peaker (OCGT) Dispatch by Scenario', fontsize=11, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(alpha=0.3)
    ax2.set_xlim(0, T-1)
    
    # Bottom left: Total thermal
    ax3 = axes[1, 0]
    for s in scenarios:
        total_thermal = np.zeros(T)
        for unit in units:
            total_thermal += np.array(stoch_results['dispatch'][s][unit])
        ax3.plot(hours, total_thermal, linewidth=2, alpha=0.7, label=f'Scenario {s}')
    ax3.plot(hours, data['demand'], 'k--', linewidth=2, label='Demand')
    ax3.set_xlabel('Hour of Day')
    ax3.set_ylabel('Total Thermal Generation (MW)')
    ax3.set_title('Thermal Generation by Scenario', fontsize=11, fontweight='bold')
    ax3.legend(loc='upper right', fontsize=8)
    ax3.grid(alpha=0.3)
    ax3.set_xlim(0, T-1)
    
    # Bottom right: Cost per scenario
    ax4 = axes[1, 1]
    generators = data['generators']
    scenario_costs = []
    for s in scenarios:
        cost = stoch_results['startup_cost']
        for unit in units:
            dispatch = stoch_results['dispatch'][s][unit]
            cost += sum(generators[unit]['cost'] * p for p in dispatch)
        scenario_costs.append(cost)
    
    bars = ax4.bar(range(1, len(scenarios)+1), scenario_costs, 
                   color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B'],
                   edgecolor='black')
    expected = stoch_results['objective']
    ax4.axhline(y=expected, color='red', linestyle='--', linewidth=2, 
                label=f'Expected Cost: €{expected:,.0f}')
    ax4.set_xlabel('Scenario')
    ax4.set_ylabel('Total Cost (€)')
    ax4.set_title('Cost Realized by Scenario', fontsize=11, fontweight='bold')
    ax4.legend()
    ax4.grid(axis='y', alpha=0.3)
    for i, cost in enumerate(scenario_costs):
        ax4.annotate(f'€{cost:,.0f}', xy=(i+1, cost), ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    ✓ Saved: {save_path}")


def save_results_to_csv(det_results, stoch_results, data):
    """Save detailed results to CSV files for documentation."""
    
    # Summary comparison
    summary = pd.DataFrame({
        'Metric': [
            'Total/Expected Cost (€)',
            'Fuel Cost (€)',
            'Startup Cost (€)',
            'Coal Committed Hours',
            'CCGT Committed Hours',
            'OCGT Committed Hours',
            'Total Load Shedding (MWh)',
            'Solve Time (s)',
            'Variables',
            'Constraints'
        ],
        'Deterministic': [
            f"{det_results['objective']:,.2f}",
            f"{det_results['fuel_cost']:,.2f}",
            f"{det_results['startup_cost']:,.2f}",
            sum(1 for x in det_results['commitment']['Coal'] if x > 0.5),
            sum(1 for x in det_results['commitment']['CCGT'] if x > 0.5),
            sum(1 for x in det_results['commitment']['OCGT'] if x > 0.5),
            "0",
            f"{det_results['solve_time']:.3f}",
            det_results['num_variables'],
            det_results['num_constraints']
        ],
        'Stochastic': [
            f"{stoch_results['objective']:,.2f}",
            f"{stoch_results['expected_fuel_cost']:,.2f}",
            f"{stoch_results['startup_cost']:,.2f}",
            sum(1 for x in stoch_results['commitment']['Coal'] if x > 0.5),
            sum(1 for x in stoch_results['commitment']['CCGT'] if x > 0.5),
            sum(1 for x in stoch_results['commitment']['OCGT'] if x > 0.5),
            f"{stoch_results['total_load_shedding']:.1f}",
            f"{stoch_results['solve_time']:.3f}",
            stoch_results['num_variables'],
            stoch_results['num_constraints']
        ]
    })
    summary.to_csv(f'{RESULTS_DIR}/model_comparison_summary.csv', index=False)
    
    # Commitment schedules
    T = data['T']
    commit_df = pd.DataFrame({'hour': range(1, T+1)})
    for unit in det_results['commitment']:
        commit_df[f'{unit}_det'] = det_results['commitment'][unit]
        commit_df[f'{unit}_stoch'] = stoch_results['commitment'][unit]
    commit_df.to_csv(f'{RESULTS_DIR}/commitment_schedules.csv', index=False)
    
    # Dispatch results (deterministic)
    dispatch_det = pd.DataFrame({'hour': range(1, T+1)})
    for unit in det_results['dispatch']:
        dispatch_det[unit] = det_results['dispatch'][unit]
    dispatch_det['wind'] = det_results['wind_used']
    dispatch_det['demand'] = det_results['demand']
    dispatch_det.to_csv(f'{RESULTS_DIR}/dispatch_deterministic.csv', index=False)
    
    print(f"    ✓ Results saved to {RESULTS_DIR}/")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    print("=" * 70)
    print("UNIT COMMITMENT MODELS - ASSIGNMENT 2")
    print("Course 46750: Optimization in Modern Power Systems")
    print("Author: Andres Ruiz Rada (s247207)")
    print("=" * 70)
    
    # Load data
    data = load_data()
    
    # =========================================================================
    # MODEL 1: Deterministic Unit Commitment
    # =========================================================================
    print("\n" + "-" * 70)
    print("[MODEL 1] Deterministic Unit Commitment")
    print("-" * 70)
    
    det_results = solve_deterministic_uc(data)
    
    if det_results['status'] == 'optimal':
        print(f"\n    ✓ OPTIMAL SOLUTION FOUND")
        print(f"    - Total Cost:    €{det_results['objective']:,.2f}")
        print(f"    - Fuel Cost:     €{det_results['fuel_cost']:,.2f}")
        print(f"    - Startup Cost:  €{det_results['startup_cost']:,.2f}")
        print(f"    - Solve Time:    {det_results['solve_time']:.3f} s")
        print(f"    - Variables:     {det_results['num_variables']}")
        print(f"    - Constraints:   {det_results['num_constraints']}")
    else:
        print("    ✗ Model infeasible")
        return
    
    # =========================================================================
    # MODEL 2: Stochastic Unit Commitment
    # =========================================================================
    print("\n" + "-" * 70)
    print("[MODEL 2] Stochastic Unit Commitment (Two-Stage)")
    print("-" * 70)
    
    stoch_results = solve_stochastic_uc(data)
    
    if stoch_results['status'] == 'optimal':
        print(f"\n    ✓ OPTIMAL SOLUTION FOUND")
        print(f"    - Expected Cost:      €{stoch_results['objective']:,.2f}")
        print(f"    - Expected Fuel Cost: €{stoch_results['expected_fuel_cost']:,.2f}")
        print(f"    - Startup Cost:       €{stoch_results['startup_cost']:,.2f}")
        print(f"    - Load Shedding:      {stoch_results['total_load_shedding']:.1f} MWh")
        print(f"    - Solve Time:         {stoch_results['solve_time']:.3f} s")
        print(f"    - Variables:          {stoch_results['num_variables']}")
        print(f"    - Constraints:        {stoch_results['num_constraints']}")
    else:
        print("    ✗ Model infeasible")
        return
    
    # =========================================================================
    # COMPARISON
    # =========================================================================
    print("\n" + "-" * 70)
    print("[COMPARISON] Model Results")
    print("-" * 70)
    
    cost_diff = stoch_results['objective'] - det_results['objective']
    pct_diff = 100 * cost_diff / det_results['objective']
    
    print(f"\n    HEDGING COST: €{cost_diff:,.2f} ({pct_diff:.1f}% increase)")
    print("\n    Commitment Differences:")
    for unit in data['generators'].keys():
        det_hours = sum(1 for x in det_results['commitment'][unit] if x > 0.5)
        stoch_hours = sum(1 for x in stoch_results['commitment'][unit] if x > 0.5)
        diff = stoch_hours - det_hours
        if diff != 0:
            print(f"    - {unit}: {det_hours}h (det) → {stoch_hours}h (stoch) [{'+' if diff > 0 else ''}{diff}h]")
        else:
            print(f"    - {unit}: {det_hours}h (same)")
    
    # =========================================================================
    # GENERATE OUTPUTS
    # =========================================================================
    print("\n" + "-" * 70)
    print("[OUTPUT] Generating figures and saving results...")
    print("-" * 70)
    
    create_figure1_commitment_comparison(
        det_results, stoch_results, 
        f'{FIGURES_DIR}/figure1_commitment_comparison.png'
    )
    create_figure2_dispatch_and_costs(
        det_results, stoch_results, data,
        f'{FIGURES_DIR}/figure2_dispatch_costs.png'
    )
    create_figure3_scenario_analysis(
        stoch_results, data,
        f'{FIGURES_DIR}/figure3_scenario_analysis.png'
    )
    
    save_results_to_csv(det_results, stoch_results, data)
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("EXECUTION COMPLETE")
    print("=" * 70)
    print(f"\nKey Finding: Stochastic model commits OCGT for +{sum(1 for x in stoch_results['commitment']['OCGT'] if x > 0.5) - sum(1 for x in det_results['commitment']['OCGT'] if x > 0.5)} additional hours")
    print(f"             as insurance against wind uncertainty (hedging cost: €{cost_diff:,.0f})")
    print(f"\nOutput files:")
    print(f"    - {FIGURES_DIR}/figure1_commitment_comparison.png")
    print(f"    - {FIGURES_DIR}/figure2_dispatch_costs.png")
    print(f"    - {FIGURES_DIR}/figure3_scenario_analysis.png")
    print(f"    - {RESULTS_DIR}/model_comparison_summary.csv")
    print(f"    - {RESULTS_DIR}/commitment_schedules.csv")
    print(f"    - {RESULTS_DIR}/dispatch_deterministic.csv")


if __name__ == "__main__":
    main()
