# AI-Driven Energy Management and Demand Response for Smart Buildings

**Team 18 | Mathematics for Computing III | Amrita Vishwa Vidyapeetham, Bengaluru**

This repository contains the Python implementation, selected result artifacts, and IEEE-style research paper source for the project:

> **AI-Driven Energy Management and Demand Response for Smart Buildings Using Markov Decision Processes, with Grover-Search Scheduling**

## Team

- **Y. Kanishk Nandan** — BL.SC.U4AIE25255
- **B. Praneeth** — BL.SC.U4AIE25263

## Project overview

The project explores a data-driven smart-building HVAC energy-management workflow. It processes building sensor observations, estimates time-varying Markov transition probabilities, constructs a finite Markov Decision Process (MDP), and compares Value Iteration and tabular Q-learning policies. A separate NumPy state-vector simulation investigates Grover search and Dürr–Høyer minimum finding for an eight-hour demand-response scheduling problem.

## Repository structure

```text
Team18-Smart-Building-Energy-Management/
├── smart_building_mdp.py       # Data processing, Markov models, MDP and policy evaluation
├── quantum_dr.py               # Grover and Dürr–Høyer scheduling simulation
├── requirements.txt            # Python dependencies
├── results/                    # Generated figures and result CSV files
└── paper/
    └── main.tex                # IEEE conference LaTeX source
```

## Dataset

The experiments use the **CU-BEMS 2019 Floor 3** building dataset. The raw dataset is intentionally not included in this repository. Obtain it from the original CU-BEMS dataset source and check its access and reuse conditions before downloading or redistributing it.

Place the CSV file in a local folder (for example, `data/2019Floor3.csv`). The `data/` folder and CSV files are excluded by `.gitignore` to avoid committing a large raw dataset or redistributing data without checking its terms.

## Setup

Python 3.10 or later is recommended.

```bash
# Clone the repository
git clone https://github.com/YOUR-GITHUB-USERNAME/TEAM18-SMART-BUILDING-ENERGY-MANAGEMENT.git
cd TEAM18-SMART-BUILDING-ENERGY-MANAGEMENT

# Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the main MDP experiment

After placing the dataset at `data/2019Floor3.csv`:

```bash
python smart_building_mdp.py --data data/2019Floor3.csv --out results --seed 0
```

The script also accepts `--qsteps` to change the Q-learning training-step count and `--no-quantum` to skip the quantum scheduling extension.

## Run the quantum scheduling component

The quantum module is called by the main project workflow. It uses a NumPy state-vector simulation and does not require quantum hardware or Qiskit. Refer to `quantum_dr.py` for the implementation details and integration with the MDP cost model.

## Results

The `results/` directory contains the result figures and CSV summaries supplied with the project. These include the dataset overview, Markov transition matrices, solver convergence, HVAC policy map, load profiles, metric comparison, cost–comfort sweep, and quantum-search plots.

## Important scope and reproducibility notes

- The supplied implementation uses a **lumped scalar indoor-temperature transition model**. It does not implement a spatial PDE model.
- Outdoor temperature is estimated by the current code because no dedicated outdoor-temperature sensor column was detected in the supplied dataset.
- The occupancy variable is a proxy derived from lighting and plug loads, not a direct people count.
- HVAC action power levels, tariff values, and several thermal parameters are model assumptions and should not be interpreted as measured equipment specifications.
- Grover and Dürr–Høyer routines are simulated with NumPy state vectors on a classical computer; this repository does not claim a physical quantum-hardware speed-up.
- Re-running experiments may produce different outputs when the random seed, configuration, dependency versions, or data preprocessing changes.

## Citation

If you use or refer to this project, cite the project report and identify the dataset separately. The source dataset should be cited according to its original publication and usage requirements.

## License

No open-source license is currently granted. All rights are reserved by the project authors unless a license is added explicitly. Do not reuse or redistribute the code or data without permission.
