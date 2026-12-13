# VeriQal

Code and data for "VeriQal: Scalable Classical Detection of Execution Fraud on Untrusted Quantum Hardware via Noise Fingerprints".

## Setup

Python 3.12 and Julia 1.11 (installed by juliacall on first use). The exact simulator (`ptm_sim.py`) uses PyTorch and runs on a GPU when one is available.

```
pip install -r requirements.txt
python -c "import juliapkg; juliapkg.add('PauliPropagation', '293282d5-3c99-4fb6-92d0-fd3280a19750', version='0.4.1'); juliapkg.add('ForwardDiff', 'f6369f11-7733-5829-9624-2563aa707210', version='1.4.6'); juliapkg.resolve()"
```

The hardware scripts (`select_regions.py`, `hw_main.py`, `hw_fetch.py`) need an IBM Quantum account saved with `QiskitRuntimeService.save_account`.

All commands are run from the repository root in bash.

## Layout

```
src/                 code
data/calibration/    calibration of ibm_boston, ibm_fez, ibm_pittsburgh used to build the circuits
                     (Swap_III uses the FakeTorino snapshot of qiskit-ibm-runtime 0.45.0, missing values from ibm_fez)
data/circuits/       evaluation circuits (n = 8, 50, 100; promised circuit and violation circuits)
data/sim/n8/         8-qubit simulation: exact detector, approximate detector, design choices, better-than-public runs
data/sim/n8_*/       8-qubit results at other epsilon and design choices
data/sim/cost/       user cost per step at the main epsilon (n = 8, 50, 100)
data/sim/cost_eps/   user cost per step at other epsilon
data/hw/runs/        hardware runs (ibm_boston, ibm_fez): bit strings, calibration at submission and at each run, circuits
data/hw/scores/      scores of the hardware runs
data/hw/items/       scores of the 8-qubit hardware runs against the public items
data/hw/jobs.csv     IBM job IDs of the hardware runs
results/             tables and figures made by the commands below
```

## Tables and figures

```
python src/tables_8q_approx.py results/tables_8q_approx.md
python src/tables_8q.py results/tables_8q.md
python src/tables_cost.py results/tables_cost.md
python src/tables_eps_cost.py results/tables_eps_cost.md
python src/hw_score.py report data/hw/scores/n{8,50,100}_L{2,4,6}_approx.npz > results/hw_report_approx.jsonl
python src/hw_score.py report data/hw/scores/n8_L{2,4,6}_exact.npz > results/hw_report_exact_n8.jsonl
python src/hw_items.py report data/hw/items/n8_L{2,4,6}.npz > results/hw_items_report.jsonl
python src/fig_regions.py results/fig_regions.png
python src/fig_detection.py results/fig_detection.png
python src/fig_score_ablation.py results/fig_score_ablation.png
python src/fig_approx_equivalence.py results/fig_approx_equivalence.png
python src/fig_hw_drift.py results/fig_hw_drift.png
python src/fig_hw_items.py results/fig_hw_items.png
python src/fig_cost.py results/fig_cost.png
```

| Paper | Output |
|---|---|
| Table II, compliant runs below the published values (Sec. VI-B) | `tables_8q_approx.md` |
| Table III (Sec. VI-C) | `tables_8q_approx.md` |
| Table IV (Sec. VI-D) | `tables_8q.md` |
| Table V (Sec. VI-E) | `hw_report_approx.jsonl`, `hw_report_exact_n8.jsonl` |
| Table VI (Sec. VI-G) | `tables_eps_cost.md` |
| Fig. 2 | `fig_regions.png` |
| Fig. 4 | `fig_detection.png` |
| Fig. 5 | `fig_score_ablation.png` |
| Fig. 6 | `fig_approx_equivalence.png` |
| Fig. 7 | `fig_hw_drift.png` |
| Fig. 8 | `fig_hw_items.png`, `hw_items_report.jsonl` |
| Fig. 9, Sec. VI-G | `fig_cost.png`, `tables_cost.md` |

The candidate settings of the alternative scorers in Fig. 5 are in `src/main_s2.py` and `src/main_s2a.py`.

## Experiments

Circuits:

```
python src/prep_circuits.py data/circuits
```

8-qubit simulation, for each circuit `c` in `data/circuits/n8` (`o = data/sim/n8/$c`):

```
python src/main_sim.py exact data/circuits/n8/$c 0.0 $o/exact_t0.0
python src/main_s3b.py data/circuits/n8/$c 0.0 $o/exact_t0.0 $o/s3b_t0.0
python src/main_s2.py data/circuits/n8/$c 0.0 $o/exact_t0.0 $o/s2_t0.0
python src/main_better.py data/circuits/n8/$c 0.0 $o/exact_t0.0 $o/better_t0.0
python src/main_s2a.py data/circuits/n8/$c 0.0 $o/exact_t0.0 $o/s3b_t0.0 data/sim/n8_design_approx/${c}_t0.0
python src/main_s3b_eps.py data/circuits/n8/$c $o/exact_t0.0 $o/s3b_t0.0 data/sim/n8_eps_f/$c.json f
python src/main_s3b_eps.py data/circuits/n8/$c $o/exact_t0.0 $o/s3b_t0.0 data/sim/n8_eps_D/$c.json D
python src/main_s3b_eps_rates.py data/circuits/n8/$c $o/exact_t0.0 $o/s3b_t0.0 data/sim/n8_eps_fD_rates/$c.json
python src/main_s3b_cov.py data/circuits/n8/$c $o/exact_t0.0 $o/s3b_t0.0 data/sim/n8_eps_cov/$c.json
python src/main_s3b_cov.py data/circuits/n8/$c $o/exact_t0.0 $o/s3b_t0.0 data/sim/n8_eps_cov_1e-1/$c.json 1e-1
```

User cost, for n in 8, 50, 100, L in 2, 4, 6, c in 0..4:

```
python src/main_s5.py $n $L $c approx data/sim/cost/n${n}_L${L}_c${c}_approx.json --workers 4 --threads 2
python src/main_s5.py $n $L $c approx data/sim/cost_eps/n${n}_L${L}_c${c}_f_e1e-4.json --steps f --eps_f 1e-4 --workers 4 --threads 2
```

(other steps and epsilon: `--steps D --eps_d e`, `--steps cov --eps_cov e`)

Hardware, for n in 8, 50, 100 and L in 2, 4, 6:

```
python src/select_regions.py ibm_boston data/calibration
python src/select_regions.py ibm_fez data/calibration
python src/select_regions.py ibm_pittsburgh data/calibration
python src/hw_main.py submit $n $L
python src/hw_fetch.py [data/hw/runs/<dir> ...]
python src/hw_prep.py data/hw/runs/<dir> <circuit> <promise index> data/hw/cache     (n = 50, 100)
python src/hw_score.py score data/hw/runs/<dir> approx data/hw/scores/n${n}_L${L}_approx.npz --workers 4 --cache data/hw/cache
python src/hw_score.py score data/hw/runs/<dir> exact data/hw/scores/n8_L${L}_exact.npz --workers 4                  (n = 8)
python src/hw_items.py score data/hw/runs/<dir> data/hw/items/n8_L${L}.npz --workers 4                            (n = 8)
```

The calibration file names in `src/layout.py` and `src/fig_regions.py` refer to the saved calibration and must be updated after a new `select_regions.py`. `hw_fetch.py` updates the rows of the given directories in `data/hw/jobs.csv` and collects all directories when none is given. `hw_prep.py` is run once for each circuit and each distinct published calibration in force during the runs of that circuit; `hw_score.py score` names any missing file.

## License

MIT
