

## Reproduce everything (CPU, Python ≥ 3.10, numpy/scipy/opencv/matplotlib/pandas/networkx)

```bash
cd code
python tests_gradcheck.py              # verifies every autograd op against finite differences
python data_gen.py --out ../data       # 1. builds MAAB-10 (27,200 images, seed 2026)
python train_judge.py                  # 2. independent judge network
python real_ceiling.py                 #    judge ceiling on real images
python run_all.py --workers 2          # 3. 25 GAN runs (6 models x 3 seeds + 7 ablations) + evaluation
python analyze.py                      # 4. tables, statistics, result figures
python fig_architecture.py; python fig_flow.py; python fig_qualitative.py   # 5. remaining figures
```

Single run: `python train.py --model graphite --seed 0 --iters 3000`
(models: `graphite`, `dfgan`, `sngan_proj`, `sngan_wide`, `acgan`, `cdcgan`, and ablations `no_graph`, `no_gtca`,
`no_transformer`, `no_prior`, `no_pgr`, `no_creative`, `no_contrastive`).

## Code map

| File | Role |
|---|---|
| `npgrad.py` | reverse-mode autodiff engine on NumPy (conv, attention, norms, spectral norm, Adam, EMA) |
| `tests_gradcheck.py` | finite-difference gradient checks for all ops |
| `data_gen.py` | procedural renderer of the ten movements + prompts + splits |
| `models.py` | PTE, ATKG prior, DG-GAT, GTCA, ShuffleHead, PGR-D, baselines, judge |
| `common.py` | data loading, blend prompts, DiffAugment, losses (hinge, InfoNCE, mode seeking) |
| `train.py` | training loop for every model |
| `train_judge.py`, `real_ceiling.py` | evaluation network |
| `metrics.py`, `evaluate.py` | FJD, KID, PRDC, SWD, prompt fidelity, compositional success, diversity, blending, memorisation |
| `analyze.py` | aggregation, Welch/McNemar tests with Holm correction, result figures |
| `fig_*.py` | architecture, methodology flow, qualitative and attention figures |
