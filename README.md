# Mechanism-constrained prediction of pharmacodynamic drug interactions

Code for

> Kyoungeui Hong†, Eugene Jeong†, You Chen. **Mechanism-constrained prediction of
> pharmacodynamic drug interactions tested in two electronic health record cohorts.**
> Manuscript in preparation. († equal contribution)

Pharmacodynamic drug–drug interactions, in which two drugs act on one physiological system
through different targets, cannot be enumerated from enzyme or transporter lists. This
repository trains a graph neural network on a biomedical knowledge graph from which every
drug–drug, pharmacokinetic and indication edge has been removed, so that drugs are linked only
through their pharmacodynamic target biology. Each pair is scored on 16 adverse-event axes.
The candidates that no single-drug reference explains are then tested in two electronic health
record cohorts, **All of Us** and **Vanderbilt University Medical Center (VUMC)**, with the same
analysis code at both sites.

## Pipeline

```mermaid
flowchart LR
    subgraph G["1 · Graph and labels"]
        KG["OptimusKG<br/>seven edge classes removed"] --> L["label_ddi_v0.py<br/>pharmacodynamic labels, 16 axes"]
        L --> SP["stage1_split.py<br/>known–known, S1, S2"]
    end
    subgraph M["2 · Model"]
        TR["run_experiment.py<br/>subgraph model and five baselines"]
        CT["control experiments<br/>P1–P11, A–E, 2³ ablation"]
        TR --> CT
    end
    subgraph C["3 · Candidates"]
        GC["gen_candidates.py<br/>score widely used pairs"] --> FC["filter_candidates.py<br/>emergent, EHR-ascertainable"]
    end
    subgraph E["4 · EHR cohorts"]
        AX["aou_axis_discover.py<br/>frozen outcome concepts"] --> CX["aou_analysis.py --model cox<br/>time-varying Cox per pair"]
    end
    SP --> TR
    TR --> GC
    FC --> CX
```

## The model

For each pair the model extracts a subgraph by breadth-first search of up to four steps from
both drugs (about ten neighbours per node per step, at most 64 nodes). Node states start from a
learned identity embedding, a projection of the frozen ChemBERTa-2 embedding of the drug's
SMILES, and the distances to the two drugs. The two query drugs also receive target features:
the mean embedding of their pharmacodynamic targets and a similar-drug prior over training
drugs with similar target sets. Four layers of relational message passing with basis-decomposed
relation weights, edge attention and a pair-conditioned relation attention update the states,
and a bilinear decoder scores each axis. Training combines binary cross-entropy with a
partner-swap contrastive term. The model is the subgraph encoder in
`ddi_pipeline/baselines_subgraph.py` (`--model sumgnn`) with those three additions switched on.

## Repository layout

```
ddi_pipeline/   the package: graph and labels, splits, encoders, decoders, training, evaluation, inference
scripts/        entry points for data preparation, training, controls, candidates and the EHR analysis
scripts/analysis/  paired tests and Benjamini–Hochberg families for the reported comparisons
```

| `ddi_pipeline/` | Role |
|---|---|
| `stage0_data.py` | OptimusKG to graph and labels, with the edge-class removals |
| `stage1_split.py` | known–known, S1 (one unseen drug) and S2 (two unseen drugs) splits, and negatives |
| `baselines_subgraph.py` | the subgraph model (ours, SumGNN-based) and KnowDDI |
| `stage2_encoder.py`, `baselines_struct.py` | EmerGNN, and SSI-DDI and DSN-DDI adapted to ChemBERTa-2 vectors |
| `stage4_decoder.py`, `featurizers.py` | bilinear and other decoders, node featurizers |
| `stage5_train.py`, `checkpoint.py` | training loop, objective, early stopping, checkpoints |
| `eval_suite.py`, `eval_strata.py`, `slices.py` | ROC-AUC, PR-AUC, AP@50, ranking metrics, evaluation strata |
| `stage6_infer.py` | candidate scoring |
| `registry.py`, `config.py` | components by name, and every setting of a run |

| Stage | `scripts/` |
|---|---|
| Graph and labels | `label_ddi_v0.py`, `precompute_onsides.py`, `build_sider_axis.py`, `canonicalize_drug_ids.py`, `precompute_chemberta.py`, `build_node_features.py` |
| Negatives | `make_degree_matched_negatives.py`, `make_control_negatives.py` |
| Training and baselines | `run_experiment.py`, `run_expB1.py` (logistic regression) |
| Control experiments | `p6_target_rule.py`, `p10_subgraph_depth.py`, `p2_connectivity.py`, `p2_hop_connectivity.py`, `eval_smiles_strata.py`, `pretrain_kg.py`, `score_expA.py`, `final_verdict.py` |
| Evaluation strata and intervals | `eval_deobvious.py`, `deobvious_bootstrap.py`, `cluster_ci.py` |
| Candidates | `gen_candidates.py`, `filter_candidates.py`, `build_cms_partd_prevalence.py`, `build_systemic_filter.py`, `build_ade_modules.py`, `convergence_score.py`, `aou_fdc_detect.py` |
| EHR analysis | `aou_analysis.py`, `aou_cox_tv.py`, `washout.py`, `washout_frozen.json`, `ehr_axes.py`, `aou_axis_defs.py`, `aou_axis_discover.py`, `aou_routes.py`, `vumc_replicate.py` |

## Where each analysis in the paper comes from

| Paper item | Code |
|---|---|
| Graph construction (Supplementary Table S10) | `stage0_data.py`, flags `--pd-relation-only --drop-indication-edges --drop-disease-gene --drop-solo-ade-edges` |
| Pharmacodynamic labels and axes (S9) | `label_ddi_v0.py`, `precompute_onsides.py` |
| Model, baselines and metrics (Table 1, S11) | `run_experiment.py` with `ddi_pipeline/` |
| Factorial ablation (S12) | `run_experiment.py`, the three additions on and off |
| Control experiments P1–P11 and experiments A–E (Table 2, S13, S14) | the control scripts above and `run_experiment.py` flags such as `--rewire-drug-gene`, `--shortcut-only-graph`, `--init-encoder-from` |
| Single-drug evidence strata and drug-clustered intervals (S6) | `eval_deobvious.py`, `deobvious_bootstrap.py`, `cluster_ci.py` |
| Target-status and SMILES diagnostics (S15) | `make_control_negatives.py`, `eval_smiles_strata.py` |
| Paired tests and Benjamini–Hochberg families | `scripts/analysis/exp_summary_tables.py`, `primary_endpoint_report.py`, `stats_plan_report.py` |
| Candidate funnel to 1,066 triples (S16) | `gen_candidates.py`, `filter_candidates.py`, `build_systemic_filter.py`, `aou_fdc_detect.py` |
| Network class of each candidate | `build_ade_modules.py`, `convergence_score.py` |
| EHR outcome definitions (S8) | `aou_axis_defs.py`, `aou_axis_discover.py`, `ehr_axes.py` |
| Time-varying Cox analysis at both sites (Table 3, S1–S5, S7) | `aou_analysis.py --model cox`, `aou_cox_tv.py`, `washout.py` |

## Running it

Python 3.9 or later and the packages in `requirements.txt`. Training uses a GPU (`--device cuda`).
The data are not redistributed here (see below). The code expects OptimusKG under
`optimuskg/nodes/` and `optimuskg/edges/`, and writes derived files to `optimuskg/derived/`.

```bash
# labels and single-drug references
python scripts/label_ddi_v0.py
python scripts/precompute_onsides.py
python scripts/build_sider_axis.py
python scripts/precompute_chemberta.py

# the model of the paper, one split and seed
SKIP_STAGE6=1 python scripts/run_experiment.py --model sumgnn --scale full --device cuda \
    --split s1 --seed 0 --patience 4 --tag sumgnn_s1_v2_sg3nomlp_abl_seed0 \
    --mechanism --pd-relation-only --drop-indication-edges --drop-contradicted-axes \
    --drop-disease-gene --drop-solo-ade-edges --n-layers 4 --faithful-neg-hard \
    --sumgnn-qattn --sumgnn-target-feat --sumgnn-knn-prior \
    --interaction-mode infonce --interaction-negs 4 --batch-queries 32
```

Baselines change `--model` to `knowddi`, `emergnn`, `ssiddi` or `dsnddi` and drop the three
additions. `--scale smoke` runs the whole loop on a small connected slice on a CPU.

The EHR analysis runs at each site against an OMOP CDM, with the site set by environment
variables (`DDI_SITE`, `DDI_SQL_DIALECT`, `DDI_CDR`). Outcome concept sets are resolved and frozen
first with `aou_axis_discover.py`, then every candidate pair is fitted with

```bash
python scripts/aou_analysis.py --run --model cox --scenario S1_strict --candidates <candidates.csv>
```

The sensitivity analyses use `--cohort both-exposed` (participants who received both drugs),
`--qtc-cohort measured` (participants with an interpretable QTc value) and
`--qtc-formula fridericia`. `vumc_replicate.py` builds the candidate list and audits the
translated SQL for a second site.

## Data and licences

This repository contains code only. It holds no patient data, no derived data files and no
results. The one data-like file, `scripts/washout_frozen.json`, is the frozen table of
ingredient washout periods (five elimination half-lives) that defines exposure in the EHR
analysis.

- OptimusKG: Harvard Dataverse. Its drug–drug records come from DrugBank 5.1.13, which is
  used under the DrugBank licence and cannot be redistributed.
- SIDER 4.1 and OnSIDES v3.1.1 are publicly available under their own licences.
- Medicare Part D prescriber data: data.cms.gov.
- `build_systemic_filter.py` reads drug routes from MIMIC-IV (`hosp/prescriptions`), which is
  available to credentialed users through PhysioNet.
- All of Us data are available to registered researchers through the Researcher Workbench
  (Controlled Tier, CDR C2025Q4R6). VUMC data are not publicly available.

## Notes

- `scripts/aou_analysis.py` is the analysis that ran: the whole-cohort logistic model of an
  earlier design with the time-varying Cox path (`--model cox`) added. The paper reports the
  Cox model.
- Part of the EHR code is documented in Korean. The analysis logic is the same at both sites.
- Each training run records its full configuration in `results/<tag>/best.config.json` and
  `summary.json`.

## Related

The causal analysis of the pharmacokinetic interaction study uses
[kyoungeui03/duet-cyp2c19](https://github.com/kyoungeui03/duet-cyp2c19) and the NC-CSF engine
[kyoungeui03/nccsf](https://github.com/kyoungeui03/nccsf).

## License

MIT. See [LICENSE](LICENSE).
