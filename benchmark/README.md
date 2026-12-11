# HFS-SDE / PaDIS external benchmark

Install this folder in the existing `HFS-SDE-master` project. No original project files, training, checkpoints or remote repository are modified. `setup_official.sh` fetches the exact upstream commit `e086cb97425d636bddd3151ac0843a811c9ac932` into an isolated `benchmark/official/` source directory, using a temporary Git repository. The original upstream default branch is `master` (not `main`).

```bash
cd /mnt/SSD/wsy/projects/HFS-SDE-master
bash benchmark/setup_official.sh
conda activate HFS
bash benchmark/run_padis_R7.sh 0 check
# Only after all checks passed, explicitly start full 1000-step reconstruction:
bash benchmark/run_padis_R7.sh 0 recon
```

Replace 0 with an idle GPU. The default NPZ, candidate checkpoint, and output paths are defined in `eval_padis.py` and may be overridden with `--data`, `--checkpoint`, `--out`. No training. The check mode performs strict loading, official FFT operator comparisons, three score forwards and one original PC step. The recon mode runs the upstream sampler unchanged (1000 steps; expected 2000 score calls). The existing original project and its old four-channel network are not imported. The official SDE's 320x320 ACS16 mask is replaced in memory with the verified 384x384 ACS16 column mask. Measurement mask is exactly the PaDIS R7 mask. No crop/interpolation.

Default `--normalization author-full` reproduces the upstream full-kspace standard deviation scaling using the previously exported scalar; this is an oracle preprocessing condition and must be disclosed. Optional `--normalization acquired-only` uses the measured nonzero-mask sample population only, not an exact reproduction of author preprocessing. Use a distinct `--out` for each run. Output arrays are HxW and rescaled to the PaDIS input scale. Metrics intentionally deferred to PaDIS's common evaluator. No GT is used in the sampler itself. `model` weights (not EMA) follow the released `run_lib.sample` implementation. SHA256 records identity; official checkpoint provenance remains unverified until matched with the author's download. No full GPU execution was performed in the packaging environment.
