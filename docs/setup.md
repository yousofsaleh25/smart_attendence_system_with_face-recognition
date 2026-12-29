# Setup

Tested on Windows 11 with an NVIDIA GPU with 6 GB of memory. Large files stay outside the repository, in
`D:\attendance_work\`. To use another place, set `ATTENDANCE_WORK` and change `$w` below. Commands are for PowerShell,
run from the root of the repository, and need [uv](https://docs.astral.sh/uv/), git and Python 3.11.

## 1. Privacy hooks, before any commit

Git does not copy hooks when a repository is cloned, so run this once in every clone:

```powershell
git config core.hooksPath scripts/hooks
py -3.11 tests/test_check_private.py
```

Before a commit, the hooks block student names, personal folder paths, the account name, and images, videos, archives,
databases, models and embeddings. Before a push, they check every new commit again, including its message, author and
committer. They also block force-pushes, deleted branches and annotated tags. If a check cannot run, it blocks.

Commits must use the anonymous identity, and the tests must pass, before the first push from a new clone:

```powershell
git config user.name attendance-research
git config user.email authors@example.invalid
py -3.11 scripts/check_private.py --history
```

`--no-verify` skips the hooks, so never use it here. They need the private photo folders, and block everything if they
cannot read the names. Without our data, leave them off.

## 2. Folders and caches

Set these in every new PowerShell window, so that nothing large is written to `C:`.

```powershell
$w = 'D:\attendance_work'
$env:UV_CACHE_DIR = "$w\cache\uv"; $env:PIP_CACHE_DIR = "$w\cache\pip"
$env:UV_PYTHON_INSTALL_DIR = "$w\python"
$env:HF_HOME = "$w\cache\hf"; $env:TORCH_HOME = "$w\cache\torch"; $env:KERAS_HOME = "$w\cache\keras"
$env:TEMP = "$w\tmp"; $env:TMP = "$w\tmp"
'envs','python','weights','repos','tmp','cache' | ForEach-Object { New-Item -ItemType Directory -Force "$w\$_" | Out-Null }
```

## 3. Environments

`main` does all training. `keras_ref` only runs the old Keras model, on the CPU, as a reference for the PyTorch port.
The lock files hold exact versions and hashes, `main` for Windows and `keras_ref` for Linux.

```powershell
uv venv --python 3.11 "$w\envs\main"
uv pip sync configs/main.lock.txt --python "$w\envs\main\Scripts\python.exe" --torch-backend cu124 --require-hashes --link-mode copy

```

`keras_ref` runs in Ubuntu under WSL2, because Windows Smart App Control can block TensorFlow (see `docs/audit.md`). Open
Ubuntu in the root of the repository and put the Linux version of uv on the path. Copying files to `D:` takes some minutes.

```bash
export ATTENDANCE_WORK=/mnt/d/attendance_work UV_LINK_MODE=copy
export UV_CACHE_DIR=$ATTENDANCE_WORK/cache/uv-linux UV_PYTHON_INSTALL_DIR=$ATTENDANCE_WORK/python-linux
uv python install 3.10.20 --no-bin
uv venv --python 3.10.20 --managed-python $ATTENDANCE_WORK/envs/keras_ref_linux
uv pip sync configs/keras_ref.lock.txt --python $ATTENDANCE_WORK/envs/keras_ref_linux/bin/python --require-hashes
```

To change a package, edit the matching `.in` file, run the matching command below, then sync again.

```powershell
uv pip compile configs/main.in --override configs/main.overrides.txt --python "$w\envs\main\Scripts\python.exe" --torch-backend cu124 --generate-hashes --no-annotate --no-header -o configs/main.lock.txt
```

```bash
uv pip compile configs/keras_ref.in --python $ATTENDANCE_WORK/envs/keras_ref_linux/bin/python --generate-hashes --no-annotate --no-header -o configs/keras_ref.lock.txt
```

## 4. Pretrained models

Sources, sizes and hashes are in `configs/pretrained.json`. Read `docs/licences.md` before using the weights.

```powershell
$p = Get-Content configs/pretrained.json -Raw | ConvertFrom-Json
foreach ($m in $p.lvface_b, $p.senet50) { curl.exe -fL --retry 3 -o "$w\weights\$($m.file)" $m.source }
git clone https://github.com/bytedance/LVFace.git "$w\repos\LVFace"
git -C "$w\repos\LVFace" checkout $p.lvface_b.code_commit
```

## 5. Checks

Each prints PASS or FAIL per check and exits with 1 if anything fails. The first needs our private data. The last also
needs the old system's files.

```powershell
& "$w\envs\main\Scripts\python.exe" scripts/audit_inputs.py
& "$w\envs\main\Scripts\python.exe" scripts/check_env.py main
```

```bash
$ATTENDANCE_WORK/envs/keras_ref_linux/bin/python -B scripts/check_env.py keras_ref
```

## 6. Photos: IDs, faces and the review page

These need the private photos. Run them once, in this order. They print counts only and write to `private/` and `$w`.
`tests/test_faces.py` and `tests/test_duplicates.py` need `astronaut.png` from scikit-image in `$w\testdata\`.

```powershell
$py = "$w\envs\main\Scripts\python.exe"
& $py tests/test_faces.py; & $py tests/test_duplicates.py
& $py scripts/assign_ids.py
& $py scripts/detect_faces.py
& $py scripts/find_duplicates.py
& $py scripts/build_review.py
# After the review, with answers.csv in private/review/:
& $py scripts/make_splits.py
& $py tests/test_splits.py
& $py scripts/data_report.py
```

## 7. Port check, practice run and training

The practice photos come from the FEI Face Database (`originalimages_part1.zip`, see the evaluation plan). Put the file in
`$w\practice\download\`. Its terms do not allow sharing the images.

```powershell
& $py scripts/prepare_practice.py                # chooses, checks, detects and splits the practice photos
& $py scripts/check_port.py input                # then the Keras side in Ubuntu, below, then:
& $py scripts/check_port.py compare              # results/port_check.json
& $py scripts/check_models.py                    # results/model_b_choice.json
& $py scripts/practice_checks.py run senet50     # complete pipeline; also with lvface_b
& $py scripts/practice_checks.py repeat senet50  # also with lvface_b
& $py scripts/practice_checks.py epochs senet50  # also with lvface_b
& $py scripts/explain_loss.py senet50            # also with lvface_b; results/small_loss.json
& $py scripts/practice_checks.py report          # results/practice_checks.json
```

```bash
$ATTENDANCE_WORK/envs/keras_ref_linux/bin/python -B scripts/check_port.py keras
```

`tests/test_pipeline.py` runs without student photos. One of its tests needs the GPU, the weights and the practice photos.

Student photos, only from a clean commit that is on the public repository. An interrupted run continues with the same
command. No accuracy is shown.

```powershell
& $py scripts/run_experiment.py students senet50 --smoke   # one epoch: loss, memory and time
& $py scripts/run_experiment.py students senet50
& $py scripts/record_run.py students senet50               # checks and SHA-256, results/predictions_senet50.json
& $py scripts/measure_speed.py students senet50            # results/speed_senet50.json
```

## 8. Public experiments

The plan is in `docs/public_plan.md`, and `docs/public_data.md` says where the data come from. Put the downloaded files in
`$w\public\chokepoint\download\` and `$w\public\pguface\download\`, beside the records `zenodo_record.json` and `files.json` of the two sites.
Model C needs its weights and one code file from the release named in `configs/adaface.json`:

```powershell
$c = Get-Content configs/adaface.json -Raw | ConvertFrom-Json
curl.exe -fL -o "$w\weights\$($c.file)" $c.source
curl.exe -fL --create-dirs -o "$w\repos\adaface_ir101_webface12m\$($c.code_file)" "$($c.code)/resolve/$($c.code_commit)/$($c.code_file)"
```

**If Windows blocks PyTorch** ("An Application Control policy has blocked this file"), leave the security setting alone and use Ubuntu under
WSL2. `configs/main_linux.lock.txt` has the same versions as `configs/main.lock.txt`. With the variables of section 3:

```bash
uv venv --python 3.11 --managed-python $ATTENDANCE_WORK/envs/main_linux
uv pip sync configs/main_linux.lock.txt --python $ATTENDANCE_WORK/envs/main_linux/bin/python --torch-backend cu124 --require-hashes
```

The commands are the same on both systems. Checks and tests, which need no new data:

```bash
py=$ATTENDANCE_WORK/envs/main_linux/bin/python
$py tests/test_public.py
$py scripts/practice_public.py build                       # imitation datasets from the FEI photos
$py scripts/detect_public.py practice_pguface photos       # also practice_chokepoint with stills, portal1 and portal2
$py scripts/run_public.py practice A                       # also B and C
$py scripts/check_public_models.py input                   # also same, pipeline and, last, report
```

The datasets. Recognition starts only when the plan is approved and public:

```bash
$py scripts/prepare_public.py extract                      # checksums, then unpacking
$py scripts/prepare_public.py count                        # results/public_data.json
$py scripts/detect_public.py chokepoint portal1            # also portal2 and stills; pguface photos
$py scripts/run_public.py public A                         # also B and C; and: students C
$py scripts/run_public.py record                           # commit results/public/predictions.json at once
$py scripts/score_public.py public --score                 # once
# Separate recount, with an environment that has SciPy; $d is $ATTENDANCE_WORK
python tests/recount_public.py results/public $d/runs/public_public $d/public/chokepoint/extracted/groundtruth/groundtruth $d/public/pguface/longer_gap.txt
```

The sensitivity analysis was added after the results were known. It reads the saved scores and runs no model:

```bash
$py tests/test_sensitivity.py
$py scripts/sensitivity_chokepoint.py                      # results/public/chokepoint_sensitivity.json
python tests/recount_sensitivity.py results/public/chokepoint_sensitivity.json $d/runs/public_public    # separate check
```

## 9. Scoring both models

`scripts/compare.py` scores both models together. The practice photos may be scored at any time:

```powershell
& $py tests/test_compare.py
& $py scripts/compare.py practice    # results/practice/, not a result of the study
```

SciPy is used only to check the statistics a second way. It has its own small environment, so that the main one stays as it
was when the models were trained:

```powershell
uv venv "$w\envs\stats_check" --python $py
uv pip sync configs/stats_check.lock.txt --python "$w\envs\stats_check\Scripts\python.exe" --require-hashes
& "$w\envs\stats_check\Scripts\python.exe" -B tests/check_statistics.py
```

Student photos are scored in phase 5 only. The script refuses unless everything is committed and public, both SHA-256
records are committed, both models ran with exactly this code, and every saved file matches its record.

```powershell
& $py scripts/compare.py students --score-students    # results/comparison.json, per_photo.csv, per_student.csv
```
