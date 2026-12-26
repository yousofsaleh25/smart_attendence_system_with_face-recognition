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

The hooks block a commit if a file, a path or the commit message contains a student's name, or if a file is an image,
video, archive, database, model or embedding. `git commit --no-verify` skips them, so never use it here. The hooks need
the private photo folders, and block every commit if they cannot read the names. Without our data, leave them off.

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
The lock files hold exact versions and hashes. `--no-bin --no-registry` keeps the extra Python out of the system.

```powershell
uv venv --python 3.11 "$w\envs\main"
uv pip sync configs/main.lock.txt --python "$w\envs\main\Scripts\python.exe" --torch-backend cu124 --require-hashes --link-mode copy

uv python install 3.10.20 --install-dir "$w\python" --no-bin --no-registry
uv venv --python "$w\python\cpython-3.10.20-windows-x86_64-none\python.exe" "$w\envs\keras_ref"
uv pip sync configs/keras_ref.lock.txt --python "$w\envs\keras_ref\Scripts\python.exe" --require-hashes --link-mode copy
```

On a machine with Windows Smart App Control switched on, `keras_ref` installs but TensorFlow does not start, because its
files are not signed. See `docs/audit.md`.

To change a package, edit the matching `.in` file, run the command below, then sync again.

```powershell
uv pip compile configs/main.in --python "$w\envs\main\Scripts\python.exe" --torch-backend cu124 --generate-hashes --no-annotate --no-header -o configs/main.lock.txt
uv pip compile configs/keras_ref.in --python "$w\envs\keras_ref\Scripts\python.exe" --generate-hashes --no-annotate --no-header -o configs/keras_ref.lock.txt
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
& "$w\envs\keras_ref\Scripts\python.exe" scripts/check_env.py keras_ref
```
