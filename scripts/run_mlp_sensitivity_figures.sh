#!/usr/bin/env bash
# Render existing results, never fit; publish only the generated diagnostics.
set -Eeuo pipefail
[[ $EUID -ne 0 ]] || { echo 'STOP: normal user required' >&2; exit 2; }
ROOT="$HOME/DevTools/GitHub/Repositories"
REPO="$ROOT/Masters_Courses"
PROJECT="$REPO/Machine_Learning/Midterm_Take_Home"
REL="Machine_Learning/Midterm_Take_Home/results/figures/mlp_sensitivity"
SYNC="$ROOT/Linux_Works/Linux_Zero_to_Server/scripts/linuxworks_git_reliable.sh"
cd "$REPO"
[[ "$(git rev-parse --show-toplevel)" == "$REPO" && "$(git branch --show-current)" == main ]] || { echo 'STOP: wrong checkout' >&2; exit 2; }
[[ "$(git rev-parse --abbrev-ref --symbolic-full-name '@{upstream}')" == origin/main ]] || { echo 'STOP: upstream mismatch' >&2; exit 2; }
case "$(git remote get-url origin)" in
  https://github.com/Coder-BerkayC/Masters_Courses|https://github.com/Coder-BerkayC/Masters_Courses.git|git@github.com:Coder-BerkayC/Masters_Courses|git@github.com:Coder-BerkayC/Masters_Courses.git) ;;
  *) echo 'STOP: wrong origin' >&2; exit 2 ;;
esac
[[ -z "$(git status --porcelain=v1 --untracked-files=all)" ]] || { echo 'STOP: worktree dirty' >&2; exit 2; }
bash "$SYNC" sync Masters_Courses
[[ "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]] || { echo 'STOP: unpublished local commits' >&2; exit 2; }
SOURCE="$(git rev-parse HEAD)"
[[ ! -e "$REPO/$REL" ]] || { echo 'STOP: diagnostics already exist; no overwrite' >&2; exit 2; }
[[ -d "$PROJECT/scratch/real_cv/folds" ]] || { echo 'STOP: local monitor histories missing' >&2; exit 2; }
PY=""
for candidate in "$PROJECT/.venv/bin/python" "$REPO/.venv/bin/python" "$(command -v python3 || true)"; do
  if [[ -x "$candidate" ]] && "$candidate" -c 'import numpy, matplotlib.pyplot' >/dev/null 2>&1; then
    PY="$candidate"; break
  fi
done
if [[ -z "$PY" ]]; then
  echo 'Matplotlib not found. Creating isolated plotting environment in ignored scratch; training environment unchanged.'
  PLOTENV="$PROJECT/scratch/diagnostic_plot_venv"
  if command -v uv >/dev/null 2>&1; then
    [[ -x "$PLOTENV/bin/python" ]] || uv venv "$PLOTENV" --python "$PROJECT/.venv/bin/python"
    uv pip install --python "$PLOTENV/bin/python" 'matplotlib>=3.8,<4'
  else
    python3 -m venv "$PLOTENV"
    "$PLOTENV/bin/python" -m pip install 'matplotlib>=3.8,<4'
  fi
  PY="$PLOTENV/bin/python"
fi
cd "$PROJECT"
"$PY" -u scripts/build_mlp_sensitivity_figures.py
cd "$REPO"
# Move only this freshly produced directory into ignored scratch during sync.
# On any error it stays there; never discard or regenerate figures automatically.
HOLD="$(mktemp -d "$PROJECT/scratch/diagnostics_publish.XXXXXX")"
mv -- "$REPO/$REL" "$HOLD/mlp_sensitivity"
echo "FIGURES_RETAINED=$HOLD/mlp_sensitivity"
[[ -z "$(git status --porcelain=v1 --untracked-files=all)" ]] || { echo 'STOP: unrelated changes; figures retained at path above' >&2; exit 2; }
bash "$SYNC" sync Masters_Courses
git merge-base --is-ancestor "$SOURCE" HEAD
git diff --quiet "$SOURCE" HEAD -- "$PROJECT/scripts/build_mlp_sensitivity_figures.py" "$PROJECT/scripts/run_mlp_sensitivity_figures.sh" "$PROJECT/scripts/build_model_diagnostic_figures.py" "$PROJECT/configs/mlp_overfitting_sensitivity_proposal.json" "$PROJECT/logs" || { echo 'STOP: diagnostic sources changed; figures retained' >&2; exit 2; }
[[ "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]] || { echo 'STOP: unpublished local commits' >&2; exit 2; }
[[ ! -e "$REPO/$REL" ]] || { echo 'STOP: output collision; figures retained' >&2; exit 2; }
mv -- "$HOLD/mlp_sensitivity" "$REPO/$REL"
rmdir "$HOLD"
"$PY" -c 'import hashlib,json,pathlib,sys; p=pathlib.Path(sys.argv[1]); m=json.loads((p/"manifest.json").read_text()); assert m["png_count"]==67 and m["monitor_checkpoints"]==280 and m["historical_fits"]==10680 and m["new_fits"]==0; assert set(m["files"])=={x.name for x in p.iterdir() if x.name!="manifest.json"}; assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==h for n,h in m["files"].items())' "$REPO/$REL"
git add -- "$REL"
[[ "$(git diff --cached --name-only | wc -l)" -eq 70 ]] || { echo 'STOP: unexpected staged file count' >&2; exit 2; }
if git diff --cached --name-only | grep -v "^$REL/" ; then
  echo 'STOP: unrelated staged files' >&2; exit 2
fi
git diff --cached --check
git commit -m "Publish verified MLP sensitivity loss and comparison PNGs"
if ! git -c http.version=HTTP/1.1 push origin HEAD:refs/heads/main; then
  echo 'STOP: figure commit retained locally; review before retry' >&2; exit 3
fi
COMMIT="$(git rev-parse HEAD)"
[[ "$COMMIT" == "$(git ls-remote origin refs/heads/main | awk '{print $1}')" ]] || { echo 'STOP: remote SHA not verified' >&2; exit 3; }
echo "SENS_FIGURES_EVIDENCE_PUBLISHED=$COMMIT"
echo "https://github.com/Coder-BerkayC/Masters_Courses/tree/$COMMIT/$REL"
echo 'SENS_FIGURES_LOCAL_PASS; ZERO NEW FITS; FINAL TEST LOCKED'
