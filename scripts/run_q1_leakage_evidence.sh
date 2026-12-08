#!/usr/bin/env bash
# Q1 controlled leakage; two approved diagnostic fits, no test access.
set -Eeuo pipefail
export GIT_PAGER=cat PAGER=cat GIT_TERMINAL_PROMPT=0
export GIT_EDITOR=false GIT_SEQUENCE_EDITOR=false GIT_MERGE_AUTOEDIT=no
trap 'rc=$?; printf "\nQ1_WORKFLOW_EXIT=%s\n" "$rc"' EXIT
[[ $EUID -ne 0 ]] || { echo 'STOP: normal user required' >&2; exit 2; }
ROOT="$HOME/DevTools/GitHub/Repositories"
REPO="$ROOT/Masters_Courses"
P="Machine_Learning/Midterm_Take_Home"
PROJECT="$REPO/$P"
SYNC="$ROOT/Linux_Works/Linux_Zero_to_Server/scripts/linuxworks_git_reliable.sh"
REL="$P/results/q1/leakage_evidence"
cd "$REPO"
[[ "$(git rev-parse --show-toplevel)" == "$REPO" && "$(git branch --show-current)" == main ]] || { echo 'STOP: wrong checkout' >&2; exit 2; }
[[ "$(git rev-parse --abbrev-ref --symbolic-full-name '@{upstream}')" == origin/main ]] || { echo 'STOP: upstream mismatch' >&2; exit 2; }
case "$(git remote get-url origin)" in
  https://github.com/Coder-BerkayC/Masters_Courses|https://github.com/Coder-BerkayC/Masters_Courses.git|git@github.com:Coder-BerkayC/Masters_Courses|git@github.com:Coder-BerkayC/Masters_Courses.git) ;;
  *) echo 'STOP: wrong origin' >&2; exit 2 ;;
esac
[[ -z "$(git status --porcelain=v1 --untracked-files=all)" ]] || { echo 'STOP: dirty checkout' >&2; exit 2; }
bash "$SYNC" sync Masters_Courses
[[ "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]] || { echo 'STOP: unpublished local commits' >&2; exit 2; }
SOURCE="$(git rev-parse HEAD)"
[[ ! -e "$REPO/$REL" ]] || { echo 'STOP: diagnostics evidence already published; no overwrite' >&2; exit 2; }
[[ -d "$PROJECT/scratch/real_cv/mlp_lbfgs_smoothmax_full" ]] || { echo "STOP: missing saved continuation checkpoints" >&2; exit 2; }
[[ ! -e "$PROJECT/scratch/real_cv/q1_leakage/ledger.json" ]] || { echo "STOP: Q1 ledger exists; review, do not rerun" >&2; exit 2; }
PY=""
for candidate in "$PROJECT/.venv/bin/python" "$REPO/.venv/bin/python" "$(command -v python3 || true)"; do
  if [[ -x "$candidate" ]] && "$candidate" -c 'import torch,numpy,pandas,sklearn,optuna,pytest; assert torch.version.cuda is None' >/dev/null 2>&1; then PY="$candidate"; break; fi
done
[[ -n "$PY" ]] || { echo 'STOP: existing CPU training Python missing' >&2; exit 2; }
shopt -s nullglob
for prior in "$PROJECT"/scratch/q1_leakage.*/publish; do
  [[ ! -e "$prior" ]] || { echo "STOP: previous diagnostic output exists; inspect/recover $prior without rerunning" >&2; exit 2; }
done
RUN="$(mktemp -d "$PROJECT/scratch/q1_leakage.XXXXXX")"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$RUN/q1_leakage_$STAMP.txt"
LOGREL="$P/logs/q1_leakage_$STAMP.txt"
[[ ! -e "$REPO/$LOGREL" ]] || { echo 'STOP: log name collision' >&2; exit 2; }
echo "LOCAL_EVIDENCE=$RUN"
cd "$PROJECT"
set +e
(
  echo "source=$SOURCE"
  echo "utc=$STAMP"
  "$PY" -c 'import sys, torch, numpy, pandas, sklearn; print(sys.version); print("torch",torch.__version__,"numpy",numpy.__version__,"pandas",pandas.__version__,"sklearn",sklearn.__version__); assert torch.version.cuda is None'
  E=$?
  echo "environment_EXIT=$E"
  if [[ $E -ne 0 ]]; then exit "$E"; fi
  "$PY" -m pytest -q tests
  E=$?
  echo "tests_EXIT=$E"
  if [[ $E -ne 0 ]]; then exit "$E"; fi
  "$PY" -u scripts/run_q1_leakage_evidence.py --authorize-q1 --output "$RUN/publish"
  E=$?
  echo "q1_EXIT=$E"
  exit "$E"
) 2>&1 | tee "$LOG"
PIPE_RESULTS=("${PIPESTATUS[@]}")
STATUS="${PIPE_RESULTS[0]}"
set -e
[[ "${PIPE_RESULTS[1]}" -eq 0 ]] || { echo "STOP: log write failed; inspect $RUN" >&2; exit 2; }
echo "RUN_STATUS=$STATUS" | tee -a "$LOG"
cd "$REPO"
[[ -z "$(git status --porcelain=v1 --untracked-files=all)" ]] || { echo "STOP: worktree changed; evidence retained $RUN" >&2; exit 2; }
bash "$SYNC" sync Masters_Courses
[[ "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]] || { echo "STOP: unpublished commits; evidence retained $RUN" >&2; exit 2; }
git merge-base --is-ancestor "$SOURCE" HEAD
git --no-pager diff --quiet "$SOURCE" HEAD -- "$P/src" "$P/configs" "$P/tests" "$P/scripts" "$P/data/splits" "$P/logs" "$P/results/split" "$P/results/validation" "$P/results/test" "$P/results/audit" "$P/results/data_treatment" "$P/results/cv" "$P/results/q1" || { echo "STOP: sources changed; evidence retained $RUN" >&2; exit 2; }
[[ ! -e "$REPO/$LOGREL" ]] || { echo "STOP: log collision; evidence retained $RUN" >&2; exit 2; }
SUCCESS=0
if [[ $STATUS -eq 0 ]]; then
  grep -Fxq 'Q1_LEAKAGE_PASS; 2 DIAGNOSTIC FITS; 10842 CUMULATIVE; NO TEST ACCESS' "$LOG" || { echo 'STOP: Q1 marker missing' >&2; exit 2; }
  SUCCESS=1
fi
if [[ $SUCCESS -eq 1 ]]; then
  "$PY" -c 'import csv,hashlib,json,pathlib,sys; p=pathlib.Path(sys.argv[1]); m=json.loads((p/"manifest.json").read_text()); assert m["new_fits"]==2 and m["cumulative_completed"]==10842 and m["train_rows"]==6630 and m["validation_rows"]==1421 and m["invalid_arm_excluded_from_selection"] and m["test_access"]=="NONE_CCPP_ALREADY_CONSUMED_QSAR_LOCKED"; expected={"dataset_audit.csv","sampling_comparison.csv","protocol.svg","leakage_metrics.csv","scaler_statistics.csv","validation_delta.csv"}; assert set(m["files"])==expected and set(x.name for x in p.iterdir())==expected|{"manifest.json"}; assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==h for n,h in m["files"].items()); assert len(list(csv.DictReader((p/"leakage_metrics.csv").read_text().splitlines())))==4' "$RUN/publish"
  [[ ! -e "$REPO/$REL" ]] || { echo 'STOP: output collision' >&2; exit 2; }
  mkdir -p "$(dirname "$REPO/$REL")"
  cp -a "$RUN/publish" "$REPO/$REL"
  git add -- "$REL"
fi
cp "$LOG" "$REPO/$LOGREL"
git add -- "$LOGREL"
EXPECTED=1
if [[ $SUCCESS -eq 1 ]]; then EXPECTED=8; fi
[[ "$(git --no-pager diff --cached --name-only | wc -l)" -eq "$EXPECTED" ]] || { echo 'STOP: staged count mismatch' >&2; exit 2; }
while IFS= read -r f; do
  case "$f" in
    "$LOGREL") ;;
    "$REL/"*) [[ $SUCCESS -eq 1 ]] || exit 2 ;;
    *) echo "STOP: unexpected staged file $f" >&2; exit 2 ;;
  esac
done < <(git --no-pager diff --cached --name-only)
git --no-pager diff --cached --check
git commit -m "Record Q1 leakage and audit evidence $STAMP status $STATUS"
if ! git -c http.version=HTTP/1.1 push origin HEAD:refs/heads/main; then
  echo "STOP: evidence commit local only; retained $RUN; investigate before retry" >&2
  exit 3
fi
COMMIT="$(git rev-parse HEAD)"
[[ "$COMMIT" == "$(git ls-remote origin refs/heads/main | awk '{print $1}')" ]] || { echo 'STOP: remote SHA not verified' >&2; exit 3; }
echo "Q1_EVIDENCE_PUBLISHED=$COMMIT"
echo "https://github.com/Coder-BerkayC/Masters_Courses/blob/$COMMIT/$LOGREL"
if [[ $SUCCESS -eq 1 ]]; then
  echo "https://github.com/Coder-BerkayC/Masters_Courses/tree/$COMMIT/$REL"
fi
exit "$STATUS"
