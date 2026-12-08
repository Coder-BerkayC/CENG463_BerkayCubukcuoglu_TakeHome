#!/usr/bin/env bash
# Refinement round 1, training-only. Keep live logs ignored, publish a scoped snapshot after pause/completion.
set -Eeuo pipefail
[[ $# == 3 && "$1" == --authorize-refinement && ( "$3" == 1 || "$3" == 2 ) ]] || { echo 'STOP: --authorize-refinement G2_LOG_FILENAME WORKERS(1|2) required' >&2; exit 2; }
EVIDENCE="$2"
WORKERS="$3"
[[ $EUID -ne 0 ]] || { echo 'STOP: normal user required' >&2; exit 2; }
REPO="$HOME/DevTools/GitHub/Repositories/Masters_Courses"
PROJECT="$REPO/Machine_Learning/Midterm_Take_Home"
[[ -d "$REPO/.git" && ! -L "$REPO" ]] || { echo 'STOP: checkout missing' >&2; exit 2; }
cd "$REPO"
[[ "$(git rev-parse --show-toplevel)" == "$REPO" ]] || { echo 'STOP: wrong Git root' >&2; exit 2; }
[[ "$(git branch --show-current)" == main ]] || { echo 'STOP: branch must be main' >&2; exit 2; }
[[ "$(git rev-parse --abbrev-ref --symbolic-full-name '@{upstream}')" == origin/main ]] || { echo 'STOP: upstream mismatch' >&2; exit 2; }
case "$(git remote get-url origin)" in
  https://github.com/Coder-BerkayC/Masters_Courses|https://github.com/Coder-BerkayC/Masters_Courses.git|git@github.com:Coder-BerkayC/Masters_Courses|git@github.com:Coder-BerkayC/Masters_Courses.git) ;;
  *) echo 'STOP: wrong origin' >&2; exit 2 ;;
esac
[[ -z "$(git status --porcelain=v1 --untracked-files=all)" ]] || { echo 'STOP: worktree dirty' >&2; exit 2; }
[[ "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]] || { echo 'STOP: unsynced/unpublished commits' >&2; exit 2; }
HEAD_BEFORE="$(git rev-parse HEAD)"
[[ -f "$PROJECT/scripts/preflight_synthetic.py" && -d "$PROJECT/tests" ]] || { echo 'STOP: G2 code absent' >&2; exit 2; }
if [[ -x "$PROJECT/.venv/bin/python" ]]; then
  PY="$PROJECT/.venv/bin/python"
elif [[ -x "$REPO/.venv/bin/python" ]]; then
  PY="$REPO/.venv/bin/python"
else
  PY="$(command -v python3 || true)"
fi
[[ -n "$PY" ]] || { echo 'STOP: Python missing' >&2; exit 2; }
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
REL="Machine_Learning/Midterm_Take_Home/logs/cv_refinement_"$STAMP".txt"
WORK="$PROJECT/scratch/real_cv"
[[ -d "$WORK" && -f "$WORK/ledger.json" ]] || { echo 'STOP: original real pilot workspace missing' >&2; exit 2; }
LOG="$WORK/cv_refinement_$STAMP.raw.log"
[[ ! -e "$REPO/$REL" ]] || { echo 'STOP: duplicate evidence filename' >&2; exit 2; }
[[ ! -e "$LOG" ]] || { echo 'STOP: duplicate log filename' >&2; exit 2; }
cd "$PROJECT"
printf 'Refinement round 1 real training-only CV\nstamp=%s\nsource=%s\npython=%s\n' "$STAMP" "$HEAD_BEFORE" "$PY" > "$LOG"
RUN_STATUS=0
"$PY" -u scripts/run_cv_refinement.py --authorize-refinement --evidence "$EVIDENCE" --workers "$WORKERS" 2>&1 | tee -i -a "$LOG" || RUN_STATUS=$?
printf 'RUN_STATUS=%s\n' "$RUN_STATUS" >> "$LOG"
cd "$REPO"
[[ "$(git rev-parse HEAD)" == "$HEAD_BEFORE" ]] || { echo 'STOP: HEAD changed during check' >&2; exit 2; }
[[ -z "$(git status --porcelain=v1 --untracked-files=all)" ]] || { echo 'STOP: unexpected worktree changes, raw evidence retained in scratch' >&2; exit 2; }
# Long runs can overlap unrelated course commits on GitHub. Only fast-forward
# the clean checkout after training has ended, then publish the scoped log.
bash "$HOME/DevTools/GitHub/Repositories/Linux_Works/Linux_Zero_to_Server/scripts/linuxworks_git_reliable.sh" sync Masters_Courses
[[ ! -e "$REPO/$REL" ]] || { echo 'STOP: evidence filename collision' >&2; exit 2; }
sed 's/[[:blank:]]*$//' "$LOG" > "$REPO/$REL"
git add -- "$REL"
[[ "$(git diff --cached --name-only)" == "$REL" ]] || { echo 'STOP: unexpected staged files' >&2; exit 2; }
git diff --cached --check
git commit -m "Record refinement round 1 CV evidence $STAMP"
echo 'PUSH scoped run evidence to origin/main'
if ! git push origin HEAD:refs/heads/main; then
  echo 'STOP: evidence commit local only; investigate before retry' >&2
  exit 3
fi
NEW_HEAD="$(git rev-parse HEAD)"
REMOTE_HEAD="$(git ls-remote origin refs/heads/main | awk '{print $1}')" || { echo 'STOP: cannot verify remote push' >&2; exit 3; }
[[ "$NEW_HEAD" == "$REMOTE_HEAD" ]] || { echo 'STOP: remote SHA not verified' >&2; exit 3; }
echo "REFINEMENT_EVIDENCE_PUBLISHED=$NEW_HEAD"
if ((RUN_STATUS)); then echo 'Refinement stopped on error; evidence published. Do not retry automatically.' >&2; exit "$RUN_STATUS"; fi
if grep -q '^REFINEMENT_PASS;' "$LOG"; then
  echo 'REFINEMENT_LOCAL_PASS; FINAL TEST LOCKED'
elif grep -q '^REFINEMENT_PAUSED ' "$LOG"; then
  echo 'REFINEMENT_LOCAL_PAUSED; CHECKPOINTS RETAINED; FINAL TEST LOCKED'
else
  echo 'STOP: no verified completion or pause marker' >&2
  exit 2
fi
