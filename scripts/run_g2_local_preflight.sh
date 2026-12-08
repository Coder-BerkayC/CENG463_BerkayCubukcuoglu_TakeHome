#!/usr/bin/env bash
# G2: synthetic tests only; one scoped GitHub evidence push, no real-data fits.
set -Eeuo pipefail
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
REL="Machine_Learning/Midterm_Take_Home/logs/g2_local_"$STAMP".txt"
LOG="$REPO/$REL"
[[ ! -e "$LOG" ]] || { echo 'STOP: duplicate log filename' >&2; exit 2; }
cd "$PROJECT"
printf 'G2 synthetic-only check\nstamp=%s\nsource=%s\npython=%s\n' "$STAMP" "$HEAD_BEFORE" "$PY" > "$LOG"
step() {
  local name="$1" status=0
  shift
  echo "RUN $name"
  printf '\n=== %s ===\n' "$name" >> "$LOG"
  "$@" >> "$LOG" 2>&1 || status=$?
  printf '%s_EXIT=%s\n' "$name" "$status" >> "$LOG"
  if ((status)); then echo "FAIL $name ($status)"; else echo "PASS $name"; fi
  return "$status"
}
RUN_STATUS=0
step environment "$PY" -c 'import importlib.metadata as m; import sys; print("Python",sys.version); [print(p,m.version(p)) for p in ["numpy","scikit-learn","torch","optuna","pytest"]]' || RUN_STATUS=$?
if ((RUN_STATUS == 0)); then step config "$PY" scripts/preflight_synthetic.py || RUN_STATUS=$?; fi
if ((RUN_STATUS == 0)); then step tests timeout 180s "$PY" -m pytest -q tests || RUN_STATUS=$?; fi
printf 'RUN_STATUS=%s\n' "$RUN_STATUS" >> "$LOG"
cd "$REPO"
[[ "$(git rev-parse HEAD)" == "$HEAD_BEFORE" ]] || { echo 'STOP: HEAD changed during check' >&2; exit 2; }
[[ "$(git status --porcelain=v1 --untracked-files=all)" == "?? $REL" ]] || { echo 'STOP: unexpected worktree changes, log retained locally' >&2; exit 2; }
git add -- "$REL"
[[ "$(git diff --cached --name-only)" == "$REL" ]] || { echo 'STOP: unexpected staged files' >&2; exit 2; }
git diff --cached --check
git commit -m "Record G2 local synthetic verification $STAMP"
echo 'PUSH scoped run evidence to origin/main'
if ! git push origin HEAD:refs/heads/main; then
  echo 'STOP: evidence commit local only; investigate before retry' >&2
  exit 3
fi
NEW_HEAD="$(git rev-parse HEAD)"
REMOTE_HEAD="$(git ls-remote origin refs/heads/main | awk '{print $1}')" || { echo 'STOP: cannot verify remote push' >&2; exit 3; }
[[ "$NEW_HEAD" == "$REMOTE_HEAD" ]] || { echo 'STOP: remote SHA not verified' >&2; exit 3; }
echo "G2_EVIDENCE_PUBLISHED=$NEW_HEAD"
if ((RUN_STATUS)); then echo 'Tests failed; evidence published. Review before next action.' >&2; exit "$RUN_STATUS"; fi
echo 'G2_LOCAL_PREFLIGHT_PASS; NO REAL FITS; TEST LOCKED'
