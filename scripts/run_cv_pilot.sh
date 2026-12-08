#!/usr/bin/env bash
# Bounded real training-only pilot; explicit authorization and published G2 log required.
set -Eeuo pipefail
[[ $# == 2 && "$1" == --authorize-pilot ]] || { echo 'STOP: explicit --authorize-pilot and G2 log filename required' >&2; exit 2; }
EVIDENCE="$2"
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
REL="Machine_Learning/Midterm_Take_Home/logs/cv_pilot_"$STAMP".txt"
LOG="$REPO/$REL"
[[ ! -e "$LOG" ]] || { echo 'STOP: duplicate log filename' >&2; exit 2; }
cd "$PROJECT"
printf 'Bounded 14-fold real training pilot\nstamp=%s\nsource=%s\npython=%s\n' "$STAMP" "$HEAD_BEFORE" "$PY" > "$LOG"
RUN_STATUS=0
"$PY" -u scripts/run_cv_pilot.py --authorize-pilot --evidence "$EVIDENCE" 2>&1 | tee -a "$LOG" || RUN_STATUS=$?
printf 'RUN_STATUS=%s\n' "$RUN_STATUS" >> "$LOG"
cd "$REPO"
[[ "$(git rev-parse HEAD)" == "$HEAD_BEFORE" ]] || { echo 'STOP: HEAD changed during check' >&2; exit 2; }
[[ "$(git status --porcelain=v1 --untracked-files=all)" == "?? $REL" ]] || { echo 'STOP: unexpected worktree changes, log retained locally' >&2; exit 2; }
git add -- "$REL"
[[ "$(git diff --cached --name-only)" == "$REL" ]] || { echo 'STOP: unexpected staged files' >&2; exit 2; }
git diff --cached --check
git commit -m "Record bounded real CV pilot evidence $STAMP"
echo 'PUSH scoped run evidence to origin/main'
if ! git push origin HEAD:refs/heads/main; then
  echo 'STOP: evidence commit local only; investigate before retry' >&2
  exit 3
fi
NEW_HEAD="$(git rev-parse HEAD)"
REMOTE_HEAD="$(git ls-remote origin refs/heads/main | awk '{print $1}')" || { echo 'STOP: cannot verify remote push' >&2; exit 3; }
[[ "$NEW_HEAD" == "$REMOTE_HEAD" ]] || { echo 'STOP: remote SHA not verified' >&2; exit 3; }
echo "CV_PILOT_EVIDENCE_PUBLISHED=$NEW_HEAD"
if ((RUN_STATUS)); then echo 'Pilot failed; evidence published. Review before next action.' >&2; exit "$RUN_STATUS"; fi
echo 'CV_PILOT_LOCAL_PASS; FULL GRID NOT LAUNCHED; TEST LOCKED'
