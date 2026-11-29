# Contributing

## Daily workflow

1. `git pull` before you start.
2. Make a branch: `git checkout -b yourname/short-description`.
3. Commit small, with clear messages: `git add <files>; git commit -m "Part3: add dropout sweep"`.
4. `git push -u origin yourname/short-description`, then open a pull request on GitHub.
5. A teammate reviews and merges. Do not push straight to `main`.

## Notebooks

- Notebooks merge badly. Only one person edits a given notebook at a time; say so in the group chat.
- Clear or keep outputs consistently: outputs bloat the diff, so do not commit executed `*_run.ipynb` copies (they are git-ignored).
- Restart the kernel and run all cells before committing, so the notebook runs top to bottom.

## Do not commit

- `.venv/`, `__pycache__/`, API keys or passwords.
- Large new data files without telling the team first.

## Final test window rule (agreed Nov 30)

- Test windows: weekly from 2025-01-01, daily from 2026-08-20 (see `W_SPLIT` and `D_SPLIT` in `gaslab/pipeline.py`).
- All tuning, model selection and ablations use train and validation windows only.
- The test windows are scored once, at the end, after the team agrees on the final model.
- Orville and Yixin check on Sat Dec 5 that no result before then used the test window.
- A change to `W_SPLIT` or `D_SPLIT` needs the whole team's agreement in the group chat first.

## Meetings

Notes go in `meetings/YYYY-MM-DD.md`: who came, decisions, owners with dates, open questions.
