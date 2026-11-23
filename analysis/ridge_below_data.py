"""Row files of the below-ridge sets (results/ridge_below*.md).

Data: the rows that harness/run.sh writes (<set>_<job>_r<rank>.jsonl) in LM_DATA=<dir>[:<dir>] (default: data/).
Job: all job ids in the directories; set JOB_<SET>=<id> (for example JOB_BXTS=12345) to read one job only. If a set has
rows of more than one job in the directories, the scripts stop and ask for JOB_<SET> (rows of two jobs are never mixed).
A kind with _v1 in its name (bxts_v1, bxts_v1_ref) reads the rows of its set without _v1 and needs JOB_<KIND>."""
import glob, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIRS = os.environ.get('LM_DATA', os.path.join(ROOT, 'data')).split(':')


def job(kind): return os.environ.get(f'JOB_{kind.upper()}', '*')


def _all(kind):
    s = kind.replace('_v1', ''); j = job(kind)
    if '_v1' in kind and j == '*': sys.exit(f'{kind}: set JOB_{kind.upper()}=<id> (the job of the v1 rows of {s})')
    pat = re.compile(rf'^{re.escape(s)}_({j if j != "*" else r"[0-9]+"})_r[0-9]+\.jsonl$')
    out = [os.path.join(d, f) for d in DIRS if os.path.isdir(d) for f in sorted(os.listdir(d)) if pat.match(f)]
    ids = sorted({pat.match(os.path.basename(f)).group(1) for f in out})
    if len(ids) > 1: sys.exit(f'{s}: rows of jobs {", ".join(ids)} in {":".join(DIRS)}; set JOB_{kind.upper()}=<id>')
    return out, ids


def files(kind, d=None):
    """The row files of kind (in directory d only, if given)."""
    out, _ = _all(kind)
    return [f for f in out if d is None or os.path.dirname(f) == d]


def jobs(kind): return ', '.join(_all(kind)[1]) or '-'
