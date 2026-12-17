"""Publish completed validation results to a new GitHub branch (explicit opt-in)."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import distribution

OWNER = "yamenetoo"
REPO = "Artificial-Neural-Network-Analysis-Using-Statistical-Approaches"
BASE = "neunet-validation-fast-v2"
REMOTE = f"https://github.com/{OWNER}/{REPO}.git"
FILES = ("replicates.csv", "summary.csv", "timing.csv", "metadata.json")


def get_token():
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("GITHUB_TOKEN")
        except Exception:
            raise RuntimeError("Enable the GITHUB_TOKEN secret in Kaggle Add-ons > Secrets.") from None
    if not token or not token.strip():
        raise RuntimeError("GITHUB_TOKEN is empty.")
    return token.strip()


def collect(source, target):
    """Copy only known, completed statistical output; exclude logs and credentials."""
    source = Path(source)
    status = json.loads((source / "job_status.json").read_text())
    if status != {"audit": 0, "scaling": 0}:
        raise ValueError("Both workers must have completed successfully.")
    audits = list((source / "audit").glob("K*/metadata.json"))
    if len(audits) != 1:
        raise ValueError("Expected exactly one completed audit case; use a fresh run directory.")
    cases = [audits[0].parent] + [source / "scaling" / f"K{k}" for k in (100,500,1000,1500,2000)]
    target = Path(target)
    target.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "job_status.json", target / "job_status.json")
    table = ["# Completed validation results", "", "Observed Monte Carlo estimates, not general deep-network FDR guarantees.", ""]
    for case in cases:
        m = json.loads((case / "metadata.json").read_text())
        reps = int(m["reps"])
        audit = case.parent.name == "audit"
        if reps < 1:
            raise ValueError("Invalid replication count.")
        def read(name):
            with (case / name).open(newline="") as f:
                return list(csv.DictReader(f))
        raw, timing, summary = read("replicates.csv"), read("timing.csv"), read("summary.csv")
        methods = {"multinomial-IFB", "direct-score-bootstrap", "gaussian-IFB", "normal-IFB"} if audit else {"multinomial-IFB"}
        pairs = {(method,d) for method in methods for d in ("forward","reverse")}
        expected = {(i,method,d) for i in range(reps) for method,d in pairs}
        actual = {(int(r["rep"]),r["method"],r["direction"]) for r in raw}
        if (len(raw) != len(expected) or actual != expected or len(timing) != reps
                or {int(r["rep"]) for r in timing} != set(range(reps))
                or len(summary) != len(pairs)
                or {(r["method"],r["direction"]) for r in summary} != pairs
                or any(int(r["reps"]) != reps for r in summary)):
            raise ValueError(f"Incomplete or inconsistent replication records: {case.name}")
        relative = case.relative_to(source)
        dest = target / relative
        dest.mkdir(parents=True)
        for name in FILES:
            p = case / name
            if p.is_symlink() or p.stat().st_size > 50_000_000:
                raise ValueError(f"Unexpected result file: {name}")
            shutil.copyfile(p, dest / name)
        table.extend([f"## {relative.as_posix()} (n={int(m['n'])}, K={int(m['K'])}, B={int(m['B'])}, repetitions={reps})", "",
                      "| Method | Direction | FDR | Power | Type I error | FDR MCSE |",
                      "|---|---|---:|---:|---:|---:|"])
        for r in summary:
            nums = [f"{100*float(r[key]):.4f}%" for key in ("FDP_mean","power_mean","type1_mean","FDP_mcse")]
            table.append("| " + " | ".join([r["method"],r["direction"],*nums]) + " |")
        table.append("")
    (target / "TABLES.md").write_text("\n".join(table), encoding="utf-8")
    return len(list(target.rglob("*.csv")))


def publish(source, token=None, *, remote=REMOTE):
    token = get_token() if token is None else token
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    branch = f"neunet-results-{stamp}"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        stage = tmp / "validated"
        count = collect(source, stage)
        checkout = tmp / "repository"
        subprocess.run(["git","clone","--depth","1","--single-branch","--branch",BASE,remote,str(checkout)],check=True)
        def git(*args, env=None):
            subprocess.run(["git","-c","credential.helper=",*args], cwd=checkout, env=env, check=True)
        git("checkout","-b",branch)
        git("config","user.name",OWNER)
        git("config","user.email","48772383+yamenetoo@users.noreply.github.com")
        dest = checkout / "neunet-results" / stamp
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(stage,dest)
        provenance = {"package_version":"2.0.2"}
        try:
            dist = distribution("neunet-fast-validation")
            provenance["package_version"] = dist.version
            direct = json.loads(dist.read_text("direct_url.json") or "{}")
            commit = direct.get("vcs_info",{}).get("commit_id")
            if commit:
                provenance["installed_source_commit"] = commit
        except Exception:
            pass
        (dest / "provenance.json").write_text(json.dumps(provenance,indent=2))
        git("add","--",str(dest.relative_to(checkout)))
        git("commit","-m",f"NEUNET completed validation {stamp}")
        askpass = tmp / "askpass.sh"
        askpass.write_text('#!/bin/sh\ncase "$1" in\n*Username*) printf "%s\\n" "$NEUNET_GH_USER";;\n*) printf "%s\\n" "$NEUNET_GH_TOKEN";;\nesac\n')
        askpass.chmod(0o700)
        env = os.environ.copy()
        env.update(GIT_ASKPASS=str(askpass),GIT_TERMINAL_PROMPT="0",NEUNET_GH_USER=OWNER,NEUNET_GH_TOKEN=token)
        env.pop("GITHUB_TOKEN",None)
        git("push","origin",f"HEAD:refs/heads/{branch}",env=env)
    url = f"https://github.com/{OWNER}/{REPO}/tree/{branch}/neunet-results/{stamp}"
    print(f"Published {count} CSV files, metadata and tables: {url}",flush=True)
    return url


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True,help="Completed dual run directory")
    args = parser.parse_args()
    publish(args.out)


if __name__ == "__main__":
    main()
