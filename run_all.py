#esegue clinical_sim_images su tutte le cartelle di casi e salva un json per caso + un riepilogo
import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import clinical_sim_images as sim

RESULT_FILENAME = "session_result.json"


def find_cases(root):
    #cartella di caso = contiene almeno un .md che non sia il copione
    return sorted(d for d in Path(root).iterdir()
                  if d.is_dir() and any(f.name != sim.SCRIPT_FILENAME for f in d.glob("*.md")))


def run_case(case_dir, out_dir, max_turns, rebuild, skip_done):
    out_file = out_dir / f"{case_dir.name}.json"
    if skip_done and out_file.exists():
        previous = json.loads(out_file.read_text(encoding="utf-8"))
        if "error" not in previous:  #i casi falliti si ritentano
            return case_dir.name, previous, "skipped"
    t0 = time.time()
    try:
        result = sim.run(case_dir, max_turns=max_turns, rebuild_script=rebuild, verbose=False)
    except (Exception, SystemExit) as e:
        #sys.exit nel simulatore non deve fermare il batch
        result = {"case": str(case_dir), "error": f"{type(e).__name__}: {e}",
                  "traceback": traceback.format_exc()}
    result["elapsed_s"] = round(time.time() - t0, 1)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    out_file.write_text(text, encoding="utf-8")
    (case_dir / RESULT_FILENAME).write_text(text, encoding="utf-8")
    return case_dir.name, result, "error" if "error" in result else "done"


def main():
    p = argparse.ArgumentParser(description="run the simulation on every case folder")
    p.add_argument("--cases-root", required=True, help="folder containing one subfolder per case")
    p.add_argument("--out-dir", default="results", help="where per-case json and summary go")
    p.add_argument("--max-turns", type=int, default=sim.MAX_TURNS)
    p.add_argument("--workers", type=int, default=1, help="cases run in parallel")
    p.add_argument("--rebuild-script", action="store_true",
                   help="regenerate true_diagnosis.json, findings_registry.json and patient_script.md")
    p.add_argument("--no-skip", action="store_true", help="rerun cases that already have a result")
    p.add_argument("--only", nargs="*", help="case folder names to run (default: all)")
    for role in ("patient", "doctor", "data", "examiner", "script"):
        p.add_argument(f"--{role}", help=f"{role} model, e.g. openrouter:google/gemma-4-31b-it")
    a = p.parse_args()

    sim.set_models(patient=a.patient, doctor=a.doctor, data=a.data,
                   examiner=a.examiner, script=a.script)
    cases = find_cases(a.cases_root)
    if a.only:
        cases = [c for c in cases if c.name in set(a.only)]
    if not cases:
        sys.exit(f"no case folders found in {a.cases_root}")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(cases)} cases -> {out_dir}/ (workers={a.workers})")

    results = {}
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_case, c, out_dir, a.max_turns, a.rebuild_script, not a.no_skip)
                for c in cases]
        for f in as_completed(futs):
            name, res, status = f.result()
            results[name] = res
            tag = res.get("verdict", res.get("error", "?"))
            print(f"[{len(results)}/{len(cases)}] {name}: {status} | {tag}")

    rows = [{"case": n, "true_diagnosis": r.get("true_diagnosis"),
             "doctor_diagnosis": r.get("doctor_diagnosis"), "verdict": r.get("verdict"),
             "correct": r.get("correct"), "turns_used": r.get("turns_used"),
             "error": r.get("error")} for n, r in sorted(results.items())]
    ok = [r for r in rows if not r["error"]]
    summary = {"models": dict(zip(("patient", "doctor", "data", "examiner", "script"),
                                  (sim.PATIENT_MODEL, sim.DOCTOR_MODEL, sim.DATA_MODEL,
                                   sim.EXAMINER_MODEL, sim.SCRIPT_MODEL))),
               "n_cases": len(rows), "n_errors": len(rows) - len(ok),
               "accuracy": round(sum(r["correct"] for r in ok) / len(ok), 3) if ok else None,
               "cases": rows}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print(f"accuracy {summary['accuracy']} on {len(ok)} cases, {summary['n_errors']} errors "
          f"-> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
