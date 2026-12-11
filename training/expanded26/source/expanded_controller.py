"""Finite original26 runner with per-source supervised training routes.

Real pose datasets, tiny real-photo examples and rendered instructional
examples have separate statuses. Missing BAD data never becomes a fabricated
class. Existing models are neither overwritten nor silently relabelled.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import uuid

import overnight_controller as common
from overnight_utils import Budget, DeadlineReached, inside, object_sha, read_json, save_json, sha256_file, run_process, worker_environment


COMPLETED = {"TRAINED_NEW_CANDIDATE", "CACHED_CANDIDATE_REUSED"}


def recover_partial_fit_count(record, candidate):
    checkpoint = candidate / "worker_checkpoint.json"
    if checkpoint.is_file():
        try:
            state = read_json(checkpoint)
            if state.get("exercise") == record["exercise"]:
                record["fit_calls_this_run"] = int(state.get("actually_fitted_models", 0))
                record["fit_calls_started"] = int(state.get("fit_calls_started", 0))
                record["candidate_directory"] = str(candidate)
        except (OSError, ValueError, KeyError):
            pass


def attach_export(state, job_id, result):
    for row in state["exercises"]:
        for record in row["jobs"]:
            if record["job_id"] == job_id:
                record["tflite_export"] = result


def write_status(state, output, run_dir):
    rows = state["exercises"]
    fits = [j for r in rows for j in r["jobs"] if j.get("status") == "TRAINED_NEW_CANDIDATE"]
    done = [j for r in rows for j in r["jobs"] if j.get("status") in COMPLETED]
    state["counts"] = {
        "original_exercises": 26,
        "requested_remaining_exercises": 23,
        "previous_three_supervised_preserved": len(state.get("previous_three", [])),
        "new_fit_unique_exercises_this_run": len({j["exercise"] for j in fits}),
        "new_fit_real_dataset_exercises_this_run": len({j["exercise"] for j in fits if not j["tiny_source_experiment"]}),
        "new_fit_tiny_instructional_exercises_this_run": len({j["exercise"] for j in fits if j["tiny_source_experiment"]}),
        "candidate_fit_calls_this_run": sum(j.get("fit_calls_this_run", 0) for r in rows for j in r["jobs"]),
        "cached_candidate_jobs_reused": sum(j.get("status") == "CACHED_CANDIDATE_REUSED" for j in done),
        "exercises_with_no_reviewed_good_bad_source": sum(not r["planned_jobs"] and r["exercise"] not in state.get("previous_three_exercises", []) for r in rows),
        "jobs_blocked_or_failed": sum(j.get("status", "").startswith(("FAILED", "BLOCKED", "INCOMPLETE")) for r in rows for j in r["jobs"]),
        "original_models_replaced": 0,
        "independent_RGB_quality_accuracy_verified": 0,
    }
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    save_json(run_dir / "exercise26_status.json", state)
    save_json(output / "latest_run.json", {"run_dir": str(run_dir), "status": state["status"], "counts": state["counts"]})
    lines = ["원래26종 GOOD/BAD 확장 실행 결과", "상태: " + state["status"], "",
             "실제 녹화/관절 데이터와 사진·그림 몇 장으로 만든 설명용 모델은 별도입니다.",
             "사진1쌍 학습은 실제 fit이지만 일반적인 자세 판정 성능을 입증하지 않습니다.", ""]
    for row in rows:
        lines.append(f"{row['index']:02d}. {row['name_ko']}: {row['status_ko']}")
        for job in row["jobs"]:
            counts = job.get("quality_counts", {})
            lines.append(f"    {job['job_id']}: {job['status']} / GOOD {counts.get('GOOD', 0)} BAD {counts.get('BAD', 0)}")
            if job.get("model_path"):
                lines.append("    모델: " + job["model_path"])
    lines += ["", json.dumps(state["counts"], ensure_ascii=False, indent=2), "",
              "원본 사진·영상·관절 배열: 런타임 임시 공간에만 저장.",
              "GOOD-only 이상치를 BAD 정답으로 만들거나 임의 BAD 관절을 생성하지 않았습니다.",
              "자료가 없는 종목은 전체 학습 완료에 포함하지 않습니다."]
    (run_dir / "STATUS_KO.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def recipe_identity(job, package, registry):
    approvals = [a for a in registry["approvals"] if a["exercise"] == job["exercise"] and a["source_id"] in job["source_ids"]]
    files = {name: sha256_file(package / name) for name in (
        "overnight_train_worker.py", "expanded_sources.py", "overnight_features.py",
        "overnight_extract.py", "mped_features.py", "hsipu_native.py", "hsipu_prepare.py")}
    for name in job.get("descriptor_files", []):
        files[name] = sha256_file(package / name)
    if job.get("extract_script") == "head_extract.py":
        files["head_extract.py"] = sha256_file(package / "head_extract.py")
        files["head_features.py"] = sha256_file(package / "head_features.py")
    return object_sha({"job": job, "approvals": approvals, "code_and_descriptors": files,
                       "seed": 20261125, "schema": "expanded26_recipe_v1"})


def cached(directory, identity, job):
    try:
        recipe = read_json(directory / "cache_identity.json")
        result = read_json(directory / "training_result.json")
        meta = read_json(directory / "metadata.json")
        if recipe.get("identity") != identity or recipe.get("complete_source_collection") is not True:
            return None
        if result.get("status") != "TRAINED_NEW_CANDIDATE" or not result.get("roundtrip_verified"):
            return None
        if result.get("exercise") != job["exercise"] or meta.get("exercise") != job["exercise"]:
            return None
        if result.get("feature_schema") != job["feature_schema"] or meta.get("feature_schema") != job["feature_schema"]:
            return None
        if result.get("model_sha256") != meta.get("model_sha256") or sha256_file(directory / "model.joblib") != result["model_sha256"]:
            return None
        return result
    except (OSError, ValueError, KeyError):
        return None


def pdf_dependencies(deps, package, work, run_dir, budget):
    probe = run_process([sys.executable, "-c", "import fitz; print(fitz.__doc__[:100])"],
                        run_dir / "logs/pdf_probe.log", budget, env=worker_environment(deps, package, work), echo=False, stage_limit=45)
    if probe["returncode"] == 0:
        return deps
    target = work / "pdf_deps"
    target.mkdir(exist_ok=True)
    outcome = run_process([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
                           "--progress-bar", "off", "--only-binary=:all:", "--no-deps", "--target", str(target), "pymupdf>=1.24,<2"],
                          run_dir / "logs/pdf_install.log", budget, stage_limit=180)
    if outcome["returncode"] != 0:
        raise RuntimeError("PDF_SOURCE_DEPENDENCY_FAILED")
    return str(target) + os.pathsep + deps


def preserve_previous_three(package, output):
    descriptor = read_json(package / "previous_three.json")
    result = []
    for entry in descriptor["models"]:
        target = output / "previous_three" / entry["exercise"]
        for item in entry["files"]:
            source = package / "seed_previous_three" / entry["exercise"] / item["path"]
            if source.is_file() and sha256_file(source) == item["sha256"]:
                destination = target / item["path"]
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    shutil.copyfile(source, destination)
                elif sha256_file(destination) != item["sha256"]:
                    raise ValueError("Existing previous-candidate output differs; refusing overwrite")
            else:
                raise ValueError("Bundled previous candidate checksum failed")
        result.append({"exercise": entry["exercise"], "model_path": str(target / "model.joblib"),
                       "model_sha256": entry["model_sha256"], "fit_calls_this_run": 0,
                       "status": "PREVIOUS_SUPERVISED_CANDIDATE_PRESERVED"})
    return result


def invoke(command, log, budget, env, work, seconds=3600):
    outcome = run_process(command, log, budget, env=env, cwd=str(work), stage_limit=seconds)
    if outcome["returncode"] != 0:
        raise RuntimeError("Worker failed or reached budget; see " + str(log))


def run(args):
    package, work, output, mydrive = (Path(v).resolve() for v in (args.package, args.work_dir, args.output, args.mydrive))
    common.verify_own_package(package)
    catalog = read_json(package / "canonical26.json")
    plan = read_json(package / "training_plan26.json")
    registry = read_json(package / "reviewed_registry.json")
    if tuple(r["exercise"] for r in catalog["exercises"]) != common.CANONICAL or tuple(r["exercise"] for r in plan["exercises"]) != common.CANONICAL:
        raise ValueError("The catalog and training plan must contain exactly the original26")
    if not mydrive.is_dir() or inside(work, mydrive) or inside(work, output) or inside(output, work):
        raise ValueError("Mount MyDrive; use a separate temporary directory for raw data")
    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    budget = Budget(args.deadline_utc)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    run_dir = output / "runs" / stamp
    run_dir.mkdir(parents=True)
    state = {"schema": "expanded26_status_v1", "status": "RUNNING", "deadline_utc": args.deadline_utc,
             "independent_RGB_accuracy": None, "original_models_replaced": 0, "raw_saved_to_drive": False,
             "previous_three": [], "previous_three_exercises": [], "exercises": []}
    for item in plan["exercises"]:
        state["exercises"].append({"index": item["index"], "exercise": item["exercise"], "name_ko": item["name_ko"],
                                   "planned_jobs": item["jobs"], "jobs": [], "status_ko": "확인 대기",
                                   "data_gap": item.get("data_gap")})
    write_status(state, output, run_dir)
    try:
        print("원래26종 GOOD/BAD 확장 실행: 새 자료 학습과 소량 설명자료 실험을 별도 집계합니다.", flush=True)
        state["previous_three"] = preserve_previous_three(package, output)
        state["previous_three_exercises"] = [r["exercise"] for r in state["previous_three"]]
        references, previous = common.inspect_existing(catalog, mydrive, budget)
        state["previous_supervised_inventory"] = previous
        for row in state["exercises"]:
            row["baseline_inventory"] = references[row["exercise"]]
            if row["exercise"] in state["previous_three_exercises"]:
                row["status_ko"] = "앞서 학습한 GOOD/BAD 후보 보존"
            elif not row["planned_jobs"]:
                row["status_ko"] = "GOOD/BAD 자료 미확보 — 학습 완료로 집계하지 않음"
        write_status(state, output, run_dir)
        deps, tf_deps, media_sources = None, None, {}
        candidates_to_export = []
        for row in state["exercises"]:
            for job in row["planned_jobs"]:
                jid = job["job_id"]
                current = {"job_id": jid, "exercise": row["exercise"], "status": "QUEUED",
                           "tiny_source_experiment": job["tiny_source_experiment"], "media_domain": job["media_domain"]}
                row["jobs"].append(current)
                identity = recipe_identity(job, package, registry)
                candidate = output / "candidates" / row["exercise"] / jid / identity
                reuse = None
                for possible in sorted(candidate.parent.glob(identity + "*"), reverse=True):
                    reuse = cached(possible, identity, job)
                    if reuse:
                        candidate = possible
                        break
                if reuse:
                    current.update(status="CACHED_CANDIDATE_REUSED", quality_counts=reuse["clean_class_counts"],
                                   model_path=str(candidate / "model.joblib"), candidate_directory=str(candidate),
                                   model_sha256=reuse["model_sha256"], fit_calls_this_run=0)
                    row["status_ko"] = "동일 자료·설정의 GOOD/BAD 후보 재사용" + (" · 소량 설명자료 실험" if job["tiny_source_experiment"] else "")
                    candidates_to_export.append((job, candidate, None))
                    write_status(state, output, run_dir)
                    continue
                if candidate.exists() and any(candidate.iterdir()):
                    candidate = candidate.with_name(identity + "_retry_" + uuid.uuid4().hex[:8])
                candidate.mkdir(parents=True)
                erun = run_dir / jid
                erun.mkdir()
                try:
                    budget.check(45)
                    print(f"[{row['index']:02d}/26] {row['name_ko']} · {job['media_domain']}: 자료 준비 → GOOD/BAD 학습", flush=True)
                    if deps is None:
                        deps = common.prepare_dependencies(package, work, run_dir, budget, args.deps)
                    env = worker_environment(deps, package, work)
                    if job["kind"] in ("mped", "hsipu"):
                        prep = erun / "preparation.json"
                        invoke([sys.executable, "-u", str(package / "expanded_sources.py"), "--kind", job["kind"],
                                "--package", str(package), "--work-dir", str(work / "native" / jid), "--report", str(prep),
                                "--exercise", row["exercise"], "--deadline-utc", args.deadline_utc],
                               erun / "preparation.log", budget, env, work, 900)
                        features = read_json(prep)
                    else:
                        kind = job["kind"]
                        if kind not in media_sources:
                            selected = [r["exercise"] for r in state["exercises"] if any(j["kind"] == kind for j in r["planned_jobs"])]
                            if kind == "rf_images":
                                collection_report = run_dir / "rf_collection.json"
                                invoke([sys.executable, "-u", str(package / "overnight_sources.py"),
                                        "--snapshot", str(package / "rf_remaining_snapshot.json"),
                                        "--registry", str(package / "reviewed_registry.json"),
                                        "--raw-dir", str(work / "rf" / "raw_media"), "--report", str(collection_report),
                                        "--deadline-utc", args.deadline_utc, "--exercises", ",".join(selected)],
                                       run_dir / "logs/rf_collection.log", budget, worker_environment(None, package, work), work, 1800)
                                media_sources[kind] = work / "rf/downloaded_media.json"
                            else:
                                if kind == "photos":
                                    deps = pdf_dependencies(deps, package, work, run_dir, budget)
                                    env = worker_environment(deps, package, work)
                                prep = run_dir / (kind + "_collection.json")
                                invoke([sys.executable, "-u", str(package / "expanded_sources.py"), "--kind", kind,
                                        "--package", str(package), "--work-dir", str(work / kind), "--report", str(prep),
                                        "--exercises", ",".join(selected), "--deadline-utc", args.deadline_utc],
                                       run_dir / "logs" / (kind + "_collection.log"), budget, env, work, 600)
                                media_sources[kind] = Path(read_json(prep)["media_manifest_path"])
                        full = read_json(media_sources[kind])
                        selected_items = [v for v in full["items"] if v["exercise"] == row["exercise"] and v.get("source_id", full.get("source_id")) in job["source_ids"]]
                        filtered = work / "filtered" / (jid + ".json")
                        save_json(filtered, {"source_id": full.get("source_id"), "items": selected_items})
                        if not selected_items:
                            raise ValueError("No original media for this reviewed source/exercise")
                        pose = work / "pose_landmarker_full.task"
                        if not pose.is_file():
                            invoke([sys.executable, "-u", str(package / "overnight_sources.py"), "--pose-model", str(pose),
                                    "--deadline-utc", args.deadline_utc], run_dir / "logs/pose_asset.log", budget,
                                   worker_environment(None, package, work), work, 180)
                        invoke([sys.executable, "-u", str(package / job.get("extract_script", "overnight_extract.py")),
                                "--manifest", str(filtered), "--registry", str(package / "reviewed_registry.json"),
                                "--exercise", row["exercise"], "--pose-model", str(pose),
                                "--work-dir", str(work / "features" / jid), "--report-dir", str(erun),
                                "--deadline-utc", args.deadline_utc], erun / "extraction.log", budget, env, work, 1800)
                        report = read_json(erun / "extraction_report.json")
                        if report["status"] != "FEATURES_READY":
                            raise RuntimeError("Feature extraction incomplete")
                        features = {**report, "feature_manifest_path": report["temporary_manifest_path"],
                                    "feature_manifest_sha256": report["manifest_sha256"], "source_ids": job["source_ids"],
                                    "input_contract": job["input_contract"], "input_unit": "one RGB image pose; no video repetition timing"}
                    if features["feature_schema"] != job["feature_schema"]:
                        raise ValueError("Prepared feature schema differs from planned training schema")
                    training_job = {"schema": "overnight26_training_job_v1", "exercise": row["exercise"],
                                    "manifest_path": features["feature_manifest_path"], "manifest_sha256": features["feature_manifest_sha256"],
                                    "reviewed_registry_path": str(package / "reviewed_registry.json"),
                                    "reviewed_registry_sha256": sha256_file(package / "reviewed_registry.json"),
                                    "source_ids": job["source_ids"], "feature_schema": features["feature_schema"],
                                    "feature_dimension": features["feature_dimension"], "extractor_sha256": features["extractor_sha256"],
                                    "seed": 20261125, "max_candidates": 3, "allow_good_only": False,
                                    "tiny_source_experiment": job["tiny_source_experiment"],
                                    "source_quality_counts_before_extraction": features["source_quality_counts_before_extraction"],
                                    "input_contract": features["input_contract"], "input_unit": features["input_unit"],
                                    "test_previously_inspected": features.get("test_previously_inspected", False),
                                    "deadline_utc": args.deadline_utc}
                    job_path = erun / "training_job.json"
                    save_json(job_path, training_job)
                    invoke([sys.executable, "-u", str(package / "overnight_train_worker.py"), "--job-json", str(job_path),
                            "--output-dir", str(candidate), "--work-dir", str(work / "worker" / jid)],
                           erun / "training.log", budget, env, work, 1800)
                    result = read_json(candidate / "training_result.json")
                    if result.get("status") == "TRAINED_NEW_CANDIDATE":
                        meta = read_json(candidate / "metadata.json")
                        result.update(tiny_source_experiment=bool(meta.get("tiny_source_experiment")),
                                      demonstration_only=bool(meta.get("demonstration_only")),
                                      source_media_domains=meta.get("source_media_domains", []), production_ready=False)
                        save_json(candidate / "training_result.json", result)
                    current.update(status=result["status"], quality_counts=result.get("clean_class_counts", {}),
                                   fit_calls_this_run=result.get("actually_fitted_models", 0), candidate_directory=str(candidate))
                    if result["status"] == "TRAINED_NEW_CANDIDATE":
                        current.update(model_path=str(candidate / "model.joblib"), model_sha256=result["model_sha256"],
                                       candidate_status=result["candidate_status"])
                        # A complete feature scan is not necessarily a complete download.
                        complete_source = job["kind"] in ("mped", "hsipu") or all(v.get("status") in ("DOWNLOADED", "CACHE_REUSED") for v in selected_items)
                        save_json(candidate / "cache_identity.json", {"identity": identity, "complete_source_collection": complete_source})
                        for name in job["inference_files"]:
                            shutil.copyfile(package / name, candidate / name)
                        candidates_to_export.append((job, candidate, features["feature_manifest_path"]))
                        row["status_ko"] = "GOOD/BAD 후보 학습 완료" + (" · 사진/그림 소량 실험용" if job["tiny_source_experiment"] else " · 독립 자세 정확도 미검증")
                    else:
                        row["status_ko"] = "학습 미완료: " + result["status"]
                except DeadlineReached:
                    current["status"] = "INCOMPLETE_TIME_BUDGET"
                    recover_partial_fit_count(current, candidate)
                    raise
                except Exception as error:
                    current.update(status="FAILED_SOURCE_OR_TRAINING", reason=type(error).__name__ + ": " + str(error)[:900])
                    recover_partial_fit_count(current, candidate)
                    row["status_ko"] = "해당 자료/학습 오류 기록 · 다른 운동 계속"
                    print("  [미완료]", current["reason"], flush=True)
                write_status(state, output, run_dir)
        # Export only after all runnable exercises have received a training turn.
        if not args.no_tflite:
            for job, directory, manifest in candidates_to_export:
                budget.check(20)
                cached_export = common.verified_tflite_cache(directory, package)
                if cached_export:
                    attach_export(state, job["job_id"], cached_export)
                    write_status(state, output, run_dir)
                    continue
                try:
                    if deps is None:
                        deps = common.prepare_dependencies(package, work, run_dir, budget, args.deps)
                    if tf_deps is None:
                        tf_deps = common.prepare_tf(package, work, run_dir, budget, args.tf_deps)
                    command = [sys.executable, "-u", str(package / "overnight_export_tflite.py"),
                               "--candidate-dir", str(directory), "--output-dir", str(directory / "tflite"),
                               "--work-dir", str(work / "tflite" / (job["job_id"] + "_" + uuid.uuid4().hex[:8])),
                               "--sklearn-deps", deps, "--tf-deps", tf_deps,
                               "--timeout-seconds", str(min(900, max(30, int(budget.remaining()) - 10))), "--deadline-utc", args.deadline_utc]
                    if manifest and Path(manifest).is_file():
                        command += ["--feature-manifest", manifest, "--feature-manifest-sha256", sha256_file(manifest)]
                    invoke(command, run_dir / "logs" / (job["job_id"] + "_tflite.log"), budget,
                           worker_environment(None, package, work), work, 950)
                    result = read_json(directory / "tflite/export_result.json")
                    for row in state["exercises"]:
                        for record in row["jobs"]:
                            if record["job_id"] == job["job_id"]:
                                record["tflite_export"] = {"status": result["status"], "tflite_sha256": result.get("tflite_sha256")}
                except DeadlineReached:
                    raise
                except Exception as error:
                    failure = {"status": "TFLITE_EXPORT_FAILED_MODEL_PRESERVED", "error": str(error)[:900], "trained_model_preserved": True}
                    save_json(directory / "tflite_retry_needed.json", failure)
                    attach_export(state, job["job_id"], failure)
                write_status(state, output, run_dir)
        if not args.skip_discovery and budget.remaining() > 90:
            invoke([sys.executable, "-u", str(package / "overnight_discovery.py"),
                    "--catalog", str(package / "canonical26.json"), "--output", str(run_dir / "additional_source_search.json"),
                    "--deadline-utc", args.deadline_utc], run_dir / "logs/discovery.log", budget,
                   worker_environment(None, package, work), work, 600)
        state["status"] = "RUNNABLE_JOBS_FINISHED_DATA_GAPS_REMAIN"
    except (DeadlineReached, KeyboardInterrupt):
        state["status"] = "TIME_BUDGET_OR_USER_STOP_CHECKPOINTS_SAVED"
    except Exception as error:
        state.update(status="RUN_FAILED_PARTIAL_RESULTS_SAVED", error=type(error).__name__ + ": " + str(error)[:1200])
        print(state["error"], flush=True)
    write_status(state, output, run_dir)
    print("\n=== 원래26종 결과 ===", flush=True)
    print(json.dumps(state["counts"], ensure_ascii=False, indent=2), flush=True)
    print("결과:", run_dir / "STATUS_KO.txt", flush=True)
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--mydrive", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--deadline-utc", required=True)
    ap.add_argument("--hours", type=float, default=8)
    ap.add_argument("--deps")
    ap.add_argument("--tf-deps")
    ap.add_argument("--no-tflite", action="store_true")
    ap.add_argument("--skip-discovery", action="store_true")
    args = ap.parse_args()
    if not 0 < args.hours <= 8:
        ap.error("--hours must be in (0,8]")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    run(args)


if __name__ == "__main__":
    main()
