"""Original26 overnight coordinator: finite, resumable, source-aware training.

This is an eight-hour MAXIMUM, not an eight-hour busy loop. A finite reviewed
queue is processed once and the program ends when no useful approved work is
left. Search candidates never become quality labels merely from their titles.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import time
import uuid
import zipfile

from overnight_utils import (Budget, DeadlineReached, inside, object_sha, read_json,
                             run_process, safe_relative, save_json, sha256_file,
                             utc_now, worker_environment)

CANONICAL = (
    "treadmill_walk", "recumbent_cycling", "upright_cycling", "elliptical_training",
    "seated_chest_press", "pec_deck_fly", "high_fly", "machine_shoulder_press",
    "seated_cable_row", "machine_biceps_curl", "abdominal_crunch", "chin_up",
    "rotary_torso", "leg_extension", "leg_curl", "seated_leg_press", "cable_crossover",
    "smith_squat", "mega_max_lat_pulldown", "dip_station_dip", "power_leg_press",
    "power_rack_squat", "sit_up", "double_twist", "hyperextension", "flat_bench_press")
PRIORITY = ("dip_station_dip", "mega_max_lat_pulldown", "power_leg_press")
HELD_SHA256 = {
    "e8db877381c2da3dc2a7961a1a40b9439c1e50fc30f9b88006563adf3c84242c",
    "7f208eb173cc65995f13cf212f7bfa5b1ee5f103a369c2c28100c24c86a04d74"}
PROJECT = "Exercise26_GOOD_BAD_20261124"
RUNNER_VERSION = "overnight26_20261125_v1"


def verify_own_package(package):
    manifest = read_json(package / "package_manifest.json")
    for item in manifest["files"]:
        path = safe_relative(package, item["path"])
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
            raise ValueError("Package integrity check failed: " + item["path"])
    return manifest


def inspect_existing(catalog, mydrive, budget):
    """Read known paths and hashes only; never deserialize old pickle files."""
    found = {}
    hash_cache = {}
    for item in catalog["exercises"]:
        exercise = item["exercise"]
        rows = []
        for model in item.get("baseline_models", []):
            budget.check(2)
            result = {k: model.get(k) for k in ("model_id", "sha256", "mode", "input_schema", "role")}
            result.update(status="REFERENCE_NOT_CONFIRMED", trained_this_run=False,
                          loaded_this_run=False, independent_RGB_accuracy=None)
            if model["sha256"] in HELD_SHA256:
                result["status"] = "HELD_INVALID_EXERCISE_MAPPING"
                rows.append(result)
                continue
            for rel in model["mydrive_relative_paths"]:
                path = safe_relative(mydrive, rel)
                if path.is_file() and path.stat().st_size == model["bytes"]:
                    key = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
                    if key not in hash_cache:
                        hash_cache[key] = sha256_file(path)
                    if hash_cache[key] == model["sha256"]:
                        result.update(status="REFERENCE_HASH_VERIFIED", path=str(path))
                        break
            rows.append(result)
        found[exercise] = rows
    previous = []
    for model in catalog.get("previous_supervised_candidates", []):
        budget.check(2)
        record = {k: model.get(k) for k in ("exercise", "sha256", "input_schema", "scope", "model_id")}
        record.update(status="KNOWN_CANDIDATE_NOT_CONFIRMED", trained_this_run=False,
                      loaded_this_run=False, independent_RGB_accuracy=None)
        if model["sha256"] in HELD_SHA256:
            record["status"] = "HELD_INVALID_EXERCISE_MAPPING"
        elif "archive_relative_path" in model:
            path = safe_relative(mydrive, model["archive_relative_path"])
            if path.is_file():
                k = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
                if k not in hash_cache:
                    hash_cache[k] = sha256_file(path)
                if hash_cache[k] == model["archive_sha256"]:
                    with zipfile.ZipFile(path) as archive:
                        names = [n for n in archive.namelist() if n == model["member"]]
                        if len(names) == 1 and archive.getinfo(names[0]).file_size < 64 * 1024 * 1024:
                            if hashlib.sha256(archive.read(names[0])).hexdigest() == model["sha256"]:
                                record.update(status="PREVIOUS_CANDIDATE_HASH_VERIFIED", archive_path=str(path), member=names[0])
        else:
            path = safe_relative(mydrive, model["mydrive_relative_path"])
            if path.is_file() and sha256_file(path) == model["sha256"]:
                record.update(status="PREVIOUS_CANDIDATE_HASH_VERIFIED", path=str(path))
        previous.append(record)
    return found, previous


def prepare_dependencies(package, work, run_dir, budget, supplied=None):
    probe = ("import json,sys,numpy,scipy,sklearn,joblib,mediapipe,cv2,PIL; "
             "assert sklearn.__version__=='1.6.1'; assert mediapipe.__version__=='0.10.32'; "
             "assert int(numpy.__version__.split('.')[0])==2; "
             "print(json.dumps({'python':sys.version,'numpy':numpy.__version__,'scipy':scipy.__version__,"
             "'sklearn':sklearn.__version__,'mediapipe':mediapipe.__version__,'cv2':cv2.__version__,'pillow':PIL.__version__}))")
    candidates = [str(supplied)] if supplied else []
    candidates += [str(p) for p in sorted(work.glob("deps*"), key=lambda p: p.stat().st_mtime, reverse=True) if p.is_dir()]
    for pattern in ("rf_bench_squat_*/deps", "exercise26_overnight_*/deps*"):
        candidates += [str(p) for p in sorted(work.parent.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)[:3]]
    for index, candidate in enumerate(dict.fromkeys(candidates)):
        if not all(Path(p).is_dir() for p in candidate.split(os.pathsep)):
            continue
        outcome = run_process([sys.executable, "-u", "-c", probe], run_dir / "logs" / f"deps_probe_{index}.log", budget,
                              env=worker_environment(candidate, package, work), cwd=str(work), stage_limit=90, echo=False)
        if outcome["returncode"] == 0:
            print("[환경] 확인된 임시 학습 패키지를 재사용합니다.", flush=True)
            return candidate
    deps = work / ("deps_" + uuid.uuid4().hex[:8])
    deps.mkdir()
    print("[환경] Python 3.12/3.13용 MediaPipe Tasks·학습 패키지를 임시 공간에 설치합니다.", flush=True)
    outcome = run_process([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
                           "--progress-bar", "off", "--only-binary=:all:", "--target", str(deps),
                           "numpy>=2,<3", "scipy>=1.14,<2", "scikit-learn==1.6.1", "joblib>=1.3,<2",
                           "mediapipe==0.10.32", "pillow>=11,<14"],
                          run_dir / "logs" / "dependencies_install.log", budget, cwd=str(work), stage_limit=1200)
    if outcome["returncode"] != 0:
        raise RuntimeError("DEPENDENCY_INSTALL_FAILED: dependencies_install.log에 실제 오류가 저장됐습니다")
    outcome = run_process([sys.executable, "-u", "-c", probe], run_dir / "logs" / "dependencies_verified.log", budget,
                          env=worker_environment(deps, package, work), cwd=str(work), stage_limit=90)
    if outcome["returncode"] != 0:
        raise RuntimeError("DEPENDENCY_IMPORT_FAILED: 새 프로세스 점검을 통과하지 못했습니다")
    return str(deps)


def prepare_tf(package, work, run_dir, budget, supplied=None):
    probe = "import tensorflow as tf; assert tf.__version__.startswith('2.20.'); print(tf.__version__)"
    candidates = [supplied] + [str(p) for p in sorted(work.glob("tf_deps*"), key=lambda p: p.stat().st_mtime, reverse=True) if p.is_dir()]
    for candidate in candidates:
        if not candidate or not Path(candidate).is_dir():
            continue
        outcome = run_process([sys.executable, "-c", probe], run_dir / "logs" / "tf_probe.log", budget,
                              env=worker_environment(candidate, package, work), cwd=str(work), stage_limit=90, echo=False)
        if outcome["returncode"] == 0:
            return str(candidate)
    if budget.remaining() < 600:
        raise DeadlineReached("Too little budget left to prepare optional TFLite export")
    target = work / ("tf_deps_" + uuid.uuid4().hex[:8])
    outcome = run_process([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
                           "--progress-bar", "off", "--only-binary=:all:", "--target", str(target), "tensorflow-cpu==2.20.0"],
                          run_dir / "logs" / "tensorflow_install.log", budget, cwd=str(work), stage_limit=1200)
    if outcome["returncode"] != 0:
        raise RuntimeError("TFLITE_DEPENDENCIES_NOT_READY")
    return str(target)


def cache_identity(exercise, package, registry, snapshot):
    approvals = [a for a in registry["approvals"] if a["exercise"] == exercise]
    items = [r for r in snapshot["items"] if r["exercise"] == exercise]
    # File system paths, current wall clock, run IDs and timeouts do not change
    # which source data/labels/recipe have already been completed.
    return object_sha({"exercise": exercise, "reviewed_approvals": approvals,
                       "source_media": items, "seed": 20261125, "max_candidates": 3,
                       "worker": sha256_file(package / "overnight_train_worker.py"),
                       "feature_module": sha256_file(package / "overnight_features.py"),
                       "extractor": sha256_file(package / "overnight_extract.py"),
                       "pose_model": "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"})


def validate_downloaded_manifest(manifest, snapshot):
    if manifest.get("source_id") != snapshot["source_id"]:
        raise ValueError("Downloaded source identity differs from reviewed snapshot")
    expected = {(r["exercise"], r["original_id"]): r for r in snapshot["items"]}
    seen = set()
    for row in manifest["items"]:
        if row.get("status") not in ("DOWNLOADED", "CACHE_REUSED"):
            continue
        key = (row.get("exercise"), row.get("original_id"))
        if key not in expected or key in seen:
            raise ValueError("Downloaded manifest has an unreviewed or repeated original")
        seen.add(key)
        source = expected[key]
        for field in ("source_group", "source_label", "classes", "annotation_count", "bbox_xyxy_normalized", "media_sha256"):
            if row.get(field) != source.get(field):
                raise ValueError("Downloaded manifest source annotation differs from pinned snapshot: " + field)


def read_cached_candidate(output, exercise, identity):
    directory = output / "candidates" / exercise
    if not directory.is_dir():
        return None
    for candidate in sorted(directory.glob(identity + "*"), reverse=True):
        try:
            cache_record = read_json(candidate / "cache_identity.json")
            result = read_json(candidate / "training_result.json")
            if (cache_record.get("identity") != identity or result.get("status") != "TRAINED_NEW_CANDIDATE"
                    or cache_record.get("complete_source_collection") is False):
                continue
            model = candidate / "model.joblib"
            if not model.is_file() or sha256_file(model) != result.get("model_sha256") or result["model_sha256"] in HELD_SHA256:
                continue
            metadata = read_json(candidate / "metadata.json")
            if metadata.get("model_sha256") != result["model_sha256"] or not result.get("roundtrip_verified"):
                continue
            if any(obj.get("exercise") != exercise or obj.get("feature_schema") != "overnight26_pose12_xy24_aspect_v1"
                   or obj.get("feature_size") != 24 for obj in (result, metadata)):
                continue
            return {"status": "CACHED_CANDIDATE_REUSED", "exercise": exercise,
                    "candidate_directory": str(candidate), "resolved_model_path": str(model),
                    "model_sha256": result["model_sha256"], "actually_fitted_models_this_run": 0,
                    "historical_training_result": result, "independent_RGB_accuracy": None}
        except (OSError, ValueError, KeyError):
            continue
    return None


def verified_tflite_cache(directory, package):
    try:
        report = read_json(directory / "tflite" / "export_result.json")
        meta = read_json(directory / "metadata.json")
        code = {name: sha256_file(package / name) for name in
                ("overnight_export_tflite.py", "overnight_tflite_backend.py", "raw_split_folding.py")}
        model = directory / "tflite" / "model.tflite"
        contract = read_json(directory / "tflite" / "contract.json")
        if (report.get("status") in ("TFLITE_CONVERSION_VERIFIED", "TFLITE_CACHED_REUSED")
                and report.get("source_model_sha256") == meta.get("model_sha256")
                and report.get("export_code_sha256") == code and model.is_file()
                and sha256_file(model) == report.get("tflite_sha256")
                and contract.get("source_feature_extractor_sha256") == meta.get("extractor_sha256")):
            return {"status": "TFLITE_CACHED_REUSED", "model_path": str(model),
                    "tflite_sha256": report["tflite_sha256"], "converted_this_run": False}
    except (OSError, ValueError, KeyError):
        pass
    return None


def summarize(state, output, run_dir):
    rows = state["exercises"]
    state["counts"] = {
        "canonical_exercises": 26,
        "baseline_good_only_exercises_confirmed": sum(any(m["status"] == "REFERENCE_HASH_VERIFIED" and m.get("role") == "posture_good_only" for m in r["baseline_models"]) for r in rows),
        "auxiliary_only_exercises_confirmed": sum(any(m["status"] == "REFERENCE_HASH_VERIFIED" and m.get("role") == "auxiliary_reference" for m in r["baseline_models"]) for r in rows),
        "previous_supervised_candidate_files_confirmed": sum(r["status"] == "PREVIOUS_CANDIDATE_HASH_VERIFIED" for r in state["previous_supervised_candidates"]),
        "newly_fitted_exercises_this_run": sum(r.get("new_training", {}).get("status") == "TRAINED_NEW_CANDIDATE" for r in rows),
        "actually_fitted_candidate_configurations_this_run": sum(int(r.get("new_training", {}).get("actually_fitted_models_this_run", 0)) for r in rows),
        "cached_new_candidates_reused": sum(r.get("new_training", {}).get("status") == "CACHED_CANDIDATE_REUSED" for r in rows),
        "candidate_jobs_failed_or_incomplete": sum(r.get("new_training", {}).get("status") in ("FAILED", "TRAINING_INCOMPLETE", "EXTRACTION_INCOMPLETE") for r in rows),
        "candidate_jobs_blocked_for_insufficient_data": sum(r.get("new_training", {}).get("status", "").startswith("BLOCKED_") for r in rows),
        "exercises_without_new_reviewed_training_source": sum(r["source_status"] == "NO_NEW_REVIEWED_TRAINING_SOURCE" for r in rows),
        "independent_RGB_quality_accuracy_verified_this_run": 0,
        "original_models_replaced": 0,
    }
    state["updated_utc"] = utc_now()
    save_json(run_dir / "exercise26_status.json", state)
    save_json(output / "latest_run.json", {"run_dir": str(run_dir), "status": state["status"],
                                            "counts": state["counts"], "updated_utc": state["updated_utc"]})
    lines = ["원래26종 야간 실행 결과", "상태: " + state["status"], "", "기존 모델 확인과 이번 신규 학습은 별도 집계입니다."]
    for row in rows:
        training = row.get("new_training", {})
        lines.append(f"{row['index']:02d}. {row['name_ko']}: {row['status_ko']}")
        if training.get("resolved_model_path"):
            lines.append("    모델: " + training["resolved_model_path"])
    lines += ["", json.dumps(state["counts"], ensure_ascii=False, indent=2), "",
              "GOOD-only 참조모델의 이상치는 검증된 BAD 정답이 아닙니다.",
              "새 GOOD/BAD 후보도 제공자 라벨을 학습한 실험 결과입니다. 사람 독립 자세 정확도는 미검증입니다.",
              "원본 사진·영상·특징 배열은 런타임 임시 폴더에만 있습니다."]
    (run_dir / "STATUS_KO.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    package = Path(args.package).resolve()
    verify_own_package(package)
    catalog = read_json(package / "canonical26.json")
    if tuple(e["exercise"] for e in catalog["exercises"]) != CANONICAL:
        raise ValueError("This run must contain exactly the original26 in their original order")
    registry_path = package / "reviewed_registry.json"
    registry = read_json(registry_path)
    snapshot_path = package / "rf_public_training_snapshot.json"
    snapshot = read_json(snapshot_path)
    mydrive = Path(args.mydrive).resolve()
    if not mydrive.is_dir():
        raise ValueError("MyDrive is not mounted; mount Drive once in the entry cell")
    output = Path(args.output).resolve()
    work = Path(args.work_dir).resolve()
    if inside(work, mydrive) or inside(work, output) or inside(output, work):
        raise ValueError("Raw temporary work must be outside MyDrive and outside the output directory")
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    budget = Budget(args.deadline_utc)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    run_dir = output / "runs" / run_id
    run_dir.mkdir(parents=True)
    state = {"schema": "overnight26_status_v1", "runner_version": RUNNER_VERSION, "run_id": run_id,
             "started_utc": utc_now(), "deadline_utc": args.deadline_utc, "status": "RUNNING",
             "max_budget_hours": args.hours, "run_dir": str(run_dir), "temporary_work_dir": str(work),
             "raw_data_saved_to_drive": False, "legacy_pickle_files_loaded": 0,
             "original_models_replaced": 0, "independent_RGB_accuracy": None,
             "previous_supervised_candidates": [], "exercises": []}
    approvals_by_exercise = {key: [a for a in registry["approvals"] if a["exercise"] == key and a.get("approval") == "APPROVED"] for key in CANONICAL}
    for entry in catalog["exercises"]:
        state["exercises"].append({"index": entry["index"], "exercise": entry["exercise"], "name_ko": entry["name_ko"],
                                   "baseline_models": [], "source_status": "REVIEWED_SOURCE_READY" if approvals_by_exercise[entry["exercise"]] else "NO_NEW_REVIEWED_TRAINING_SOURCE",
                                   "status_ko": "확인 대기", "new_training": {}, "independent_RGB_accuracy": None})
    rows = {r["exercise"]: r for r in state["exercises"]}
    summarize(state, output, run_dir)
    print("원래 26종 · 최대 8시간 · 원본은 임시 공간 / 모델·코드·보고서는 Drive", flush=True)
    print("결과 폴더:", run_dir, flush=True)
    try:
        references, previous = inspect_existing(catalog, mydrive, budget)
        state["previous_supervised_candidates"] = previous
        for exercise, row in rows.items():
            row["baseline_models"] = references[exercise]
            row["previous_supervised_candidates"] = [m for m in previous if m["exercise"] == exercise]
            baseline_found = any(m["status"] == "REFERENCE_HASH_VERIFIED" for m in references[exercise])
            row["status_ko"] = ("기존 보행 보조 모델 보존" if exercise == "treadmill_walk" else "기존 GOOD 기준 모델 보존") if baseline_found else "기존 모델 경로 확인 필요"
            if not approvals_by_exercise[exercise]:
                row["status_ko"] += " · 새 품질라벨 자료 미확보"
            if any(m["status"] == "PREVIOUS_CANDIDATE_HASH_VERIFIED" for m in row["previous_supervised_candidates"]):
                row["status_ko"] = "기존 GOOD/BAD 실험 후보 확인 · 새 자료 추가 대기"
        summarize(state, output, run_dir)
        queue = []
        identities = {}
        candidate_dirs = []
        for exercise in list(PRIORITY) + [x for x in CANONICAL if x not in PRIORITY]:
            if not approvals_by_exercise[exercise]:
                continue
            identity = cache_identity(exercise, package, registry, snapshot)
            identities[exercise] = identity
            cached = read_cached_candidate(output, exercise, identity)
            if cached:
                rows[exercise]["new_training"] = cached
                rows[exercise]["status_ko"] = "같은 자료·설정의 완료 GOOD/BAD 후보 재사용"
                candidate_dirs.append((exercise, Path(cached["candidate_directory"]), None, None))
            else:
                queue.append(exercise)
        summarize(state, output, run_dir)
        deps = None
        if queue:
            deps = prepare_dependencies(package, work, run_dir, budget, args.deps)
            env = worker_environment(deps, package, work)
            pose_model = work / "pose_landmarker_full.task"
            outcome = run_process([sys.executable, "-u", package / "overnight_sources.py", "--pose-model", pose_model,
                                   "--deadline-utc", args.deadline_utc], run_dir / "logs" / "pose_asset.log", budget,
                                  env=worker_environment(None, package, work), cwd=str(work), stage_limit=180)
            if outcome["returncode"] != 0:
                raise RuntimeError("POSE_ASSET_NOT_READY")
            download_manifest = work / "downloaded_media.json"
            if args.download_manifest:
                candidate = read_json(args.download_manifest)
                if candidate.get("snapshot_sha256") != sha256_file(snapshot_path):
                    raise ValueError("Local downloaded manifest does not match this pinned snapshot")
                save_json(download_manifest, candidate)
            else:
                outcome = run_process([sys.executable, "-u", package / "overnight_sources.py", "--snapshot", snapshot_path,
                                       "--registry", registry_path, "--raw-dir", work / "raw_media",
                                       "--report", run_dir / "collection_report.json", "--deadline-utc", args.deadline_utc,
                                       "--exercises", ",".join(queue)], run_dir / "logs" / "collection.log", budget,
                                      env=worker_environment(None, package, work), cwd=str(work), stage_limit=5400)
                if outcome["returncode"] != 0 and not download_manifest.is_file():
                    raise RuntimeError("SOURCE_COLLECTION_NOT_COMPLETED")
            validate_downloaded_manifest(read_json(download_manifest), snapshot)
            for exercise in queue:
                row = rows[exercise]
                try:
                    budget.check(60)
                    print(f"[{row['index']:02d}/26] {row['name_ko']}: 원형 GOOD/BAD 자료 → 관절 추출 → 학습", flush=True)
                    erun = run_dir / exercise
                    erun.mkdir()
                    source_rows = read_json(download_manifest)["items"]
                    expected_ids = {r["original_id"] for r in snapshot["items"] if r["exercise"] == exercise}
                    available_ids = {r["original_id"] for r in source_rows if r.get("exercise") == exercise
                                     and r.get("status") in ("DOWNLOADED", "CACHE_REUSED")}
                    collection_complete = expected_ids.issubset(available_ids)
                    row["source_collection"] = {"expected_originals": len(expected_ids),
                                                 "available_originals": len(expected_ids & available_ids),
                                                 "complete_source_collection": collection_complete}
                    feature_work = work / "features" / exercise
                    outcome = run_process([sys.executable, "-u", package / "overnight_extract.py", "--manifest", download_manifest,
                                           "--registry", registry_path, "--exercise", exercise, "--pose-model", pose_model,
                                           "--work-dir", feature_work, "--report-dir", erun,
                                           "--deadline-utc", args.deadline_utc], erun / "extraction.log", budget,
                                          env=env, cwd=str(work), stage_limit=5400)
                    if outcome["returncode"] != 0:
                        row.update(status_ko="관절 추출 보류 · 해당 운동 로그에 이유 저장")
                        row["new_training"] = {"status": "EXTRACTION_INCOMPLETE", "actually_fitted_models_this_run": 0,
                                               "process": outcome}
                        summarize(state, output, run_dir)
                        continue
                    extracted = read_json(erun / "extraction_report.json")
                    job = {"schema": "overnight26_training_job_v1", "exercise": exercise,
                           "manifest_path": extracted["temporary_manifest_path"], "manifest_sha256": extracted["manifest_sha256"],
                           "reviewed_registry_path": str(registry_path), "reviewed_registry_sha256": sha256_file(registry_path),
                           "source_ids": sorted({a["source_id"] for a in approvals_by_exercise[exercise]}),
                           "feature_schema": extracted["feature_schema"], "feature_dimension": extracted["feature_dimension"],
                           "extractor_sha256": extracted["extractor_sha256"], "allow_good_only": False,
                           "seed": 20261125, "max_candidates": 3, "deadline_utc": args.deadline_utc,
                           "max_seconds": min(7200, max(1, int(budget.remaining() - 10))),
                           "source_quality_counts_before_extraction": extracted["source_quality_counts_before_extraction"],
                           "input_contract": extracted["extraction_contract"], "input_unit": "one RGB source pose frame"}
                    job_path = work / (exercise + "_job.json")
                    save_json(job_path, job)
                    identity = identities[exercise]
                    directory = output / "candidates" / exercise / identity
                    if directory.exists() and any(directory.iterdir()):
                        directory = directory.with_name(identity + "_attempt_" + uuid.uuid4().hex[:8])
                    outcome = run_process([sys.executable, "-u", package / "overnight_train_worker.py", "--job-json", job_path,
                                           "--output-dir", directory, "--work-dir", work / "fit_work" / exercise],
                                          erun / "training.log", budget, env=env, cwd=str(work), stage_limit=7200)
                    if (directory / "training_result.json").is_file():
                        trained = read_json(directory / "training_result.json")
                        count = int(trained.get("actually_fitted_models", 0))
                        trained["actually_fitted_models_this_run"] = count
                        row["new_training"] = trained
                        if trained.get("status") == "TRAINED_NEW_CANDIDATE":
                            model = directory / "model.joblib"
                            if sha256_file(model) != trained["model_sha256"]:
                                raise ValueError("SAVED_NEW_MODEL_SHA_MISMATCH")
                            save_json(directory / "cache_identity.json", {"identity": identity, "exercise": exercise,
                                                                          "completed_run": run_id, "completed_utc": utc_now(),
                                                                          "complete_source_collection": collection_complete})
                            save_json(directory / "source_completeness.json", row["source_collection"])
                            shutil.copyfile(package / "overnight_features.py", directory / "overnight_features.py")
                            shutil.copyfile(package / "overnight_extract.py", directory / "overnight_extract.py")
                            save_json(directory / "extraction_contract.json", extracted["extraction_contract"])
                            row["new_training"].update(resolved_model_path=str(model), candidate_directory=str(directory))
                            row["status_ko"] = "새 GOOD/BAD 실험 후보 학습·저장 완료"
                            candidate_dirs.append((exercise, directory, extracted["temporary_manifest_path"], extracted["manifest_sha256"]))
                        else:
                            row["status_ko"] = "학습 보류 · " + trained.get("status", "UNKNOWN")
                    else:
                        checkpoint = read_json(directory / "worker_checkpoint.json") if (directory / "worker_checkpoint.json").is_file() else {}
                        row["new_training"] = {"status": "TRAINING_INCOMPLETE", "process": outcome,
                                               "actually_fitted_models_this_run": int(checkpoint.get("actually_fitted_models", 0)),
                                               "partial_candidate_directory": str(directory)}
                        row["status_ko"] = "학습 중단 · 완료한 부분과 로그 보존"
                except DeadlineReached:
                    row["status_ko"] = "시간 예산 종료 · 다음 실행에 이어서 처리"
                    row["new_training"] = {"status": "DEFERRED_TIME_BUDGET", "actually_fitted_models_this_run": 0}
                    summarize(state, output, run_dir)
                    break
                except Exception as exc:
                    row["status_ko"] = "처리 오류 · 다음 운동 계속"
                    row["new_training"] = {"status": "FAILED", "error_type": type(exc).__name__,
                                           "message": str(exc)[:600], "actually_fitted_models_this_run": 0}
                summarize(state, output, run_dir)
        # Additional source searches produce a finite unreviewed catalog only.
        if not args.skip_discovery and budget.remaining() > 30:
            print("[자료 탐색] 원래 26종의 추가 공개자료 후보를 제한된 요청 안에서 확인합니다.", flush=True)
            outcome = run_process([sys.executable, "-u", package / "overnight_discovery.py", "--catalog", package / "canonical26.json",
                                   "--output", run_dir / "new_source_candidates.json", "--deadline-utc", args.deadline_utc,
                                   "--max-requests", "60"], run_dir / "logs" / "source_discovery.log", budget,
                                  env=worker_environment(None, package, work), cwd=str(work), stage_limit=650)
            state["source_discovery"] = {"process": outcome, "unreviewed_results_auto_trained": False}
        if not args.no_tflite and candidate_dirs and budget.remaining() > 180:
            try:
                pending_exports = []
                for entry in candidate_dirs:
                    exercise, directory, _, _ = entry
                    cached_export = verified_tflite_cache(directory, package)
                    if cached_export:
                        rows[exercise]["tflite_export"] = cached_export
                    else:
                        pending_exports.append(entry)
                if pending_exports:
                    print("[앱 모델] 새 후보를 TFLite로 변환하고 수치가 일치하는지 확인합니다.", flush=True)
                    tf_deps = prepare_tf(package, work, run_dir, budget, args.tf_deps)
                    if deps is None:
                        deps = prepare_dependencies(package, work, run_dir, budget, args.deps)
                for exercise, directory, manifest_path, manifest_sha in pending_exports:
                    budget.check(90)
                    export_command = [sys.executable, "-u", package / "overnight_export_tflite.py",
                                           "--candidate-dir", directory, "--output-dir", directory / "tflite",
                                           "--work-dir", work / "tflite" / (exercise + "_" + uuid.uuid4().hex[:8]), "--sklearn-deps", deps.split(os.pathsep)[0],
                                           "--tf-deps", tf_deps, "--deadline-utc", args.deadline_utc,
                                           "--timeout-seconds", str(min(1200, int(budget.remaining() - 5)))]
                    if manifest_path:
                        export_command += ["--feature-manifest", manifest_path, "--feature-manifest-sha256", manifest_sha]
                    outcome = run_process(export_command,
                                          run_dir / exercise / "tflite_export.log", budget,
                                          env=worker_environment(None, package, work), cwd=str(work), stage_limit=1200)
                    export_report = read_json(directory / "tflite" / "export_result.json") if (directory / "tflite" / "export_result.json").is_file() else {}
                    rows[exercise]["tflite_export"] = {"process": outcome, "directory": str(directory / "tflite"),
                                                      "result": export_report,
                                                      "training_result_preserved": True}
                    summarize(state, output, run_dir)
            except Exception as exc:
                state["tflite_export_status"] = {"status": "EXPORT_DEFERRED_TRAINING_PRESERVED", "error_type": type(exc).__name__}
        state["status"] = "REVIEWED_QUEUE_FINISHED_MORE_SOURCES_REQUIRED"
        if any(r.get("new_training", {}).get("status") in ("FAILED", "TRAINING_INCOMPLETE", "EXTRACTION_INCOMPLETE") for r in rows.values()):
            state["status"] = "FINISHED_WITH_FAILED_OR_INCOMPLETE_JOBS"
        if budget.remaining() <= 5 or any(r.get("new_training", {}).get("status") == "DEFERRED_TIME_BUDGET" for r in rows.values()):
            state["status"] = "TIME_BUDGET_FINISHED_PROGRESS_SAVED"
    except DeadlineReached:
        state["status"] = "TIME_BUDGET_FINISHED_PROGRESS_SAVED"
    except KeyboardInterrupt:
        state["status"] = "USER_INTERRUPTED_PROGRESS_SAVED"
    except Exception as exc:
        state.update(status="RUN_INTERRUPTED_REPORT_SAVED", error_type=type(exc).__name__, error_message=str(exc)[:1000])
    finally:
        for row in state["exercises"]:
            if row["source_status"] == "REVIEWED_SOURCE_READY" and not row["new_training"]:
                row["new_training"] = {"status": "NOT_PROCESSED_THIS_RUN", "actually_fitted_models_this_run": 0}
                row["status_ko"] += " · 신규 학습 미실행"
        state["finished_utc"] = utc_now()
        state["remaining_budget_seconds"] = round(budget.remaining(), 2)
        summarize(state, output, run_dir)
    for row in state["exercises"]:
        print(f"{row['index']:02d}. {row['name_ko']}: {row['status_ko']}", flush=True)
    print("\n=== 이번 실행 집계 ===", flush=True)
    print(json.dumps(state["counts"], ensure_ascii=False, indent=2), flush=True)
    print("상태:", state["status"], flush=True)
    print("보고서:", run_dir / "STATUS_KO.txt", flush=True)
    print("준비된 작업을 모두 처리하면 8시간 전이라도 종료합니다. 같은 셀을 다시 실행하면 완료 후보를 재사용합니다.", flush=True)
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--mydrive", default="/content/drive/MyDrive")
    parser.add_argument("--output", default="/content/drive/MyDrive/Exercise26_GOOD_BAD_20261124/Overnight26")
    parser.add_argument("--work-dir", default="/content/exercise26_overnight_work")
    parser.add_argument("--hours", type=float, default=8.0)
    parser.add_argument("--deadline-utc")
    parser.add_argument("--deps")
    parser.add_argument("--tf-deps")
    parser.add_argument("--download-manifest")
    parser.add_argument("--skip-discovery", action="store_true")
    parser.add_argument("--no-tflite", action="store_true")
    args = parser.parse_args()
    if not 0 < args.hours <= 8:
        parser.error("hours must be positive and no greater than 8")
    if not args.deadline_utc:
        args.deadline_utc = (datetime.now(timezone.utc) + timedelta(hours=args.hours)).isoformat()
    def cancelled(signum, frame):
        raise KeyboardInterrupt("Controller cancellation requested")
    signal.signal(signal.SIGTERM, cancelled)
    run(args)


if __name__ == "__main__":
    main()
