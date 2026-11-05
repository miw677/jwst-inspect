import copy
import hashlib
import json
import os
import re
import secrets

from datetime import datetime, timezone
from pathlib import Path

import yaml


class ExperimentManager:

    def __init__(self, config):

        self.config = config

        self.project_root = Path(
            self.config.get("project")["root"]
        )

        output_cfg = self.config.get("output", {})
        self.output_mode = output_cfg.get("mode", "dev")
        if self.output_mode not in {"dev", "prod"}:
            raise ValueError("output.mode must be dev or prod")
        default_root = "/data/groups/benchmark/runs" if self.output_mode == "dev" else "/data/shared/datasets"
        env_key = "FACTORY_DEV_OUTPUT_ROOT" if self.output_mode == "dev" else "FACTORY_PROD_OUTPUT_ROOT"
        self.output_root = Path(output_cfg.get("root") or os.environ.get(env_key, default_root))
        if not self.output_root.is_absolute():
            raise ValueError("Output root must be absolute and independent of project.root")
        self.output_root = self.output_root.resolve()
        self.release_name = output_cfg.get("release_name")
        if self.output_mode == "prod" and (
            not self.release_name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.release_name)
        ):
            raise ValueError("Production mode requires a simple output.release_name")

        self.experiment_name = self.config.get(
            "experiment_name",
            "experiment"
        )

        randomization_cfg = self.config.get(
            "randomization",
            {}
        )

        self.seed = randomization_cfg.get(
            "seed"
        )

        scene_cfg = self.config.get(
            "scene",
            {}
        )

        self.scene_path = (
            self.project_root
            /
            scene_cfg["usd"]
        ).resolve()

        # Freeze original YAML before runtime modifications
        self.config_data = copy.deepcopy(
            self.config.data
        )

        self.config_checksum = None
        self.scene_checksum = None

        self.experiment_id = None

        self.experiment_dir = None

        self.run_id = None
        self.run_dir = None
        self.dataset_dir = None

        self.run_created_utc = None


    @staticmethod
    def _sha256_file(path):

        sha256 = hashlib.sha256()

        with open(
            path,
            "rb"
        ) as f:

            while True:

                chunk = f.read(
                    1024 * 1024
                )

                if not chunk:
                    break

                sha256.update(
                    chunk
                )

        return sha256.hexdigest()


    @staticmethod
    def _sha256_json(data):

        canonical = json.dumps(
            data,
            sort_keys=True,
            separators=(",", ":")
        ).encode(
            "utf-8"
        )

        return hashlib.sha256(
            canonical
        ).hexdigest()


    def build_identity(self):

        print("\n========================================")
        print("Experiment Manager")
        print("========================================")

        if not self.scene_path.exists():

            raise FileNotFoundError(
                f"Scene does not exist:\n"
                f"{self.scene_path}"
            )

        self.config_checksum = (
            self._sha256_json(
                self.config_data
            )
        )

        self.scene_checksum = (
            self._sha256_file(
                self.scene_path
            )
        )

        identity_payload = {
            "experiment_name":
                self.experiment_name,

            "seed":
                self.seed,

            "config_checksum":
                self.config_checksum,

            "scene_checksum":
                self.scene_checksum,
        }

        identity_checksum = (
            self._sha256_json(
                identity_payload
            )
        )

        self.experiment_id = (
            f"{self.experiment_name}_"
            f"{identity_checksum[:12]}"
        )

        print(
            f"Experiment name : "
            f"{self.experiment_name}"
        )

        print(
            f"Seed            : "
            f"{self.seed}"
        )

        print(
            f"Config SHA256   : "
            f"{self.config_checksum}"
        )

        print(
            f"Scene SHA256    : "
            f"{self.scene_checksum}"
        )

        print(
            f"Experiment ID   : "
            f"{self.experiment_id}"
        )

        return self.experiment_id


    def prepare_experiment(self):

        if self.experiment_id is None:

            self.build_identity()

        if self.experiment_dir is not None:
            return self.experiment_dir
        if self.output_mode == "prod":
            self.experiment_dir = self.output_root / self.release_name
            # Never append to or replace an existing named release.
            self.experiment_dir.mkdir(parents=True, exist_ok=False)
        else:
            self.experiment_dir = self.output_root / "experiments" / self.experiment_id
            self.experiment_dir.mkdir(parents=True, exist_ok=True)

        return self.experiment_dir


    def create_run(self):

        if self.experiment_dir is None:

            self.prepare_experiment()

        now = datetime.now(
            timezone.utc
        )

        self.run_created_utc = (
            now.isoformat()
        )

        timestamp = now.strftime(
            "%Y%m%dT%H%M%SZ"
        )

        random_suffix = secrets.token_hex(
            3
        )

        # Optional resume: reuse a prior run_id so a retried attempt
        # writes into the same dataset dir. Off by default.
        resume_run_id = os.environ.get(
            "FACTORY_RESUME_RUN_ID"
        )

        self.run_id = (
            resume_run_id
            or
            f"run_{timestamp}_{random_suffix}"
        )

        self.run_dir = (
            self.experiment_dir
            /
            "runs"
            /
            self.run_id
        )

        self.dataset_dir = (
            self.run_dir
            /
            "dataset"
        )

        self.dataset_dir.mkdir(
            parents=True,
            exist_ok=bool(resume_run_id)
        )

        # Existing managers still read:
        # config["output"]["directory"]
        #
        # Point them to this run instead of rewriting
        # every manager.
        # Pathlib and os.path.join consumers accept an absolute run directory.
        self.config.data["output"]["directory"] = str(self.run_dir)

        print("\n========================================")
        print("Run Manager")
        print("========================================")

        print(
            f"Run ID:"
        )

        print(
            f"  {self.run_id}"
        )

        print(
            f"Run directory:"
        )

        print(
            f"  {self.run_dir}"
        )

        print(
            f"Dataset directory:"
        )

        print(
            f"  {self.dataset_dir}"
        )

        return self.run_id


    def build_experiment_manifest(self):

        if self.experiment_id is None:

            self.build_identity()

        return {
            "experiment_id":
                self.experiment_id,

            "experiment_name":
                self.experiment_name,

            "seed":
                self.seed,

            "scene": {
                "path":
                    str(
                        self.scene_path
                    ),

                "sha256":
                    self.scene_checksum,
            },

            "config": {
                "sha256":
                    self.config_checksum,

                "snapshot":
                    self.config_data,
            },
        }


    def save_experiment_manifest(self):

        if self.experiment_dir is None:

            self.prepare_experiment()

        manifest_path = (
            self.experiment_dir
            /
            "experiment_manifest.json"
        )

        with open(
            manifest_path,
            "w"
        ) as f:

            json.dump(
                self.build_experiment_manifest(),
                f,
                indent=4
            )

        print(
            "\n✓ Experiment manifest saved"
        )

        print(
            f"  {manifest_path}"
        )

        return manifest_path


    def save_config_snapshot(self):

        if self.experiment_dir is None:

            self.prepare_experiment()

        snapshot_path = (
            self.experiment_dir
            /
            "config_snapshot.yaml"
        )

        with open(
            snapshot_path,
            "w"
        ) as f:

            yaml.safe_dump(
                self.config_data,
                f,
                sort_keys=False
            )

        print(
            "✓ Configuration snapshot saved"
        )

        print(
            f"  {snapshot_path}"
        )

        return snapshot_path


    def build_run_manifest(self):

        if self.run_id is None:

            raise RuntimeError(
                "Run has not been created."
            )

        return {
            "experiment_id":
                self.experiment_id,

            "run_id":
                self.run_id,

            "seed":
                self.seed,

            "created_utc":
                self.run_created_utc,

            "experiment_directory":
                str(
                    self.experiment_dir
                ),

            "run_directory":
                str(
                    self.run_dir
                ),

            "dataset_directory":
                str(
                    self.dataset_dir
                ),

            "config_sha256":
                self.config_checksum,

            "scene_sha256":
                self.scene_checksum,
        }


    def save_run_manifest(self):

        if self.run_dir is None:

            raise RuntimeError(
                "Run has not been created."
            )

        manifest_path = (
            self.run_dir
            /
            "run_manifest.json"
        )

        with open(
            manifest_path,
            "w"
        ) as f:

            json.dump(
                self.build_run_manifest(),
                f,
                indent=4
            )

        print(
            "✓ Run manifest saved"
        )

        print(
            f"  {manifest_path}"
        )

        return manifest_path
