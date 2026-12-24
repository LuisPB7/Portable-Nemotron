"""Simulate the two SLURM hops without a GPU, network or job submission."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class LaunchTest(unittest.TestCase):
    def test_teacher_survives_cpu_submission(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "evaluation").mkdir()
            shutil.copy(repo / "evaluation/g08.sh", root / "evaluation")
            conda = root / "anaconda3/etc/profile.d/conda.sh"
            conda.parent.mkdir(parents=True)
            conda.write_text('conda() { [[ "$1" == activate && "$2" == myenv ]]; }\n')
            for name in ("python3", ".venv-g08/bin/python", ".venv-g08-denseon/bin/python",
                         "srun", "sbatch"):
                binary = root / name
                binary.parent.mkdir(parents=True, exist_ok=True)
                binary.write_text('#!/bin/bash\necho "$0 $*" >> "$HOME/log"\necho 456\n')
                binary.chmod(0o755)
            env = dict(os.environ, HOME=work, PATH=work + ":" + os.environ["PATH"],
                       SLURM_SUBMIT_DIR=work, SLURM_JOB_ID="123")
            for script, teacher, prefix, venv in (
                ("evaluate.slurm", "Nemotron", "portable", ".venv-g08"),
                ("evaluate_denseon.slurm", "DenseOn", "denseon", ".venv-g08-denseon"),
            ):
                log = root / "log"
                log.write_text("")
                flags = ["--collections", "scifact", "--repeats", "3"]
                subprocess.run(["bash", repo / script, *flags], check=True, capture_output=True,
                               env=dict(env, SLURM_CPUS_PER_TASK="8"))
                submission = log.read_text().splitlines()[-1]
                self.assertIn("--dependency=afterok:123", submission)
                self.assertIn(f"--output={prefix}-%j.log", submission)
                cpu_args = submission.split("evaluate_cpu.slurm ")[1].split()
                self.assertEqual(cpu_args, [teacher, *flags])
                subprocess.run(["bash", repo / "evaluate_cpu.slurm", *cpu_args], check=True,
                               capture_output=True, env=dict(env, SLURM_CPUS_PER_TASK="32"))
                calls = [s for s in log.read_text().splitlines() if "evaluate.py" in s]
                self.assertEqual(len(calls), 2)
                self.assertIn("--prepare", calls[0])
                self.assertIn("--cpu-bind=cores", calls[1])
                for call in calls:
                    self.assertIn(f"/{venv}/bin/python", call)
                    self.assertTrue(call.endswith(f"--collections scifact --repeats 3 --teacher {teacher}"))
