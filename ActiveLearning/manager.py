import sys
import yaml
import time
import subprocess
from pathlib import Path
from active_learning.src.al_utils import get_last_round

class ActiveLearning:

    def __init__(self, workdir=None):

        self.workdir = Path(workdir) if workdir else Path.cwd()

        env_yaml_path = Path(__file__).parent / "env.yaml"
        if not env_yaml_path.exists():
            raise FileNotFoundError(f"env.yaml not found in {env_yaml_path.parent}")

        self.env_data = self._load_yaml(env_yaml_path)
        self.envs = {k: v for k, v in self.env_data.items() if k != "steps"}

        self.steps_config = self.env_data.get("steps", {})




    # **********************************
    # Class helpers
    # **********************************

    @staticmethod
    def _load_yaml(path: Path):
        with open(path, "r") as f:
            return yaml.safe_load(f)



    def _get_round_folder(self):
        round_idx = get_last_round(self.workdir)
        if round_idx == -1:
            raise RuntimeError("No round found! Finetune one time first.")
        return self.workdir / f"round_{round_idx}"



    def _run_step(self, step_name, extra_args=None):

        conf = self.steps_config[step_name]
        script_path = (Path(__file__).parent.parent / "active_learning" / conf["script"]).resolve()
        env_name = conf.get("env", "")
        interpreter = self.envs.get(env_name, sys.executable)

        cmd = [interpreter, str(script_path)]
        if extra_args:
            cmd += extra_args

        print(f"Running step {step_name}")
        print(cmd[0])
        subprocess.run(cmd, cwd=self.workdir, check=True)



    def _is_dyn_running(self):

        check = subprocess.run(
            "ssh lifetimes qstat | grep 'f.becuzzi'",
            shell=True,
            capture_output=True,
            text=True,
        )

        lines = check.stdout.strip().split("\n")

        for line in lines:
            if "ani2x_al" in line:
                return True

        return False



    def _are_calcs_running(self, train_test):

        check = subprocess.run(
            "ssh lifetimes qstat | grep 'f.becuzzi'",
            shell=True,
            capture_output=True,
            text=True,
        )

        lines = check.stdout.strip().split("\n")

        for line in lines:
            if train_test in line:
                return True

        return False




    # **********************************
    # Public wrappers
    # **********************************

    def finetune(self, plot=True):

        self._run_step("1")

        if plot:
            self._run_step("get_neg_bla_idx")
            self._run_step("2")



    def run_dyn(self, launch=True, wait=True):

        if wait and not launch:
            raise ValueError("Can't wait dyn. Launch it first.")

        self._run_step("3")

        if launch:
            round_folder = self._get_round_folder()
            dyn_dir = round_folder / "dyn"
            subprocess.run(
                f"ssh lifetimes 'cd {dyn_dir} && qsub amber_run.sh'",
                shell=True,
                check=True,
            )

        if wait:
            time.sleep(90)
            while self._is_dyn_running():
                print("ML-dyn still running. Check in 90 sec...")
                time.sleep(90)
            print("ML-dyn done.")



    def sample(self):
        self._run_step("4")
        self._run_step("5")



    def get_labels(
        self,
        launch_train=True,
        wait_train=True,
        launch_test=True,
        wait_test=True,
        test_round=True,
    ):

        if wait_train and not launch_train:
            raise ValueError("Can't wait train calcs. Launch them first.")

        if wait_test and not launch_test:
            raise ValueError("Can't wait test calcs. Launch them first.")

        self._run_step("6")

        round_folder = self._get_round_folder()

        # Train
        if launch_train:
            train_dir = round_folder / "calcs/train"
            subprocess.run(
                f"ssh lifetimes 'cd {train_dir} && ./submit.sh'", shell=True, check=True
            )

        if wait_train:
            time.sleep(60)
            while self._are_calcs_running("al_train"):
                print("Train calcs are still running. Check in 60 sec...")
                time.sleep(60)
            print("Train calcs completed.")

        # Test
        if launch_test:
            test_dir = round_folder / "calcs/test"
            subprocess.run(
                f"ssh lifetimes 'cd {test_dir} && ./submit.sh'", shell=True, check=True
            )

        if wait_test:
            time.sleep(60)
            while self._are_calcs_running("al_test"):
                print("Test calcs are still running. Check in 60 sec...")
                time.sleep(60)
            print("Test calcs completed.")

        if self._are_calcs_running("al_train") or self._are_calcs_running("al_test"):
            raise RuntimeError(
                "Train or test calcs not finished yet. Can't extract labels (step 7)."
            )
        self._run_step("7")

        if test_round:
            if self._are_calcs_running("al_test"):
                raise RuntimeError(
                    "Test calcs not finished yet. Can't extract labels (step 8)."
                )
            self._run_step("8")