import os
import subprocess
import traceback

from src.helpers.print import prGreen, prRed

MODEL_NAME = "FusionNet"


def profiling_tensorrt(model_tensorrt_path: str):
    variant_name: str = model_tensorrt_path.split("/")[-1][:-4]

    profiles_dir = f"src/TensorRT/{MODEL_NAME}/profiles"
    if not os.path.exists(profiles_dir):
        os.makedirs(profiles_dir)

    inferences_dir = f"src/TensorRT/{MODEL_NAME}/inferences"
    if not os.path.exists(inferences_dir):
        os.makedirs(inferences_dir)

    try:
        with open(os.path.join(inferences_dir, f"{variant_name}.log"), "w") as log:
            profiling_command = [
                "trtexec",
                "--verbose",
                "--profilingVerbosity=detailed",
                "--memPoolSize=workspace:4096",
                "--noDataTransfers",
                "--useCudaGraph",
                "--threads",
                "--separateProfileRun",
                "--useSpinWait",
                "--batch=32",
                "--iterations=100",
                "--duration=10",
                "--warmUp=10",
                f"--loadEngine={model_tensorrt_path}",
                f"--exportTimes={os.path.join(profiles_dir, f'{variant_name}.timing.json')}",
                f"--exportProfile={os.path.join(profiles_dir, f'{variant_name}.profile.json')}",
                f"--exportLayerInfo={os.path.join(profiles_dir, f'{variant_name}.graph.json')}",
            ]
            subprocess.call(profiling_command, stdout=log)
            prGreen(f"Profiling TensorRT model {variant_name} successfully!")

    except Exception as e:
        prRed(f"Error occur while profiling TensorRT model {MODEL_NAME}: {e}")
        traceback.print_exc()


def main():
    tensorrt_dir = f"src/TensorRT/{MODEL_NAME}/objects"
    if not os.path.exists(tensorrt_dir):
        prRed(f"The object directory of TensorRT model {MODEL_NAME} is not exist!")
        return

    for model_tensorrt in os.listdir(tensorrt_dir):
        model_tensorrt_path = os.path.join(tensorrt_dir, model_tensorrt)
        profiling_tensorrt(model_tensorrt_path)


if __name__ == "__main__":
    main()
