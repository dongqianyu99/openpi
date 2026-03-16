import time
import os
import numpy as np
import jax
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download

MODEL_NAME = "pi05_droid"
TRACE_DIR = "/tmp/pi05_trace"
checkpoint_dir = "/inspire/ssd/project/spatialintelligence/public/openpi/checkpoints/pi05_droid"


def get_dummy_example():
    return {
        "observation/exterior_image_1_left": np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
        "observation/exterior_image_2_left": np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
        "observation/wrist_image_left": np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
        "observation/joint_position": np.zeros(7, dtype=np.float32), 
        "observation/gripper_position": np.zeros(1, dtype=np.float32),
        "observation/state": np.zeros(8, dtype=np.float32), 
        "prompt": "pick up the fork"
    }

def main():
    print(f"Loading config for {MODEL_NAME}...")
    config = _config.get_config(MODEL_NAME)
    policy = policy_config.create_trained_policy(config, checkpoint_dir)
    example = get_dummy_example()

    # 1. WARMUP
    num_warmup = 10
    print(f"\nRunning {num_warmup} warmup steps to compile XLA graph...")
    for i in range(num_warmup):
        _ = policy.infer(example) 
        print(f"  Warmup {i+1} complete.")

    # 2. MICRO-PROFILING ONE STEP
    print(f"\nStarting JAX profiler (Saving to {TRACE_DIR})...")
    os.makedirs(TRACE_DIR, exist_ok=True)

    # Run the profiler
    jax.profiler.start_trace(TRACE_DIR)
    _ = policy.infer(example)
    jax.profiler.stop_trace()
    print("Trace saved successfully!")

    # 3. MEASURE TRUE LATENCY
    print("\nMeasuring true latency without profiler...")
    start_time = time.perf_counter()
    _ = policy.infer(example)
    latency = (time.perf_counter() - start_time) * 1000
    
    
    print(f"Traced Step Latency: {latency:.2f} ms")
    print(f"Trace saved successfully! You can now view it using TensorBoard.")

if __name__ == "__main__":
    main()