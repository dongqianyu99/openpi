import os
import time
import h5py
import torch
import numpy as np
from torch.profiler import profile, record_function, ProfilerActivity, schedule

from openpi.training import config as _config
from openpi.policies import policy_config

def load_libero_frame_generator(hdf5_path, demo_index=0):
    """
    Generator that streams observations from a LIBERO HDF5 dataset 
    exactly as a real camera/robot interface would.
    """
    f = h5py.File(hdf5_path, "r")
    demo_key = f"data/demo_{demo_index}"
    
    # Extract language instruction (LIBERO stores this in the dataset attributes)
    # Fallback to a default if not found
    prompt = "turn on the stove and put the moka pot on it demo" 
    if "language_instruction" in f["data"].attrs:
        prompt = f["data"].attrs["language_instruction"]
    elif "language_annotations" in f[demo_key].attrs:
        prompt = f[demo_key].attrs["language_annotations"][0]
        if isinstance(prompt, bytes):
            prompt = prompt.decode("utf-8")

    obs_group = f[demo_key]["obs"]
    num_frames = obs_group["agentview_rgb"].shape[0]
    
    # print(f"obs_group.keys : {list(obs_group.keys())}")
    # print(f"num_frames : {num_frames}")

    for i in range(num_frames):
        # Read standard uint8 images (mimicking camera byte streams)
        agentview_img = obs_group["agentview_rgb"][i]
        wrist_img = obs_group["eye_in_hand_rgb"][i]
        
        # Concatenate proprioceptive state as expected by pi0.5 LIBERO config
        eef_pos = obs_group["ee_pos"][i]
        eef_quat = obs_group["ee_ori"][i]
        gripper_qpos = obs_group["gripper_states"][i]
        proprio_state = np.concatenate([eef_pos, eef_quat, gripper_qpos])

        yield {
            "observation/image": agentview_img,
            "observation/wrist_image": wrist_img,
            "observation/state": proprio_state,
            "prompt": prompt
        }
    f.close()


def main():
    # ---------------------------------------------------------
    # 1. Setup Model
    # ---------------------------------------------------------
    print("Loading pi0.5 model...")
    config = _config.get_config("pi05_libero")
    checkpoint_dir = os.path.expanduser("/inspire/ssd/project/spatialintelligence/public/openpi/checkpoints/pi05_libero_pytorch")
    policy = policy_config.create_trained_policy(config, checkpoint_dir)

    # ---------------------------------------------------------
    # 2. Setup Data Stream
    # ---------------------------------------------------------
    # REPLACE THIS with the path to any LIBERO dataset .hdf5 file you have
    hdf5_dataset_path = "/inspire/hdd/project/spatialintelligence/public/lzj/openpi/data/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_demo.hdf5"
    if not os.path.exists(hdf5_dataset_path):
        print(f"Dataset {hdf5_dataset_path} not found! Please update the path.")
        return

    frame_stream = load_libero_frame_generator(hdf5_dataset_path)
    frames = list(frame_stream)  # Load into RAM to isolate I/O from inference profiling
    print(f"Loaded {len(frames)} frames for playback simulation.")

    # ---------------------------------------------------------
    # 3. Warmup
    # ---------------------------------------------------------
    print("Warming up model (CUDA graphs, kernel compilation)...")
    warmup_steps = 5
    for i in range(warmup_steps):
        _ = policy.infer(frames[0])
    torch.cuda.synchronize() # Wait for all GPU tasks to finish
    print("Warmup complete.")

    # ---------------------------------------------------------
    # 4. Professional Profiling Loop
    # ---------------------------------------------------------
    print("Starting quantitative profiling...")
    
    # Profiler Schedule: Skip first frame, warmup next 2, actively record next 5.
    prof_schedule = schedule(skip_first=1, wait=1, warmup=2, active=5, repeat=1)
    
    macroscopic_latencies =[]

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=prof_schedule,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        on_trace_ready=torch.profiler.tensorboard_trace_handler('/inspire/hdd/project/spatialintelligence/public/lzj/openpi/logs/pi05_profiler_libero')
    ) as prof:
        
        for step, example in enumerate(frames[:20]): # Profile the first 20 frames
            
            # Record Preprocessing Time (Dict construction, etc.)
            t0 = time.perf_counter()
            
            # --- START INFERENCE ---
            with record_function("pi05_inference_pass"):
                t1 = time.perf_counter()
                
                # The actual model forward pass
                out = policy.infer(example)
                
                # CRITICAL: PyTorch executes asynchronously on the GPU. 
                # Without synchronize(), time.perf_counter() will measure CPU dispatch time, not actual GPU execution latency.
                torch.cuda.synchronize() 
                
            t2 = time.perf_counter()
            # --- END INFERENCE ---

            # Record Postprocessing Time (Action extraction)
            action_chunk = out["actions"]
            if hasattr(action_chunk, "cpu"):
                _ = action_chunk.cpu().numpy()
            t3 = time.perf_counter()

            # Store metrics
            inference_ms = (t2 - t1) * 1000
            if step >= warmup_steps: # Only track stable steps
                macroscopic_latencies.append(inference_ms)

            print(f"Frame {step:03d} | Pre-process: {(t1-t0)*1000:.2f}ms | "
                  f"Inference: {inference_ms:.2f}ms | Post-process: {(t3-t2)*1000:.2f}ms")
            
            # Step the PyTorch profiler state machine
            prof.step()

    # ---------------------------------------------------------
    # 5. Results & Analysis
    # ---------------------------------------------------------
    avg_latency = np.mean(macroscopic_latencies)
    p99_latency = np.percentile(macroscopic_latencies, 99)
    print("\n" + "="*50)
    print(f"PROFILING SUMMARY (H200 GPU)")
    print(f"Average Inference Latency: {avg_latency:.2f} ms")
    print(f"P99 Inference Latency:     {p99_latency:.2f} ms")
    print(f"Estimated Max Control Frequency: {1000 / avg_latency:.1f} Hz")
    print("="*50)
    print(f"\nMicroscopic trace saved to /logs/pi05_profiler_libero")
    print(f"View it by navigating to chrome://tracing in your Chrome browser and loading the generated .json file.")

if __name__ == "__main__":
    main()