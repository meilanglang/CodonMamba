import torch
import textwrap

def check_env(num_gpus):  # Fixed spelling
    """Check PyTorch environment and return device information"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Validate GPU count
    if device.type == 'cuda':
        available_gpus = torch.cuda.device_count()
        if available_gpus != num_gpus:
            raise ValueError(
                f"GPU count mismatch! Expected {num_gpus}, found {available_gpus}\n"
                f"Available GPUs: {list(range(available_gpus))}"
            )
    elif num_gpus > 0:  # Case when GPU required but not available
        raise RuntimeError(f"Requested {num_gpus} GPUs but no CUDA devices detected")

    print("\n=== Environment Check ===")
    print(f"PyTorch Version: {torch.__version__}")  # Changed from Chinese to English
    
    if device.type == 'cuda':
        # 获取详细的GPU信息
        gpu_info = {
            "Device Name": torch.cuda.get_device_name(),
            "Device Index": torch.cuda.current_device(),
            "CUDA Version": torch.version.cuda,
            "Device Count": torch.cuda.device_count(),
            "Memory Usage": textwrap.dedent(f"""
                Allocated: {torch.cuda.memory_allocated()/1024**2:.2f} MB
                Reserved: {torch.cuda.memory_reserved()/1024**2:.2f} MB
                Max Allocated: {torch.cuda.max_memory_allocated()/1024**2:.2f} MB
            """)
        }
        
        print("\n[GPU Information]")
        for k, v in gpu_info.items():
            print(f"- {k}: {v.strip() if k == 'Memory Usage' else v}")
            
    else:
        print("\n[CPU Information]")
        print("- Using CPU device")
        print("- No available GPUs detected")
    
    print("=========================\n")
    return device  # Return device object for further use