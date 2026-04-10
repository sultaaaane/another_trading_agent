import modal
import subprocess
import time
import sys

# Define the environment: Install Python packages and Ollama
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "zstd")
    .pip_install_from_requirements("requirements.txt")
    # Install Ollama
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
    # Pre-pull the models you use in agents.py so they are baked into the image
    # (Change these to match the exact models in your agents.py)
    .run_commands(
        "ollama serve & sleep 3 && ollama pull qwen3:latest && ollama pull mistral && ollama pull mixtral"
    )
)

app = modal.App("trading-agent-app")

image = image.add_local_dir(".", remote_path="/root", ignore=[".git"])


@app.function(
    image=image,
    gpu="A10g",  # Use a cloud GPU (e.g., A10g, L4, or A100)
    timeout=3600,  # Allow up to 1 hour for the training pipeline to run
)
def run_training_pipeline():
    # 1. Start the Ollama server in the background inside the Modal container
    print("Starting Ollama server...")
    ollama_process = subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(5)  # Wait for Ollama to spin up

    # 2. Import and run your main loop programmatically
    print("Starting training pipeline...")
    # Add the current directory so main.py can import local files
    sys.path.append("/root")

    import main

    # You can call your main function directly, or use subprocess
    main.main()

    # Clean up
    ollama_process.terminate()


@app.local_entrypoint()
def main_entry():
    run_training_pipeline.remote()
