import os
import re
import json
import asyncio
import logging
import subprocess
import sys
import tempfile
import time
from typing import Optional, Tuple, List
from pydantic import BaseModel, Field
import numpy as np
import google.generativeai as genai
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential
from concurrent.futures import ProcessPoolExecutor
from PIL import Image  # Required for visualization

# --- ELITE CONFIGURATION 11/10 (Apex Edition) ---
# Ensure these environment variables are set.
GENAI_KEY = os.environ.get("GENAI_KEY")
GROQ_KEY = os.environ.get("GROQ_KEY")
VAULT_PATH = "./production_vault"
os.makedirs(VAULT_PATH, exist_ok=True)

logging.basicConfig(
    level=logging.INFO, 
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("agent_v11_apex.log"), logging.StreamHandler()]
)

# --- SECURITY: CRITICAL WARNING ---
# This script executes AI-generated code. Do NOT run this on a production 
# server or unisolated environment without a Docker/gVisor sandbox.
# This is a controlled, local HPC Proof of Concept.

class CodeIteration(BaseModel):
    estimated_score: int = Field(ge=0, le=100)
    improved_code: str
    critique: str
    dependencies: List[str] = ["numpy", "numba", "pillow"]

class AutonomousRDAgent:
    def __init__(self, cycles: int = 10, parallel_sandbox: int = 2):
        self.cycles = cycles
        self.parallel_sandbox = parallel_sandbox
        if not GENAI_KEY or not GROQ_KEY:
            logging.error("❌ Missing API Keys. Configure GENAI_KEY and GROQ_KEY.")
            sys.exit(1)
        genai.configure(api_key=GENAI_KEY)
        self.gemini = genai.GenerativeModel('gemini-1.5-pro')
        self.groq = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=GROQ_KEY)
        self.best_perf = float('inf') 
        self.best_code = ""

    def _extract_code(self, text: str) -> str:
        match = re.search(r"```python\s+(.*?)\s+```", text, re.DOTALL | re.IGNORECASE)
        return match.group(1).strip() if match else text.strip()

    def _sandbox_worker(self, code: str) -> Tuple[bool, str, float, Optional[np.ndarray]]:
        """Isolated execution with mathematical validation and visualization."""
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = os.path.join(tmpdir, "kernel.py")
            output_image_path = os.path.join(tmpdir, "fractal.npy")
            
            wrapped_code = f"""
import time, sys, numpy as np, numba
from numba import njit, prange
try:
    from numba import cuda
    gpu_available = cuda.is_available()
except ImportError:
    gpu_available = False

{code}

def verify_and_run():
    # Validation parameters
    width, height = 2000, 2000
    try:
        if not 'compute_fractal' in globals():
            raise RuntimeError("compute_fractal() not defined")
        
        # Kernel must accept width/height and return float32 array
        start = time.perf_counter()
        result = compute_fractal(width, height)
        end = time.perf_counter()
        perf = end - start

        # --- MATH VALIDATION ---
        if not isinstance(result, np.ndarray) or result.dtype != np.float32:
             print("---ERROR--- Result is not a float32 numpy array")
             sys.exit(3)
        
        if result.shape != (height, width):
             print(f"---ERROR--- Incorrect shape: {{result.shape}} expected {{height, width}}")
             sys.exit(4)

        # Anti-cheat check (no static or uniform results)
        # We expect complex intensity distribution (the fractal)
        if np.std(result) < 0.1: 
            print("---ERROR--- Static or uniform result detected (Performance cheating)")
            sys.exit(5)

        print(f"---PERF--- {{perf}}")
        # Temporary save for visualization
        np.save('{output_image_path}', result)

    except Exception as e:
        print(f"---ERROR--- {{e}}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    verify_and_run()
"""
            with open(file_path, "w") as f: f.write(wrapped_code)

            try:
                res = subprocess.run(
                    [sys.executable, file_path], 
                    capture_output=True, text=True, timeout=30 
                )
                success = res.returncode == 0
                stdout = res.stdout if success else res.stderr
                perf = 999.0
                fractal_data = None

                if success:
                    if "---PERF---" in stdout:
                        perf = float(stdout.split("---PERF---")[-1].strip())
                    if os.path.exists(output_image_path):
                        fractal_data = np.load(output_image_path)
                return success, stdout, perf, fractal_data

            except subprocess.TimeoutExpired:
                return False, "Timeout: code too slow or infinite loop", 999.0, None

    def _run_in_sandbox(self, code: str) -> Tuple[bool, str, float, Optional[np.ndarray]]:
        with ProcessPoolExecutor(max_workers=self.parallel_sandbox) as executor:
            future = executor.submit(self._sandbox_worker, code)
            return future.result()

    def _save_fractal_image(self, data: np.ndarray, filename: str):
        """Converts numpy array to saved PNG image."""
        # Normalize data for display (0-255)
        data_norm = (data - data.min()) / (data.max() - data.min())
        data_uint8 = (data_norm * 255).astype(np.uint8)
        img = Image.fromarray(data_uint8, mode='L') 
        img.save(filename)
        logging.info(f"🖼️ Fractal image saved: {filename}")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2))
    def _refine_logic(self, concept: str, current_code: str, last_error: str, last_perf: float) -> CodeIteration:
        prompt = f"""
[ROLE] Lead HPC Architect (NVIDIA/Intel)
[TASK] Optimize Julia Fractal for massive speed using Numba CPU/GPU.
[CONSTRAINTS]
1. MUST define 'compute_fractal(width, height)' returning a 2D float32 numpy array.
2. Resolution: 2000x2000.
3. Use @njit(parallel=True, fastmath=True) or @cuda.jit. Minimal memory allocations inside loops.
4. Output must show complex, fractal-like spatial variance.
[STATE] Best perf: {self.best_perf}s, Last perf: {last_perf}s, Error: {last_error}
[CODE] {current_code}

Return valid JSON: estimated_score (0-100), improved_code, critique, dependencies.
"""
        response = self.groq.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are a pragmatic HPC optimizer. Output only valid JSON following the schema."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"}
        )
        try:
            data = json.loads(response.choices[0].message.content)
            return CodeIteration(**data)
        except Exception:
            logging.warning("⚠️ Invalid JSON from LLM, retrying...")
            raise

    async def execute_pipeline(self):
        logging.info("🔥 APEX AGENT V11 ACTIVATED (Hacker-Proof Edition)")
        logging.warning("⚠️ ALERT: Running unverified AI code locally. Standard sandbox only.")

        # Strategy Generation
        strategy_resp = self.gemini.generate_content(
            "Provide the fastest mathematically valid Julia Fractal algorithm using Numba njit, parallel kernels, and GPU if available. The function should be named compute_fractal(width, height) and return a 2D float32 array. Ensure complex spatial variance in output."
        )
        strategy = strategy_resp.text

        # Initial Implementation
        initial_resp = self.gemini.generate_content(
            f"Write Python with Numba njit that defines 'compute_fractal(width, height)'. MUST return a (height, width) float32 numpy array with clear fractal-like variance. Strategy context: {strategy}"
        )
        current_code = self._extract_code(initial_resp.text)

        for i in range(self.cycles):
            logging.info(f"🌀 Cycle {i+1}/{self.cycles}")
            success, output, perf, fractal_data = self._run_in_sandbox(current_code)

            if success:
                logging.info(f"🚀 Valid Perf: {perf:.6f}s")
                if perf < self.best_perf:
                    self.best_perf = perf
                    self.best_code = current_code
                    logging.info("🌟 GLOBAL RECORD BROKEN")
                    # Immediate save of record image
                    if fractal_data is not None:
                        image_filename = os.path.join(VAULT_PATH, f"apex_record_{int(time.time())}.png")
                        self._save_fractal_image(fractal_data, image_filename)

                error_input = "Validation successful. Go even faster, optimize memory access and cache locality."
            else:
                logging.warning(f"⚠️ Failure/Validation Failed: {output[:200]}")
                error_input = output

            # Synchronous execution in thread to not block event loop
            refinement = await asyncio.to_thread(self._refine_logic, strategy, current_code, error_input, perf)
            current_code = self._extract_code(refinement.improved_code)

            if refinement.estimated_score > 98 and success:
                logging.info(f"🛑 Stopping criteria met (Estimated Score: {refinement.estimated_score})")
                break

        final_path = os.path.join(VAULT_PATH, f"apex_engine_final_{int(time.time())}.py")
        with open(final_path, "w") as f: f.write(self.best_code)
        logging.info(f"🏆 Final Build Saved: {final_path} | Best Time: {self.best_perf:.6f}s")

if __name__ == "__main__":
    # parallel_sandbox depends on your CPU/GPU cores
    agent = AutonomousRDAgent(cycles=12, parallel_sandbox=2)
    asyncio.run(agent.execute_pipeline())
