# %% [markdown]
# # 1. G2-18 NVML API Comparison
# Compare the declared process-utilization APIs or buffer strategies against the same real native PID. Alternate query order, retain errors and original timestamps, and leave production collection unchanged.
#
# ## Contents
# - [2. Live Collection](#2-live-collection)
# - [3. Comparison](#3-comparison)

# %% [markdown]
# ## 2. Live Collection
# #### 2.1 Native Identity
# Attach read-only telemetry to the scheduled native run and retain every response until its sampler closes.

# %%
# Collect real driver responses without launching or changing the renderer.
import os  # declared paths
from pathlib import Path  # retained telemetry
import sys  # personal imports
import time  # measured elapsed
REPO = Path(os.environ['G2_API_REPO'])
NATIVE = Path(os.environ['G2_API_NATIVE'])
OUTPUT = Path(os.environ['G2_API_OUTPUT'])
STARTED = time.monotonic()
sys.path[:0] = [str(REPO/'benchmark/src/experiments'),str(REPO/'benchmark/src/temporal')]
from native_api_comparison import collect, assess  # paired driver queries
collect(NATIVE,OUTPUT)
print(f'API collection complete output={OUTPUT} elapsed_s={time.monotonic()-STARTED}',flush=True)

# %% [markdown]
# ## 3. Comparison
# #### 3.1 Steady Arms & Missing Samples
# Compare actual driver age, query overhead and coverage after the same warmup in each arm. Do not replace absent API responses with previous values or infer full-flight qualification from a bounded run.

# %%
# Summarize the retained pairs against native timing windows.
REPORT = assess(NATIVE,OUTPUT)
print(f'API comparison job={REPORT["job"]} pairs={REPORT["pairs"]} age_limit_s={REPORT["age_limit_s"]} production_changed={REPORT["production_sampler_changed"]} elapsed_s={time.monotonic()-STARTED}',flush=True)
