
# %% [markdown]
# ## 1.10 Boundary Repeatability
# #### 1.10.1 Full Renderer Pairs
# Compare both retained renderer outputs with the previous completed boundary experiment. Require matching source, controls, epochs and trajectories before measuring every encoded channel on CUDA.

# %%
# Preserve full-resolution differences without inferring an equivalence tolerance.
sys.path.insert(0, os.environ['G2_BOUNDARY_COMPARE_SOURCE'])
from native_boundary_compare import compare  # complete CUDA image comparison
BOUNDARY_COMPARISON = compare(os.environ['G2_BOUNDARY_REFERENCE'], NATIVE.parent.parent, NATIVE.parent.parent/'boundary-comparison')
display(BOUNDARY_COMPARISON)
print(f'Boundary repeatability complete identical={BOUNDARY_COMPARISON["pixel_identical_images"]} images={BOUNDARY_COMPARISON["images"]}',flush=True)
