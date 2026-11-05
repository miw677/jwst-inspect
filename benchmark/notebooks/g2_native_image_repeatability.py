# %% [markdown]
# ## 1.8 Image Repeatability
# #### 1.8.1 Matched Captures
# Compare every retained camera channel on CUDA against the earlier baseline and cache candidate. Keep native trajectories and acquisition epochs identical. Record pixel differences without assigning an unmeasured equivalence tolerance.

# %%
# Retain full-resolution comparison evidence after the native renderer releases its allocation.
sys.path.insert(0, os.environ['G2_IMAGE_COMPARE_SOURCE'])
from native_image_repeatability import compare  # GPU image audit
IMAGE_SUMMARY = compare(os.environ['G2_IMAGE_BASELINE'], os.environ['G2_IMAGE_CACHED'], NATIVE.parent.parent, NATIVE.parent.parent/'image-comparison')
display(IMAGE_SUMMARY)
print(f'Image repeatability complete cache_equivalence_established={IMAGE_SUMMARY["cache_equivalence_established"]}', flush=True)
