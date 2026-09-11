# NVIDIA WebRTC client provenance

- Package: `@nvidia/ov-web-rtc`, version **6.7.0**.
- [Official overview and instance-based API](https://docs.omniverse.nvidia.com/ov-web-sdk/latest/web-streaming-library/overview.html).
- [DirectConfig reference](https://docs.omniverse.nvidia.com/ov-web-sdk/latest/web-streaming-library/types/DirectConfig.html).
- Registry: NVIDIA's official `edge.urm.nvidia.com` Omniverse client npm registry.
- Downloaded `ov-web-rtc-6.7.0.tgz`; registry integrity verified before extraction:
  `sha512-Knt393yvuI1tFmQgJM7VuMlVKDh5GyuKq8fAIarNLyY7Ucxw+lSY/72ceWR+3HyCnNtL39J0DZ27dn9riqpGWw==`.
- `stream.js` is the unmodified `package/dist/ov-web-rtc.js` ES module.
  `LICENSE.txt` and `package.json` are retained from the same archive.
- Each scene runs one AppStreamer instance in its own local viewer document.
  Browser SDK integration has not yet been validated against workstation Kit.

Brand artwork in `../brand.png` is the user-supplied JWST Inspect image preserved
from the approved V5 preview; the header uses its original Harvard/NVIDIA region.
