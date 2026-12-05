# Third-party code and models

| Component | Used for | License |
|---|---|---|
| TRELLIS (Microsoft) | the package's base: modules, representations, renderers, VAEs, flow models, pretrained decoders and the SS flow init | MIT, `LICENSE.TRELLIS` |
| TRELLIS (Microsoft) | trainer bases and data scripts (`dataset_toolkits/blender_script/render.py`, `encode_ss_latent.py`, `utils.py`) | MIT, `LICENSE.TRELLIS` |
| FlexiCubes (NVIDIA) | mesh extraction, vendored in `artreveal/representations/mesh/flexicubes/` | Apache 2.0, `artreveal/representations/mesh/flexicubes/LICENSE.txt` |
| OmniPart | initial weights of the phase-1 SLat flow (`make_slat_flow_init.py`) | MIT |
| DINOv2 (Meta) | image features | Apache 2.0 |
| SAM 3 (Meta) | part and object instances in `examples/real/auto_masks.py` | SAM License |
| RMBG-2.0 (BRIA AI) | object cut-out in `examples/real/rmbg.py` | CC BY-NC 4.0, non-commercial |
| SAM 2 (Meta) | part masks from point / box prompts in `examples/real/sam2_masks.py` and the demo | Apache 2.0 |
| three.js | the part viewer (`artreveal/viewer.js`, `view.html` and the demo), loaded from a CDN | MIT |
| Blender | rendering of the training data (called as a program) | GPL |
