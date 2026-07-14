# Local model

TrustLift uses a frozen OpenAI CLIP ViT-B/32 encoder only for feature
extraction on AVerImaTeC.

The model weights are not redistributed in this repository.

Expected local model:

- Architecture: CLIP ViT-B/32
- Projection dimension: 512
- Input image size: 224 x 224
- Local source used in the experiments:
  `/home/tahiti/Forensics/models/clip_vit_base_patch32`
- Project link used by the scripts:
  `/home/tahiti/TrustLift/models/clip-vit-base-patch32`

The VERITE experiments use the released precomputed CLIP ViT-L/14
embeddings. Dataset files and embeddings are not redistributed here.
