import os

part_a = """
## 10. Novelty of the Proposed Framework

### 10.1 Limitations of Existing Image Dehazing Approaches
Traditional dehazing methods such as Dark Channel Prior (DCP), Contrast Limited Adaptive Histogram Equalization (CLAHE), Histogram Equalization, and Retinex operate purely on image pixels. These methods have no contextual understanding, no semantic reasoning, no knowledge of agriculture, and no crop-specific information. Therefore, they rely entirely on handcrafted assumptions regarding atmospheric scattering or local contrast enhancement, which often fail under severe or non-uniform optical occlusion.

### 10.2 Limitations of Conventional CNN Dehazing Networks
A conventional U-Net receives only:
`Image -> CNN -> Output`
The network has absolutely no knowledge regarding the crop type, vegetation, canopy, NDVI, agricultural activity, or remote sensing context. Everything must be inferred exclusively from degraded pixels. This is exceptionally difficult under severe haze, where the optical information is effectively obliterated, leaving the CNN to guess missing structural geometries.

### 10.3 Novelty of the Proposed Framework
The proposed architecture introduces an entirely new source of orthogonal information. Instead of relying only on pixels, the model also receives:
`Semantic Metadata -> DistilBERT -> Contextual Embeddings -> Projection Network -> Feature Expansion -> Multimodal Fusion -> Hybrid Decoder`

Therefore, image restoration is guided by **visual information AND semantic agricultural knowledge**. This structural integration creates a **Context-aware** rather than **Pixel-only** dehazing framework. When visual features are entirely lost to dense haze, the semantic context ("This is an Annual Crop") provides a high-level structural prior to guide the decoder's geometric reconstruction.

### 10.4 Scientific Contributions
1. **Contribution 1:** Synthetic haze generation pipeline.
2. **Contribution 2:** Classical Computer Vision preprocessing (DCP, CLAHE).
3. **Contribution 3:** Scientific semantic metadata generation.
4. **Contribution 4:** DistilBERT contextual encoding.
5. **Contribution 5:** Metadata Projection Network.
6. **Contribution 6:** Multimodal bottleneck feature fusion.
7. **Contribution 7:** Hybrid Computer Vision + NLP + Deep Learning framework.
8. **Contribution 8:** Context-aware agricultural remote sensing image restoration.

### 10.5 Future Research Potential
The architecture can later be extended with advanced foundation models including Cross Attention mechanisms, Vision Transformers (ViT), CLIP, BLIP, LLaVA, Segment Anything (SAM), and Diffusion Models. The proposed framework forms a modular, extensible foundation for future multimodal remote sensing research.

Ultimately, the novelty of this dissertation lies in successfully introducing semantic contextual information into the deep image restoration pipeline through multimodal bottleneck feature fusion, bridging the gap between language understanding and optical recovery.
"""

files = [
    r"outputs/reports/phase8_report.md",
    r"C:\Users\ASUS\.gemini\antigravity-ide\brain\4fe21346-c460-44bd-a0d0-77b1e39e47e9\phase8_multimodal_fusion_report.md"
]

for f in files:
    with open(f, "a", encoding="utf-8") as file:
        file.write("\n" + part_a + "\n")
print("Appended Part A to reports.")
