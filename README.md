# DeepSpot: Leveraging Spatial Context for Enhanced Spatial Transcriptomics Prediction from H\&E Images

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![medRxiv](https://img.shields.io/badge/medRxiv-2025.02.09.25321567-blue)](https://www.medrxiv.org/content/10.1101/2025.02.09.25321567v3)
[![Data on HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Dataset-orange)](https://huggingface.co/datasets/nonchev/TCGA_digital_spatial_transcriptomics)
[![Pretrained Models](https://img.shields.io/badge/Zenodo-Pretrained%20Weights-blue)](https://zenodo.org/records/15322099)

**Authors**: Kalin Nonchev, Sebastian Dawo, Karina Silina, Holger Moch, Sonali Andani, Tumor Profiler Consortium, Viktor Hendrik Koelzer, and Gunnar Rätsch

The preprint is available [here](https://www.medrxiv.org/content/10.1101/2025.02.09.25321567v3).

## News

  - [09.2026] Introducing [Aurora](https://www.auroraomics.org) - a no-code platform for virtual spatial transcriptomics from H&E images. Aurora makes virtual spatial transcriptomics accessible without requiring users to have their own GPUs, with a fully automated workflow designed to ensure that spatial transcriptomics predictions are performed correctly. Try the interactive [Aurora demo](https://www.auroraomics.org/demo).
  - [06.2026] Meet the next generation of DeepSpot: [DeepSpot-M: a multimodal foundation model for transcriptome-wide virtual spatial transcriptomics from histology](https://www.medrxiv.org/content/10.64898/2026.06.19.26356060v1). [Code.](https://github.com/ratschlab/DeepSpotM)
  - [05.2026] The AESTETIK model we build on, presented in [Representation learning for multi-modal spatially resolved transcriptomics data](https://academic.oup.com/bioinformatics/advance-article/doi/10.1093/bioinformatics/btag316/8692433), has been published in Bioinformatics (Oxford)
  - [03.2026] Cross-sample [AESTETIK, the spatial transcriptomics integration model](https://github.com/ratschlab/aestetik) powering DeepSpot, will be presented at the [ICLR 2026 Learning Meaningful Representations of Life](https://www.biorxiv.org/content/10.64898/2026.03.02.709002v1).
  - [01.2026] Invited talk at 10x Genomics Single Cell & Spatial Discovery Symposium, 2026, Bern, Switzerland
  - [12.2025] Contributed talk at [NeurIPS 2025 Workshop on Multi-modal Foundation Models and Large Language Models for Life Sciences](https://nips2025fm4ls.github.io/), 2025, San Diego, USA
  - [10.2025] [DeepSpot2Cell: Predicting Virtual Single-Cell Spatial Transcriptomics from H&E images using Spot-Level Supervision](https://www.biorxiv.org/content/10.1101/2025.09.23.678121v1) at NeurIPS 2025 Imageomics. [Code.](https://github.com/ratschlab/DeepSpot2Cell)
  - [9.2025] DeepSpot was featured in the Eric and Wendy Schmidt Center article ["Machine Learning Teams Push the Boundaries of Virtual Spatial Biology in Global Autoimmune Disease Challenge."](https://www.ericandwendyschmidtcenter.org/updates/machine-learning-teams-push-the-boundaries-of-virtual-spatial-biology-in-global-autoimmune-disease-challenge)
  - [5.2025] Updated manuscript with new in-depth experiments and benchmarks, single-cell spatial transcriptomics prediction from H&E images, new datasets [link](https://www.medrxiv.org/content/10.1101/2025.02.09.25321567v2).
  - [04.2025] DeepSpot secured **1st place** at the Autoimmune ML Challenge organized by the Broad Institute of MIT and Harvard and CrunchDao for predicting single-cell spatial transcriptomics from H&E images [link](https://bmi.inf.ethz.ch/news/article/kalin-nonchev-wins-autoimmune-ml-challenge).

## Changelog

### NEW version (May 2025)
  - DeepCell for spatial transcriptomics at **single-cell** resolution
  - [new tutorials](example_notebook/)
  - change in the module structure
      - `from deepspot.spot import DeepSpot`
      - `from deepspot.cell import DeepCell`
  - [8 TB of predicted TCGA spatial transcriptomics data - LUSC, LUAD, SKCM, KIRC](https://huggingface.co/datasets/nonchev/TCGA_digital_spatial_transcriptomics)
    - 3780 samples
    - 56 317 393 spots
    - 4 cancer types
  - [more DeepSpot pretrained models on Visium and Xenium data](https://zenodo.org/records/15322099)



## Do you want to generate spatial transcriptomics data using your H&E images?

We introduce DeepSpot, a novel deep-learning model that predicts spatial transcriptomics from H&E images. DeepSpot employs a deep-set neural network to model spots as bags of sub-spots and integrates multi-level tissue details and spatial context. This integration, supported by the robust pre-trained H&E models, significantly enhances the accuracy and granularity of gene predictions from H&E images.

![deepspot](/figures/figure_2.png)

**Fig.: DeepSpot leverages pathology foundation models and spatial tissue context.**
**Workflow of DeepSpot**: H&E slides are first divided into tiles, each corresponding to a spot. For each spot, we create a bag of sub-spots by dividing it into sub-tiles that capture the local morphology, and a bag of neighboring spots to represent the global context. A pretrained pathology model extracts tile features, which are input to the model. The concatenated representations are then fed into the gene head predictor, ρgene, to predict spatial gene expression.

## Setup

```
git clone https://github.com/ratschlab/DeepSpot
cd DeepSpot
conda env create --file=environment.yaml
conda activate deepspot
pip install .
```

##### NB: Please ensure you have installed [pyvips](https://github.com/libvips/pyvips) depending on your machine's requirements. We suggest installing pyvips through conda:
```
conda install conda-forge::pyvips
```

Install jupyter kernel 
```
python -m ipykernel install --user --name deepspot --display-name "deepspot"
```

## Getting Started

Please take a look at our notebook collection to get started with DeepSpot for Visium or the adapted version of DeepSpot - DeepCell, for Xenium. We provide a small toy examples.

**DeepSpot** for spatial transcriptomics at **spot** resolution:
  - [Spatial transcriptomics data preprocessing spot level resolution](example_notebook/Visium_spot_example/GettingStartedWithDeepSpot_1_preprocessing.ipynb)
  - [DeepSpot training](example_notebook/Visium_spot_example/GettingStartedWithDeepSpot_2_training.ipynb)
  - [DeepSpot inference](example_notebook/Visium_spot_example/GettingStartedWithDeepSpot_3_inference.ipynb)
  - [DeepSpot inference with pretrained model](example_notebook/Visium_spot_example/GettingStartedWithDeepSpot_3.1_inference_pretrained_models.ipynb)

**DeepCell** for spatial transcriptomics at **single-cell** resolution:
  - [Spatial transcriptomics data preprocessing single-cell level resolution](example_notebook/Xenium_single-cell_example/GettingStartedWithDeepCell_1_preprocessing.ipynb)
  - [DeepCell training](example_notebook/Xenium_single-cell_example/GettingStartedWithDeepCell_2_training.ipynb)
  - [DeepCell inference](example_notebook/Xenium_single-cell_example/GettingStartedWithDeepCell_3_inference.ipynb)

## Pretrained DeepSpot weights

Moreover, we provide pretrained weights for DeepSpot, which were generated during the training of the model in our publication and were used, for example, to generate spatial transcriptomics data for TCGA skin melanoma and kidney cancer slides. 
Download DeepSpot weights [here](https://zenodo.org/records/15322099).

## Pathology foundation models

Please ensure that you download the weights for the pathology foundation models and update their file path deepspot/utils/utils_image.py. You may need to agree to specific terms and conditions before downloading.

   - UNI weights https://huggingface.co/MahmoodLab/UNI
   - Hoptimus0 weights https://huggingface.co/bioptimus/H-optimus-0
   - Phikon weights https://huggingface.co/owkin/phikon

## TCGA spatial transcriptomics data

We provide publicly the predicted spatial transcriptomics data with over 56 million spots from 3 780 TCGA patients with melanoma or kidney cancer. You can find the data [here](https://huggingface.co/datasets/nonchev/TCGA_digital_spatial_transcriptomics). Please navigate to the Hugging Face dataset card for more information.

### How to start?

```
pip install datasets
```

### Logging

```
from huggingface_hub import login, hf_hub_download, snapshot_download
import squidpy as sq
import pandas as pd
import scanpy as sc
import datasets

login(token="YOUR HUGGINGFACE TOKEN")
```

### Load metadata information

```
# Define dataset details
repo_id = "nonchev/TCGA_digital_spatial_transcriptomics"
filename = "metadata_2025-01-11.csv" # please check which is the latest one
```

```
# Create path
file_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
# Load metata
metadata = pd.read_csv(file_path)
metadata.head()
```

```
        dataset slide_type                                          sample_id  n_spots                                          file_path
0     TCGA_SKCM       FFPE  TCGA-BF-AAP6-01Z-00-DX1.EFF1D6E1-CDBC-4401-A10...     5860  TCGA_SKCM/FFPE/TCGA-BF-AAP6-01Z-00-DX1.EFF1D6E...
1     TCGA_SKCM       FFPE  TCGA-FS-A1ZU-06Z-00-DX3.0C477EE6-C085-42BE-8BA...     2856  TCGA_SKCM/FFPE/TCGA-FS-A1ZU-06Z-00-DX3.0C477EE...
2     TCGA_SKCM       FFPE  TCGA-D9-A1X3-06Z-00-DX1.17AC16CC-5B22-46B3-B9C...     6236  TCGA_SKCM/FFPE/TCGA-D9-A1X3-06Z-00-DX1.17AC16C...
```

### Download a single TCGA spatial transcriptomics sample

```
local_dir = 'TCGA_data'  # Change the folder path as needed

snapshot_download("nonchev/TCGA_digital_spatial_transcriptomics", 
                  local_dir=local_dir,
                  allow_patterns="TCGA_SKCM/FFPE/TCGA-D9-A3Z3-06Z-00-DX1.C4820632-C64D-4661-94DD-9F27F75519C3.h5ad.gz",
                  repo_type="dataset")
```

```
adata = sc.read_h5ad("path/to/h5ad.gz")
sq.pl.spatial_scatter(adata, 
                      color=["SOX10", "CD37", "COL1A1", "predicted_label"],
                      size=20, img_alpha=0.8, ncols=2)
```
![example](/figures/tcga_example.png)

### Download the entire TCGA digital spatial transcriptomics dataset

```
local_dir = 'TCGA_data'  # Change the folder path as needed

# Note that the full dataset is around 7TB

snapshot_download("nonchev/TCGA_digital_spatial_transcriptomics", 
                  local_dir=local_dir,
                  repo_type="dataset")
```

#### NB: To distinguish in-tissue spots from the background, tiles with a mean RGB value above 200 (near white) were discarded. Additional preprocessing can remove potential image artifacts.

## Papers Citing DeepSpot

<!-- CITATIONS:START -->
1. Xiang Chen, Xiaoyu Liu, Zhiyi Xie, and Min Li "HERO-ST: structure-conditioned spatial propagation for histology-based prediction of spatial gene expression." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.12.08.772224)
2. Fang-Qing Liu, Ling-Shuang Tang, Ying-Rui Chen, Zi-Yu Ning, Chen-Yi Xie, Qing-Ling Zhang, Bao-Xiong Zhuang, and Han Huang "MMDA-BCST: Micro-Scale Searching Multi-Agent Data Augmentation for Biologically Consistent Spatial Transcriptomics Prediction." *arXiv* (2026). [DOI](https://doi.org/10.48550/arxiv.2611.39556)
3. Jia-Rui Ouyang, Yi-Hang Gao, Cheng Jin, Yi-Hui Wang, Ying-Xue Xu, Li Liang, Feng-Tao Zhou, Zhi-Yuan Cai, and Hao Chen "A noise-corrected metric for evaluating spatial transcriptomics predicted from histology." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.11.24.768840)
4. Kalin Nonchev, Yunsu Jang, Stellor Nlandu Khodo, Viktor Hendrik Koelzer, Gunnar Rätsch, and Matthias B. Moor "Virtual spatial transcriptomics links kidney histopathology to disease-associated molecular programs." *medRxiv* (2026). [DOI](https://doi.org/10.64898/2026.11.17.26368273)
5. Till Richter, Eric Zimmermann, James Hall, Fabian Joachim Theis, Srivatsan Raghavan, Peter S. Winter, Ava P. Amini, and Lorin A. Crawford "Multimodal cell foundation models require synergistic integration beyond alignment." *Nature Machine Intelligence* (2026). [DOI](https://doi.org/10.1038/s42256-026-01328-3)
6. Alice Driessen, Emil Malmsten, Steffen Wolf, Bernd Illing, Isinsu Katircioglu, Adriano Martinelli, R. Stahel, S. Peters, E. Felip, Sanjay Popat, K. Homicsko, Raphael Gottardo, Marianna Rapsomaniki, and Fei Tang "HistoTx: Early fusion of H&E images and spatial transcriptomics at varying spatial transcriptomics resolution with self-supervised learning." (2026). [DOI](https://www.semanticscholar.org/paper/c85d1044046be969a7f3a431b0afd8cc9749408a)
7. Zi-Jun Gao, Yi-Jiang Chen, Xiang-De Luo, and Pheng-Ann Heng "CellPlex: Benchmarking Single-Cell Spatial Proteomics Prediction from H&E." *arXiv* (2026). [DOI](https://doi.org/10.48550/arxiv.2611.02506)
8. F. Giraud-Sauveur, Quentin Blampey, Pierre Marza, H. Benkirane, Maria Vakalopoulou, P. Cournède, and S. Christodoulidis "ALHENA, an H&E encoder distilled from transcriptomic foundation models for multi-scale slide analysis." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.10.20.760439)
9. Thomas Batique, Kalin Nonchev, Viktor Hendrik Koelzer, and Gunnar Rätsch "Probabilistic uncertainty in virtual spatial transcriptomics from histology is largely redundant with the predicted mean." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.10.23.760875)
10. Veronica Buttaro, Antonio Pellicani, Annalisa Occhipinti, Claudio Angione, Michelangelo Ceci, and Gianvito Pio "Leveraging Spatial Transcriptomic Through a Heterogeneous Graph-Based Method for Spot-Level Cancer Tissue Classification." *Lecture notes in computer science* (2026). [DOI](https://doi.org/10.1007/978-3-032-41086-3_48)
11. Ulysse McConnell, K. Nonchev, V. Koelzer, and G. Rätsch "Slide-level batch structure limits histology-guided supervision of transcriptomic foundation models." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.09.30.755585)
12. Qing Wang, Si-Pei Gu, Qi-Zhen Lan, Xiao-Qian Jiang, Yi-Jiang Chen, and Qian-Qian Song "Octave: Scale-Resolved Evaluation of Spatial Gene Expression Prediction from Histology." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.09.25.754484)
13. Moritz Schaefer, Zoe Piran, Nils Philipp Walter, Animesh Awasthi, Christoph Bock, J. Leskovec, and Zinaida Good "Transitive Representation Learning Enhances Histopathology Annotation." *International Conference on Machine Learning* (2026). [DOI](https://www.semanticscholar.org/paper/7a1809700fe582d9229f4926d9749a8ddbd8c17f)
14. Zi-Jun Gao, Chun-Bin Gu, Jin-Xi Xiang, Xiang-De Luo, and Pheng-Ann Heng "Towards Scalable Context-Aware Single-Cell Spatial Transcriptomics Prediction from Histology Images." *arXiv.org* (2026). [DOI](https://doi.org/10.48550/arXiv.2609.36429)
15. Hyeongsub Kim, Sihyun Kim, Minyoung Cho, Sanghyun Jo, Minhyeong Lee, and Kyungsu Kim "GeneRAG: A Retrieval-Augmented Framework for Spatially Resolved Gene Expression Prediction." *Lecture notes in computer science* (2026). [DOI](https://doi.org/10.1007/978-3-032-38470-6_48)
16. Shi-Ting Ruan, Xi-Tong Ling, Qi-Ming He, Zi-You Yan, Huai-Tian Yuan, Tian Guan, Ying Xiao, Xu Guan, and Yong-Hong He "SpaFactor: Lightweight Spatial Context-Aware Gene Program Modeling for Histology-to-Transcriptomics Inference." *arXiv.org* (2026). [DOI](https://doi.org/10.48550/arXiv.2609.28563)
17. 葛志广, and Haoyang Cai "CUBE: Multimodal Representation Learning Reveals Biological Structure Across Histomorphology, Spatial Protein Phenotypes, and Transcriptome-Associated Signals." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.09.14.751379)
18. Youngmin Chung, Ji Hun Ha, Andrew H. Song, Cristina Almagro-Pérez, Chaeyoung Seo, Won Jun Suh, Jeong Won Beom, Kyoung Bin Oh, Eytan Ruppin, Faisal Mahmood, and Joo Sang Lee "STP-BENCH: A Unified Systematic Benchmark for Virtual Spatial Transcriptomics from Histopathology Images." *arXiv* (2026). [DOI](https://doi.org/10.48550/arxiv.2609.05956)
19. Hyun-jong Jang, Kwangil Yim, and Sung-Hak Lee "Artificial Intelligence for Molecular Biomarker Identification in Gastrointestinal and Hepatobiliary Cancers." *International Journal of Molecular Sciences* (2026). [DOI](https://doi.org/10.3390/ijms27156969)
20. Zi-Jun Wang, Chong-Yi Yang, Xiao-Ya Tang, En-Zhi Yin, Yu-Xin Yao, Yue-Jun Luo, Jie He, and N. Sun "Trimodal, uncertainty-guided whole-slide framework for genome-scale spatial expression and image-only virtual perturbation in cancer cohorts." *Genome Medicine* (2026). [DOI](https://doi.org/10.1186/s13073-026-01713-y)
21. Sagnik Bhadury, Ashley P. Tsang, Dipankar Ray, K. Lagisetty, and Arvind Rao "Functional Depth Biomarkers Distinguish Lung Squamous Cell Carcinoma from Lung Adenocarcinoma." *Research Square* (2026). [DOI](https://doi.org/10.21203/rs.3.rs-9347794/v1)
22. Marija Pizurica, Eric Zimmermann, Neil A. Tenenholtz, J. Hall, O. Gevaert, A. Amini, L. Crawford, and Kristen A. Severson "JASPR: Joint Spatial Representation learning of histology and spatial genomics for improved virtual genomic screening and clinical prognostication." *arXiv.org* (2026). [DOI](https://doi.org/10.48550/arXiv.2606.28395)
23. Kalin Nonchev, Sebastian Dawo, Karīna Siliņa, Viktor Hendrik Koelzer, and Gunnar Rätsch "DeepSpot-M: a multimodal foundation model for transcriptome-wide virtual spatial transcriptomics from histology." *medRxiv* (2026). [DOI](https://doi.org/10.64898/2026.06.19.26356060)
24. Pantelis R. Vlachas, K. Nonchev, V. Koelzer, and G. Rätsch "Transcriptomics-Conditioned Virtual Tissue Synthesis via Diffusion Transformers." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.05.26.727902)
25. Manuel Tran, R. Gindra, Philipp Putze, Sen-Bai Kang, G. Palla, Tina Kos, C. Falcomatà, Chen Wang, Ruifeng Guo, M. Boxberg, L. Berclaz, L. Lindner, L. Bergmayr, T. Knösel, P. Jurmeister, Frederick Klauschen, K. Homicsko, Raphael Gottardo, Markus Eckstein, C. Matek, Andreas Mock, F. Theis, Dieter Saur, and Ting-Ying Peng "Pan-cancer virtual spatial transcriptomics from routine histology with Phoenix." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.04.25.720812)
26. Ju Dai, Kalin Nonchev, V. Koelzer, and G. Rätsch "Towards Cross-Sample Alignment for Multi-Modal Representation Learning in Spatial Transcriptomics." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.03.02.709002)
27. Benjamin S. Strope, D. Varghese, William Z. Bowie, Stacy Wang, and Qian Zhu "CancerSTFormer enables multi-scale analysis of spot-resolution spatial transcriptomes and dissects gene and immune regulatory responses to targeted therapies." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2025.12.22.696102)
28. Ashley P. Tsang, Santhoshi N. Krishnan, Reva Kulkarni, Sagnik Bhadury, M. P. di Magliano, T. Frankel, and Arvind Rao "Encoding functional edges in graphs to model spatially varying relationships in the tumor microenvironment." *npj Artificial Intelligence* (2026). [DOI](https://doi.org/10.1038/s44387-026-00075-5)
29. Till Richter, Eric Zimmermann, J. Hall, Fabian J. Theis, Srivatsan Raghavan, Peter S. Winter, A. Amini, and L. Crawford "Beyond alignment: synergistic integration is required for multimodal cell foundation models." *bioRxiv* (2026). [DOI](https://doi.org/10.64898/2026.02.23.707420)
30. Alex Beachum, Xue Xiao, Yuansheng Zhou, Qi-Wei Li, Guang-Hua Xiao, and Lin Xu "Advances in predicting omics profiles from imaging data." *Briefings Bioinform.* (2026). [DOI](https://doi.org/10.1093/bib/bbag090)
31. Konstantin Hemker, Andrew H. Song, Cristina Almagro-Pérez, Guillaume Jaume, Sophia Wagner, Anurag Jayant Vaidya, Nikola Simidjievski, Mateja Jamnik, and Faisal Mahmood "Towards Spatial Transcriptomics-driven Pathology Foundation Models." *arXiv* (2026). [DOI](https://doi.org/10.48550/arxiv.2602.14177)
32. Ruby Wood, Yang Hu, Jens Rittscher, and Bin Li "GenST: A Generative Cross-Modal Model for Predicting Spatial Transcriptomics from Histology Images." *Proceedings of Machine Learning Research* (2026). [DOI](https://openalex.org/W7238654119)
33. Frederieke Lohmann, Alberto Valdeolivas, and Jelica Vasiljević "From Gene Expression to Tissue Morphology: Can Generative Models Uncover the Link?." *Proceedings of Machine Learning Research* (2026). [DOI](https://openalex.org/W7238607704)
34. Kexin Xu, Hashem Koohy, and Agne Antanaviciute "Predicting spatial transcriptomics from histology images: Progress, challenges, and directions." *EXO - Beyond the Cell* (2026). [DOI](https://doi.org/10.70401/exo.2026.0020)
35. Kalin Nonchev, Glib Manaiev, V. Koelzer, and G. Rätsch "DeepSpot2Cell: Predicting Virtual Single-Cell Spatial Transcriptomics from H&E images using Spot-Level Supervision." *bioRxiv* (2025). [DOI](https://doi.org/10.1101/2025.09.23.678121)
36. C. Delrue, and M. Speeckaert "Transcriptomic Signatures in IgA Nephropathy: From Renal Tissue to Precision Risk Stratification." *International Journal of Molecular Sciences* (2025). [DOI](https://doi.org/10.3390/ijms262010055)
37. Jonathan Xu, Michelle Jiang, Shunsuke Koga, Nancy R. Zhang, and Zhi Huang "SpatialFinder: a human-in-the-loop vision-language framework for prioritizing high-value regions in spatial transcriptomics." *bioRxiv* (2025). [DOI](https://doi.org/10.3389/fbinf.2026.1746714)
38. Moritz Schaefer, Kalin Nonchev, Animesh Awasthi, Jake Burton, V. Koelzer, G. Rätsch, and Christoph Bock "Molecularly informed analysis of histopathology images using natural language." *bioRxiv* (2025). [DOI](https://doi.org/10.1101/2025.07.14.664402)
39. Arpit Sharma, Shruti S. Raut, Alok Kumar Shukla, Shivani Gupta, Abha Mishra, and Amit Kumar Singh "From tissue architecture to clinical insights: Spatial transcriptomics in solid tumor studies." *Seminars in Oncology* (2025). [DOI](https://doi.org/10.1016/j.seminoncol.2025.152389)
40. Sushant Patkar, T. Rosean, Palak Patel, Stephanie A. Harmon, Peter L. Choyke, Tamara Jamaspishvili, and B. Turkbey "Towards interpretable molecular and spatial analysis of the tumor microenvironment from digital histopathology images with HistoTME-v2." *bioRxiv* (2025). [DOI](https://doi.org/10.1101/2025.06.11.658673)
<!-- CITATIONS:END -->

*This list is automatically updated weekly via [GitHub Actions](.github/workflows/update-citations.yml) using the [Semantic Scholar](https://www.semanticscholar.org/), [OpenAlex](https://openalex.org/) and [OpenCitations](https://opencitations.net/) APIs.*

## Related Projects

- [AESTETIK](https://github.com/ratschlab/aestetik) — AutoEncoder for learning multi-modal spatial transcriptomics representations. Powers cross-sample integration in DeepSpot.
- [DeepSpot2Cell](https://github.com/ratschlab/DeepSpot2Cell) — Predicts virtual single-cell spatial transcriptomics from H&E images using spot-level supervision. Presented at NeurIPS 2025 Imageomics.
- [DeepSpot-M](https://github.com/ratschlab/DeepSpotM) — Multimodal foundation model for transcriptome-wide virtual spatial transcriptomics from H&E images. Represents genes as queryable embeddings, so it spans the protein-coding transcriptome including genes unseen during training.

## Citation

In case you found our work useful, please consider citing us:

```
@article{nonchev2025deepspot,
  title={DeepSpot: Leveraging Spatial Context for Enhanced Spatial Transcriptomics Prediction from H\&E Images},
  author={Nonchev, Kalin and Dawo, Sebastian and Silina, Karina and Moch, Holger and Andani, Sonali and Tumor Profiler Consortium and Koelzer, Viktor H and Raetsch, Gunnar},
  journal={medRxiv},
  pages={2025--02},
  year={2025},
  publisher={Cold Spring Harbor Laboratory Press}
}
```


The code for reproducing the paper results can be found [here](https://github.com/ratschlab/he2st).

## Contact

In case, you have questions, please get in touch with [Kalin Nonchev](https://bmi.inf.ethz.ch/people/person/kalin-nonchev).

#### NB: Computational data analysis was performed at Leonhard Med (https://sis.id.ethz.ch/services/sensitiveresearchdata/) secure trusted research environment at ETH Zurich. Our pipeline aligns with the specific cluster requirements and resources.
