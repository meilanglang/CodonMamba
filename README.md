# CodonMamba

**CodonMamba: Towards a Foundation Model for Programmable mRNA Design**

CodonMamba is a codon-level masked language model built on a parameter-efficient **bidirectional Mamba (BiMamba)** architecture. Pretrained on ~10 million coding sequences (CDSs) from 1,544 phylogenetically diverse organisms, CodonMamba supports both **mRNA property prediction** and **synonymous CDS generation** with dual constraints.

<p align="center">
  <img src="assets/overview.png" width="90%" alt="CodonMamba Overview"/>
</p>

---

## Highlights

- **BiMamba architecture** — Bidirectional state space model with shared projection weights; captures full-sequence contextual dependencies with linear-time complexity and only 71M parameters.
- **Broad phylogenetic coverage** — Pretrained on ~9M CDSs spanning 1,544 species across bacteria, archaea, fungi, plants, invertebrates, and vertebrates.
- **12 downstream prediction tasks** — Achieves best or second-best performance on all 12 mRNA-related tasks (ranking first on 10), outperforming existing codon-level, nucleic acid, and protein foundation models under a unified frozen-backbone probing protocol.
- **Dual-constraint CDS generation** — Generates diverse synonymous coding sequences via iterative masked infilling with: (1) hard constraints (synonym-aware logit masking) that guarantee protein identity preservation, and (2) optional soft constraints (host-specific codon usage bias) for organism-specific adaptation — both applied at inference time without retraining.
- **Multi-objective optimization** — Generated sequences show coordinated improvements across CAI, GC content, MFE, and sequence naturalness while maintaining near-zero translational risk features.

---

## Installation

We recommend running CodonMamba on Linux systems with CUDA-enabled GPUs.

### From source

```bash
git clone https://github.com/meilanglang/CodonMamba.git
cd CodonMamba
conda env create -f environment.yaml
conda activate codonmamba
```

### Dependencies

```
python>=3.10
torch==2.3.0
mamba-ssm==2.2.6.post3
causal-conv1d==1.5.3.post1
numpy=1.24.4
pandas==1.5.3
biopython==1.83
scikit-learn==1.3.2
```

---

## Model Checkpoints

| Model          | Parameters | Pretraining Data         | Download                                             |
| -------------- | ---------- | ------------------------ | ---------------------------------------------------- |
| CodonMamba-71M | 71M        | ~9M CDSs, 1,544 organism | [HuggingFace](https://huggingface.co/langmei/CodonMamba) |


---

## Quick Start

### 1. Sequence Representation Extraction

Extract codon-level embeddings for downstream tasks:

python extract_embedding.py --fasta_file input.fasta --output out_embedding.npz

### 2. Coding Sequence Generation or Optimazation with synonymous masking 

Generate optimized synonymous coding sequences for a target protein:

set raw_beta = 0.0 in cds_generation.py file
python cds_generation.py

### 3. Coding Sequence Generation or Optimazaition with Host-Specific Codon Usage Bias(hard + soft)
set raw_beta = 2.0 ,codon_usage_table_path = "your codon usage table path" in cds_generation.py file
python cds_generation.py

## Related mRNA/Protein/DNA Language Models

| Methods        | Data Type | Context | Token  | Architecture | Pre-train Task | Parameter Size | Weights | Code | Data size |
|----------------|-----------|---------|--------|--------------|----------------|----------------|---------|------|-----------|
| [mRNABERT](https://doi.org/10.1038/s41467-025-65340-8) | mRNA      | 1024    | Codon  | Transformer  | MLM            | 113M           | [HuggingFace](https://huggingface.co/YYLY66/mRNABERT) | [GitHub](https://github.com/yyly6/mRNABERT) | ~18M |
| [codonGPT](https://doi.org/10.1093/nar/gkaf1345) | mRNA      | 1024    | Codon  | Transformer  | NTP            | ~0.34M          | [HuggingFace](https://huggingface.co/naniltx/codonGPT) | [GitHub](https://github.com/NanilTx/codonGPT_pub) | 3.4M |
| [GEMORNA](https://www.science.org/doi/10.1126/science.adr8470) | Codon     | -       | Codon  | Transformer  | NTP            | 4.4M           | [GitHub](https://github.com/RainaBio/GEMORNA) | [GitHub](https://github.com/RainaBio/GEMORNA) | >1M |
| [Helix-mRNA](https://arxiv.org/abs/2502.13785) | mRNA      | 1024    | Base   | Mamba        | NTP            | 5.19M          | [HuggingFace](https://huggingface.co/helical-ai/helix-mRNA) | [GitHub](https://github.com/helicalAI/helical) | 27M |
| [CodonBERT](https://www.genome.org/cgi/doi/10.1101/gr.278870.123) | mRNA      | 512     | Codon  | Transformer  | MLM/STP        | 87M            | [GitHub](https://github.com/Sanofi-Public/CodonBert) | [GitHub](https://github.com/Sanofi-Public/CodonBert) | 10M |
| [CaLM](https://doi.org/10.1038/s42256-024-00791-0) | mRNA      | 1024    | Codon  | Transformer  | MLM            | 87M            | [CaLM](http://opig.stats.ox.ac.uk/data/downloads/calm_weights.pkl) | [GitHub](https://github.com/oxpig/CaLM) | 10M |
| [CodonTransformer](https://doi.org/10.1038/s41467-025-58588-7) | Codon     | 2048    | Codon  | Transformer  | MLM            | 90M            | [HuggingFace](https://huggingface.co/adibvafa/CodonTransformer) | [GitHub](https://github.com/Adibvafa/CodonTransformer) | 1M |
| [SpliceBERT](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11009468/) | pre-mRNA  | 1024    | Base   | Transformer  | MLM            | 20M            | [Zenodo](https://doi.org/10.5281/zenodo.7995778) | [GitHub](https://github.com/biomed-AI/SpliceBERT) | 2M |
| [ESM2](https://www.science.org/doi/10.1126/science.ade2574) | Protein   | 1024    | AA     | Transformer  | MLM            | 650M           | [GitHub](https://github.com/facebookresearch/esm) | [GitHub](https://github.com/facebookresearch/esm) | 250M |
| [mRNAFM](https://arxiv.org/abs/2204.00300) | RNA      | 1024    | Base   | Transformer  | MLM            | 239M           | [HuggingFace](https://huggingface.co/cuhkaih/rnafm/tree/main) | [GitHub](https://github.com/ml4bio/RNA-FM) | 40M |
| [NT](https://www.nature.com/articles/s41592-024-02523-z) | DNA       | 6-12K   | 6-mer  | Transformer  | MLM            | 50M-2.5B       | [HuggingFace](https://huggingface.co/collections/InstaDeepAI/nucleotide-transformer-65099cdde13f96230f2e592) | [GitHub](https://github.com/instadeepai/nucleotide-transformer) | 174B |

## Contact

For questions, feedback, or collaboration inquiries, please contact: xiaolinli@ieee.org or yc48617@connect.um.edu.mo

## Citation

If you find CodonMamba useful in your research, please cite:

```bibtex
@article{codonmamba2025,
  title={CodonMamba: Towards a Foundation Model for Programmable mRNA Design},
  author={xxx},
  journal={xxx},
  year={2025}
}
```
---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgments

We thank the developers of [Mamba](https://github.com/state-spaces/mamba) for the state space model implementation.

