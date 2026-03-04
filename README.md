# CodonMamba

**A Bidirectional Mamba Pretrained Model for Codon-Level mRNA Modeling and Controllable CDS Generation**

CodonMamba is a codon-level masked language model built on a parameter-efficient **bidirectional Mamba (BiMamba)** architecture. Pretrained on ~10 million coding sequences (CDSs) from 1,544 phylogenetically diverse organisms, CodonMamba supports both **mRNA property prediction** and **synonymous CDS generation** with dual constraints.

<p align="center">
  <img src="assets/overview.png" width="90%" alt="CodonMamba Overview"/>
</p>

---

## Highlights

- **BiMamba architecture** — Bidirectional state space model with shared projection weights; captures full-sequence contextual dependencies with linear-time complexity and only 71M parameters.
- **Broad phylogenetic coverage** — Pretrained on ~10M CDSs spanning 1,544 species across bacteria, archaea, fungi, plants, invertebrates, and vertebrates.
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
| CodonMamba-71M | 71M        | ~10M CDSs, 1,544 species | [HuggingFace](https://huggingface.co/xxx/CodonMamba) |


---

## Quick Start

### 1. Sequence Representation Extraction

Extract codon-level embeddings for downstream tasks:

python extract_embedding.py --fasta_file input.fasta --output out_embedding.npz

### 2. Synonymous CDS Generation

Generate optimized synonymous coding sequences for a target protein:

set cai_beta = 0.0 and run python cds_generation.py

### 3. Generation with Host-Specific Codon Usage Bias


# Generate with dual constraints: hard + soft (human codon usage)
set cai_beta = 2.0 and run python cds_generation.py


## Citation

If you find CodonMamba useful in your research, please cite:

```bibtex
@article{codonmamba2025,
  title={CodonMamba: A Bidirectional Mamba Pretrained Model for Codon-Level mRNA Modeling and Controllable CDS Generation},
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

We thank the developers of [Mamba](https://github.com/state-spaces/mamba) for the state space model implementation. Pretraining data were collected from [NCBI RefSeq](https://www.ncbi.nlm.nih.gov/refseq/) and [Ensembl](https://www.ensembl.org/).
