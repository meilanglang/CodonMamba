import os
from argparse import Namespace
from utils.config.mamba_config import *
from generation import generate_sequence
from load_model import load_pretrained_model
from utils.codon_table import AA_TO_CODONS
from Bio import SeqIO
from utils.config.mamba_config import *
from pathlib import Path

def translate_mrna_to_protein(
    mrna: str,
    frame: int = 0,
    stop_at_stop: bool = False,
    require_start_codon: bool = False,
    keep_terminator: bool = True,
) -> str:
    """
    Translate an mRNA sequence into a protein (one-letter amino-acid code).

    Parameters
    ----------
    mrna : str
        mRNA sequence (A/U/C/G or DNA-like A/T/C/G). Case-insensitive.
        Any character outside A/U/T/C/G will break codon lookup.
    frame : int, optional
        Reading frame (0, 1 or 2). Default is 0.
    stop_at_stop : bool, optional
        If True, stop translation when the first stop codon (UAA/UAG/UGA) is
        encountered. If False, skip stop codons and continue scanning.
    require_start_codon : bool, optional
        If True, translation starts from the first AUG in the given frame;
        codons before that AUG are ignored. If no AUG is found, returns "".
    keep_terminator : bool, optional
        If True and a stop codon is encountered, append '*' to the output
        sequence. If False, do not include '*' in the output.

    Returns
    -------
    str
        Protein sequence in one-letter amino acid codes (e.g. "MKT...").
        May be an empty string if no valid translation is found.
    """
    if frame not in (0, 1, 2):
        raise ValueError("frame must be 0, 1, or 2")

    # Normalize to RNA: uppercase and replace T with U
    seq = mrna.upper().replace('T', 'U')

    # Optionally start at the first AUG in the chosen frame
    start_idx = frame
    if require_start_codon:
        i = frame
        found = False
        while i + 3 <= len(seq):
            codon = seq[i:i + 3]
            if codon == 'AUG':
                start_idx = i
                found = True
                break
            i += 3
        if not found:
            # No start codon found in this frame
            return ""

    protein = []
    i = start_idx
    while i + 3 <= len(seq):
        codon = seq[i:i + 3]
        aa = RNA_CODON_TABLE.get(codon, None)

        # Unknown codon (e.g. contains N); stop translation
        if aa is None:
            break

        # Handle stop codon
        if aa == '*':
            if keep_terminator:
                protein.append('*')
            if stop_at_stop:
                break
            else:
                # Skip this codon and continue scanning
                i += 3
                continue

        protein.append(aa)
        i += 3

    return ''.join(protein)


def load_fasta(fasta_file: str):
    """
    Load RNA sequences from a FASTA file.

    Parameters
    ----------
    fasta_file : str
        Path to the FASTA file.

    Returns
    -------
    list[list[str, str]]
        A list of [rna_id, rna_seq] pairs.
    """
    protein_ids = []
    with open(fasta_file, 'r') as f:
        for r in SeqIO.parse(f, "fasta"):
            protein_id = r.id
            protein_seq = str(r.seq)
            protein_ids.append([protein_id, protein_seq])

    print("Number of proteins:", len(protein_ids))
    return protein_ids


def generate_mrna(model, rna_vocab, protein_id: str, protein_seq: str, outdir_root: str):
    """
    Run GEMORNA-style generation for a single (protein_id, protein_seq) with one or more
    decoding strategies and write outputs to separate subdirectories.

    Currently implemented:
      - greedy: standard greedy decoding

    If you want to re-enable additional strategies (unbiased, biased, beam),
    you can add them back to the METHODS list below.
    """
    # Target amino-acid sequence translated from the input mRNA.
    # This keeps the leading M (if present) to match typical usage.
    #aa_seq = translate_mrna_to_protein(rna_seq)

    # Common generation parameters (can be tuned as needed)
    base_kwargs = dict(
        prompt=None,
        aa_seq=protein_seq,
        genlen=len(protein_seq),
        temperature=1.0,
        repetition_penalty=1.0,
        topp=0.9,          # Used for sampling-based methods; ignored by greedy
        topk=0.0,
        minp=0.0,
        promptlen=1,
        outdir=outdir_root,
        batch=1,
        protein_condition=None,   # Not used in this setting
        model_name="CodonMamba_Base",
        beam_size=8,
        beam_candidates_per_pos=3,
        bias_alpha=None,
        bias_e_power=None,
        mask_predict_steps=12,
        codon_usage_table_path = "./tables/codon_usage_table/human_codon_usage_w.csv",
        cai_beta = 0.0,#2.5, #2.0,#1.5,#1.5,
        cai_top_n = None,
        cai_min_w = None, 
        log_path ="./logs/gen_log.csv",
        run_tag = "beta2.0",
    )

    # If you want more methods, extend this list.
    METHODS = [
        (
            "greedy",
            {
                "sampling_method": "greedy",
                "topp": 0.0,
                "topk": 1,
                "temperature": 1.0,
            },
        ),
    ]

    for label, overrides in METHODS:
        # Each method uses its own subdirectory under outdir_root
        method_outdir = os.path.join(outdir_root, f"codonmamba_{label}")
        os.makedirs(method_outdir, exist_ok=True)

        # Merge base parameters with method-specific overrides
        kw = dict(base_kwargs)
        kw.update(overrides)

        kw["outdir"] = method_outdir
        kw["sampling_method"] = overrides.get("sampling_method")
        kw["temperature"] = overrides.get("temperature", base_kwargs["temperature"])
        kw["topp"] = overrides.get("topp", base_kwargs["topp"])
        kw["topk"] = overrides.get("topk", base_kwargs["topk"])
        kw["bias_alpha"] = overrides.get("bias_alpha", base_kwargs["bias_alpha"])
        kw["bias_e_power"] = overrides.get("bias_e_power", base_kwargs["bias_e_power"])
        kw["beam_size"] = overrides.get("beam_size", base_kwargs["beam_size"])
        kw["beam_candidates_per_pos"] = overrides.get(
            "beam_candidates_per_pos",
            base_kwargs["beam_candidates_per_pos"],
        )

        args = Namespace(**kw)

        # generate_sequence is expected to handle writing outputs based on rna_id
        _ = generate_sequence(model, rna_vocab, AA_TO_CODONS, protein_id, args)


def main():
    current_directory = Path(__file__).parent.absolute()
    parent_dir = current_directory.parent
    model_path = os.path.join(current_directory, "checkpoints/codonmamba_weights.ckpt")
    print("Project root:", parent_dir)
    data_path = os.path.join(current_directory, "test_data")
    outpath = os.path.join(current_directory,"results")

    outdir = os.path.join(outpath, "mamba_generated")
    fasta_file = os.path.join(data_path, "test_protein.fasta")

    os.makedirs(outdir, exist_ok=True)

    protein_ids = load_fasta(fasta_file)

    # Load model and vocabulary once and reuse them for all sequences
    rna_vocab, model = load_pretrained_model(model_path)

    for idx, (protein_id, protein_seq) in enumerate(protein_ids, start=1):
        print(f"[{idx}/{len(protein_ids)}] Generating for {protein_id} ...")
        generate_mrna(model, rna_vocab, protein_id, protein_seq, outdir)

    print("Generation finished for all sequences.")


if __name__ == "__main__":
    main()
