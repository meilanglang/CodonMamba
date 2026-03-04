from typing import (
    List,
    Any,
)
from pathlib import Path
import re
from Bio import SeqIO
from utils.evo.typed import PathLike
import torch
from utils.evo.tokenization import Vocab
class CollatableDataset(torch.utils.data.Dataset):
    def collater(self, batch: List[Any]) -> Any:
        try:
            return torch.stack(batch, 0)
        except Exception:
            return batch


class CollatableVocabDataset(CollatableDataset):
    def __init__(self, vocab: Vocab, *args, **kwargs):
        super().__init__(*args, **kwargs)  # type: ignore
        self.vocab = vocab


class CodonMambaDataset(CollatableVocabDataset):
    def __init__(
            self,
            data_path: PathLike,
            vocab: Vocab,
    ):
        super().__init__(vocab)

        self.maxlen: int = 1024 * 3
        self.step: int = 3
        self.kmer_len: int = 3

        self.vocab = vocab
        self.data_path = Path(data_path)
        self.seqs = self.readfasta(self.data_path)

    def __len__(self) -> int:
        #return len(self.rna_idx)
        return len(self.seqs)

    def __getitem__(self, index):
        assert 0 <= index < len(self.seqs), f"out of index：{index}"

        mRNA = self.seqs[index]
        rna_id = mRNA[0]
        seq = mRNA[1]
        seq = seq.replace("T","U")
        kmer_list = self.kmer_split(str(seq))
        seq = self.vocab.encode(kmer_list)
        #for autoregressive LM, we need to add bos and eos token.
        input_tokens = torch.from_numpy(seq)
        return rna_id,input_tokens

    def readfasta(self, filename):
        seqs = []
        temp = SeqIO.parse(filename, 'fasta')
        for item in temp:
            rna_id = item.id
            seq = str(item.seq)
            #print(seq)
            seq = seq[:self.maxlen]
            seq = seq.upper().replace("T", "U")
            seq = re.sub(r"[^AUCGN]", "N", seq)
            if len(seq) < self.kmer_len or len(seq) % 3 != 0:
                print("seq len not e to 3 times")
                print(len(seq))
                print(rna_id)
                continue
            seqs.append((rna_id,seq))
        return seqs

    def kmer_split(self, seq):
        return [
            seq[j: j + self.kmer_len]
            for j in range(0, len(seq) - self.kmer_len + 1, self.step)]