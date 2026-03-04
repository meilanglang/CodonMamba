from typing import Dict, Optional, Union, Sequence
import torch
import tape
import transformers
import numpy as np
from copy import copy,deepcopy
import logging
from .align import MSA
import utils.data_alphabet

logger = logging.getLogger(__name__)


class Vocab(object):
    def __init__(
        self,
        tokens: Dict[str, int],
        bos_token: str = "<cls>",
        eos_token: str = "<sep>",
        unk_token: Optional[str] = None,
        pad_token: str = "<pad>",
        mask_token: Optional[str] = None,
        prepend_bos: bool = True,
        append_eos: bool = True,
    ):
        if prepend_bos and bos_token not in tokens:
            raise KeyError(f"bos token '{bos_token}' not in input tokens.")
        if append_eos and eos_token not in tokens:
            raise KeyError(f"eos token '{eos_token}' not in input tokens.")
        if unk_token is not None and unk_token not in tokens:
            raise KeyError(f"unk token '{unk_token}' not in input tokens.")
        if pad_token not in tokens:
            raise KeyError(f"pad token '{pad_token}' not in input tokens.")
        if mask_token is not None and mask_token not in tokens:
            raise KeyError(f"mask token '{mask_token}' not in input tokens.")

        # prevent modifications to original dictionary from having an effect.
        tokens = copy(tokens)
        for tok in list(tokens.keys()):
            if len(tok) > 3 and tok not in {
                bos_token,
                eos_token,
                unk_token,
                mask_token,
                pad_token,
            }:
                logger.warning(f"Vocab contains non-special token of length > 1: {tok}")


        self.tokens_to_idx = tokens
        self.tokens = list(tokens.keys())
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.unk_token = unk_token
        self.mask_token = mask_token
        self.pad_token = pad_token
        self.prepend_bos = prepend_bos
        self.append_eos = append_eos

        self.bos_idx = tokens[bos_token]
        self.eos_idx = tokens[eos_token]
        self.pad_idx = tokens[pad_token]

        self.allow_unknown = unk_token is not None
        if unk_token is not None:
            self.unk_idx = tokens[unk_token]

        self.allow_mask = mask_token is not None
        if mask_token is not None:
            self.mask_idx = tokens[mask_token]

    def index(self, token: str) -> int:
        return self.tokens_to_idx[token]

    def token(self, index: int) -> str:
        return self.tokens[index]

    def __len__(self):
        return len(self.tokens)

    def __repr__(self) -> str:
        return f"Vocab({self.to_dict()})"

    def to_dict(self) -> Dict[str, int]:
        return copy(self.tokens_to_idx)

    def _convert_uint8_array(self, array: np.ndarray) -> np.ndarray:
        assert array.dtype in (np.dtype("S1"), np.uint8)
        array = array.view(np.uint8)
        locs = np.digitize(array, self.uint8_symbols, right=True)
        indices = self.numpy_indices[locs.reshape(-1)].reshape(locs.shape)
        return indices


    def list_indices(self,sequence:list) -> np.ndarray:
        #sequence = [self.tokens_to_idx.get(i) for i in sequence]
        #return sequence
        #return list(map(self.tokens_to_idx.get, sequence)) # use map
        #tokens = deepcopy(self.tokens)
        #sequence = [self.unk_token if seq not in tokens else seq  for seq in sequence]
        #print(sequence)
        #for seq in sequence:
        #    if seq not in self.tokens:
        #       print("seqc",seq)
        sequence = np.array(sequence)
        indices = np.vectorize(self.tokens_to_idx.get)(sequence)
        return indices

    def add_special_tokens(self, array: np.ndarray) -> np.ndarray:
        pad_widths = [(0, 0)] * (array.ndim - 1) + [
            (int(self.prepend_bos), int(self.append_eos))
        ]
        return np.pad(
            array,
            pad_widths,
            constant_values=[(self.bos_idx, self.eos_idx)],
        )
    def replace_unknow(self,sequence,unk_token,tokens):
        return [unk_token if seq not in tokens else seq for seq in sequence]

    def encode_array(self, sequence: list) -> np.ndarray:
        #return self.add_special_tokens(self._convert_uint8_array(array))
        sequence = self.replace_unknow(sequence, self.unk_token, self.tokens)
        sequence = self.list_indices(sequence)
        return self.add_special_tokens(sequence)

    def encode_kmer_sequence(self, sequence: list) -> np.ndarray:
        # print("arry seq",np.array(sequence).shape)
        return self.encode_array(sequence)

    def encode_single_sequence(self, sequence: str) -> np.ndarray:
        return self.encode_array(np.array(list(sequence), dtype="|S1"))

    def encode_batched_sequences(self, sequences: Sequence[str]) -> np.ndarray:
        batch_size = len(sequences)
        max_seqlen = max(len(seq) for seq in sequences)
        extra_token_pad = int(self.prepend_bos) + int(self.append_eos)
        indices = np.full(
            (batch_size, max_seqlen + extra_token_pad), fill_value=self.pad_idx
        )

        for i, seq in enumerate(sequences):
            encoded = self.encode_single_sequence(seq)
            indices[i, : len(encoded)] = encoded
        return indices

    def decode_single_sequence(self, array: np.ndarray) -> str:
        return "".join(self.token(idx) for idx in array)

    def encode(self, inputs: Union[str, list, Sequence[str], np.ndarray, MSA]) -> np.ndarray:
        if isinstance(inputs, str):
            return self.encode_single_sequence(inputs)
        elif isinstance(inputs, list):
            return self.encode_kmer_sequence(inputs)
        elif isinstance(inputs, Sequence):
            return self.encode_batched_sequences(inputs)
        elif isinstance(inputs, np.ndarray):
            return self.encode_array(inputs)
        elif isinstance(inputs, MSA):
            return self.encode_array(inputs.array)
        else:
            raise TypeError(f"Unknown input type {type(inputs)}")

    def decode(
        self, tokens: Union[np.ndarray, torch.Tensor]
    ) -> Union[str, Sequence[str]]:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.cpu().numpy()

        if tokens.ndim == 1:
            return self.decode_single_sequence(tokens)
        elif tokens.ndim == 2:
            return [self.decode_single_sequence(toks) for toks in tokens]
        elif tokens.ndim == 3:
            assert tokens.shape[0] == 1, "Cannot decode w/ batch size > 1"
            tokens = tokens[0]
            return self.decode(tokens)
        else:
            raise ValueError("Too many dimensions!")

    @classmethod
    def from_esm_alphabet(cls, alphabet: utils.data_alphabet.data.Alphabet, vocab_dict=None) -> "Vocab":
        if not vocab_dict:
            vocab_dict = alphabet.tok_to_idx
        return cls(
            tokens=vocab_dict,
            bos_token="<cls>",
            eos_token="<eos>",
            unk_token="<unk>",
            pad_token="<pad>",
            mask_token="<mask>",
            prepend_bos=alphabet.prepend_bos,
            append_eos=alphabet.append_eos,
        )

    @classmethod
    def from_tape_tokenizer(cls, tokenizer: tape.tokenizers.TAPETokenizer) -> "Vocab":
        if "<unk>" in tokenizer.vocab:
            unk_token: Optional[str] = "<unk>"
        elif "X" in tokenizer.vocab:
            unk_token = "X"
        else:
            unk_token = None

        return cls(
            tokens=tokenizer.vocab,
            bos_token=tokenizer.start_token,
            eos_token=tokenizer.stop_token,
            unk_token=unk_token,
            pad_token="<pad>",
            mask_token=tokenizer.mask_token,
            prepend_bos=True,
            append_eos=True,
        )

    @classmethod
    def from_huggingface_tokenizer(
        cls, tokenizer: transformers.tokenization_utils_base.PreTrainedTokenizerBase
    ) -> "Vocab":
        return cls(
            tokens=tokenizer.get_vocab(),
            bos_token=tokenizer.cls_token,
            eos_token=tokenizer.sep_token,
            unk_token=tokenizer.unk_token,
            pad_token=tokenizer.pad_token,
            mask_token=tokenizer.mask_token,
            prepend_bos=tokenizer.cls_token is not None,
            append_eos=tokenizer.sep_token is not None,
        )

