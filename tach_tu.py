"""Dựng tokenizer đúng cho ViSoBERT.

Tệp từ vựng của ViSoBERT là SentencePiece kiểu BPE, nhưng AutoTokenizer (đã thử với
transformers 5.27.1) dựng nó theo kiểu Unigram nên tách từ sai mà không báo lỗi.
Ở đây ta dựng lại theo kiểu BPE, giữ nguyên mã số từ mà mô hình đã học.
"""

import re
import unicodedata

from huggingface_hub import hf_hub_download
from sentencepiece import sentencepiece_model_pb2 as sp_pb2
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

MO_HINH_GOC = "uitnlp/visobert"
DO_DAI_TOI_DA = 256


def chuan_hoa(text: str) -> str:
    """Đưa chữ có dấu về cùng một dạng Unicode và gộp khoảng trắng."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def tao_tokenizer() -> PreTrainedTokenizerFast:
    proto = sp_pb2.ModelProto()
    with open(hf_hub_download(MO_HINH_GOC, "sentencepiece.bpe.model"), "rb") as f:
        proto.ParseFromString(f.read())
    if proto.trainer_spec.model_type != sp_pb2.TrainerSpec.BPE:
        raise ValueError("Tệp từ vựng không phải kiểu BPE, cần xem lại cách dựng tokenizer.")

    # Bốn mã đầu theo quy ước XLM-RoBERTa, các từ còn lại lệch 1 so với SentencePiece.
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    tu = [p.piece for p in proto.pieces]
    for i, piece in enumerate(tu[3:], start=3):
        vocab[piece] = i + 1

    merges = []
    for piece in sorted(tu[3:], key=lambda p: vocab[p]):
        cap = [(piece[:k], piece[k:]) for k in range(1, len(piece))]
        cap = [(a, b) for a, b in cap if a in vocab and b in vocab]
        merges += sorted(cap, key=lambda c: (vocab[c[0]], vocab[c[1]]))

    tok = Tokenizer(models.BPE(vocab, merges, unk_token="<unk>", fuse_unk=True))
    buoc = [normalizers.Strip(), normalizers.Replace(Regex(r"\s+"), " ")]
    if proto.normalizer_spec.precompiled_charsmap:
        buoc.insert(0, normalizers.Precompiled(proto.normalizer_spec.precompiled_charsmap))
    tok.normalizer = normalizers.Sequence(buoc)
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    tok.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> </s> $B </s>",
        special_tokens=[("<s>", 0), ("</s>", 2)],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>",
        eos_token="</s>",
        cls_token="<s>",
        sep_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        mask_token="<mask>",
        model_max_length=DO_DAI_TOI_DA,
        model_input_names=["input_ids", "attention_mask"],
    )
