"""Exact token-index loading in linear time for the existing pure-Python vocab backend.

The inherited fallback rebuilds all dictionary entries after each of ~60k
consecutive inserts. Build the same ordered token list once, then assert exact
equality to the complete official token:index JSON. No neural equation, input
value, token ordering, binning, RNG, checkpoint or feature dimension changes.
"""
from crisp_scgpt_import import load_native_scgpt as _load


def load_native_scgpt():
    embed_data=_load()
    from scgpt.tokenizer.gene_tokenizer import GeneVocab
    from scgpt.tokenizer.vocab_compat import Vocab, BuiltinVocab
    assert Vocab is BuiltinVocab, 'Only the known pure-Python fallback is handled'
    def exact_from_dict(cls,token2idx,default_token='<pad>'):
        ordered=sorted(token2idx.items(),key=lambda pair:pair[1])
        assert [i for _,i in ordered]==list(range(len(ordered)))
        vocab=cls([],default_token=None)
        vocab._init_from_tokens([token for token,_ in ordered])
        assert vocab.get_stoi()==token2idx, 'Every official token ID must be identical'
        if default_token is not None and default_token in vocab:vocab.set_default_token(default_token)
        return vocab
    GeneVocab.from_dict=classmethod(exact_from_dict)
    return embed_data
