# SPDX-FileCopyrightText: 2016 Google Inc.
# SPDX-License-Identifier: Apache-2.0
"""SentencePiece wire schema from google/sentencepiece (sentencepiece_model.proto).

The serialized FileDescriptorProto is copied from SentencePiece 0.2.3's
generated module. A private pool allows upstream and Tokenicer to load
different schema revisions side by side.
"""

from google.protobuf.descriptor_pool import DescriptorPool
from google.protobuf.message_factory import GetMessageClass

_SCHEMA = (
    b'\n\x19sentencepiece_model.proto\x12\rsentencepiece"\xe9\x0c\n\x0bTrainerSpec\x12\r\n\x05in'
    b'put\x18\x01 \x03(\t\x12\x14\n\x0cinput_format\x18\x07 \x01(\t\x12\x14\n\x0cmodel_prefix\x18\x02 \x01(\t\x12A\n\nmodel_t'
    b'ype\x18\x03 \x01(\x0e2$.sentencepiece.TrainerSpec.ModelType:\x07UNIGRAM\x12\x18\n\nvoca'
    b"b_size\x18\x04 \x01(\x05:\x048000\x12'\n\x12character_coverage\x18\n \x01(\x02:\x0b0.999499977\x12\x1e\n\x13i"
    b'nput_sentence_size\x18\x0b \x01(\x04:\x010\x12$\n\x16shuffle_input_sentence\x18\x13 \x01(\x08:\x04tru'
    b'e\x12(\n\x17seed_sentencepiece_size\x18\x0e \x01(\x05:\x071000000\x12\x1e\n\x10shrinking_factor\x18'
    b'\x0f \x01(\x02:\x040.75\x12!\n\x13max_sentence_length\x18\x12 \x01(\x05:\x044192\x12\x17\n\x0bnum_threads\x18\x10 '
    b'\x01(\x05:\x0216\x12\x1d\n\x12num_sub_iterations\x18\x11 \x01(\x05:\x012\x12$\n\x18max_sentencepiece_leng'
    b'th\x18\x14 \x01(\x05:\x0216\x12%\n\x17split_by_unicode_script\x18\x15 \x01(\x08:\x04true\x12\x1d\n\x0fsplit_by_'
    b'number\x18\x17 \x01(\x08:\x04true\x12!\n\x13split_by_whitespace\x18\x16 \x01(\x08:\x04true\x12)\n\x1atreat_w'
    b'hitespace_as_suffix\x18\x18 \x01(\x08:\x05false\x12+\n\x1callow_whitespace_only_pieces'
    b'\x18\x1a \x01(\x08:\x05false\x12\x1b\n\x0csplit_digits\x18\x19 \x01(\x08:\x05false\x12#\n\x19pretokenization_de'
    b'limiter\x185 \x01(\t:\x00\x12\x17\n\x0fcontrol_symbols\x18\x1e \x03(\t\x12\x1c\n\x14user_defined_symbols'
    b'\x18\x1f \x03(\t\x12\x16\n\x0erequired_chars\x18$ \x01(\t\x12\x1c\n\rbyte_fallback\x18# \x01(\x08:\x05false\x12+\n\x1d'
    b'vocabulary_output_piece_score\x18  \x01(\x08:\x04true\x12\x1e\n\x10hard_vocab_limit\x18! '
    b'\x01(\x08:\x04true\x12\x1c\n\ruse_all_vocab\x18" \x01(\x08:\x05false\x12\x11\n\x06unk_id\x18( \x01(\x05:\x010\x12\x11\n\x06bo'
    b's_id\x18) \x01(\x05:\x011\x12\x11\n\x06eos_id\x18* \x01(\x05:\x012\x12\x12\n\x06pad_id\x18+ \x01(\x05:\x02-1\x12\x18\n\tunk_piec'
    b'e\x18- \x01(\t:\x05<unk>\x12\x16\n\tbos_piece\x18. \x01(\t:\x03<s>\x12\x17\n\teos_piece\x18/ \x01(\t:\x04</s>\x12'
    b'\x18\n\tpad_piece\x180 \x01(\t:\x05<pad>\x12\x1a\n\x0bunk_surface\x18, \x01(\t:\x05 \xe2\x81\x87 \x12"\n\x18seed_se'
    b'ntencepieces_file\x186 \x01(\t:\x00\x12&\n\x17auto_character_coverage\x187 \x01(\x08:\x05fals'
    b'e\x12\x1b\n\x0faccept_language\x18\x05 \x03(\tB\x02\x18\x01\x12$\n\x15self_test_sample_size\x18\x06 \x01(\x05:\x010'
    b'B\x02\x18\x01\x12 \n\x14mining_sentence_size\x18\x0c \x01(\x05B\x02\x18\x01\x12"\n\x16training_sentence_size'
    b'\x18\r \x01(\x05B\x02\x18\x01\x12/\n\x1ctrain_extremely_large_corpus\x181 \x01(\x08:\x05falseB\x02\x18\x01\x12.\n\x1be'
    b'nable_differential_privacy\x182 \x01(\x08:\x05falseB\x02\x18\x01\x12/\n differential_priv'
    b"acy_noise_level\x183 \x01(\x02:\x010B\x02\x18\x01\x126\n'differential_privacy_clipping_th"
    b'reshold\x184 \x01(\x04:\x010B\x02\x18\x01"5\n\tModelType\x12\x0b\n\x07UNIGRAM\x10\x01\x12\x07\n\x03BPE\x10\x02\x12\x08\n\x04WORD\x10'
    b'\x03\x12\x08\n\x04CHAR\x10\x04*\t\x08\xc8\x01\x10\x80\x80\x80\x80\x02"\xd1\x01\n\x0eNormalizerSpec\x12\x0c\n\x04name\x18\x01 \x01(\t\x12\x1c\n\x14preco'
    b'mpiled_charsmap\x18\x02 \x01(\x0c\x12\x1e\n\x10add_dummy_prefix\x18\x03 \x01(\x08:\x04true\x12&\n\x18remove_'
    b'extra_whitespaces\x18\x04 \x01(\x08:\x04true\x12 \n\x12escape_whitespaces\x18\x05 \x01(\x08:\x04true\x12'
    b'\x1e\n\x16normalization_rule_tsv\x18\x06 \x01(\t*\t\x08\xc8\x01\x10\x80\x80\x80\x80\x02"\xcf\x03\n\nModelProto\x127\n\x06pie'
    b"ces\x18\x01 \x03(\x0b2'.sentencepiece.ModelProto.SentencePiece\x120\n\x0ctrainer_sp"
    b'ec\x18\x02 \x01(\x0b2\x1a.sentencepiece.TrainerSpec\x126\n\x0fnormalizer_spec\x18\x03 \x01(\x0b2\x1d.'
    b'sentencepiece.NormalizerSpec\x128\n\x11denormalizer_spec\x18\x05 \x01(\x0b2\x1d.senten'
    b'cepiece.NormalizerSpec\x1a\xd2\x01\n\rSentencePiece\x12\r\n\x05piece\x18\x01 \x01(\t\x12\r\n\x05score'
    b'\x18\x02 \x01(\x02\x12B\n\x04type\x18\x03 \x01(\x0e2,.sentencepiece.ModelProto.SentencePiece.Ty'
    b'pe:\x06NORMAL"T\n\x04Type\x12\n\n\x06NORMAL\x10\x01\x12\x0b\n\x07UNKNOWN\x10\x02\x12\x0b\n\x07CONTROL\x10\x03\x12\x10\n\x0cUSER'
    b'_DEFINED\x10\x04\x12\x08\n\x04BYTE\x10\x06\x12\n\n\x06UNUSED\x10\x05*\t\x08\xc8\x01\x10\x80\x80\x80\x80\x02*\t\x08\xc8\x01\x10\x80\x80\x80\x80\x02J\x04\x08\x04\x10\x05B\x02H\x03'
)

DESCRIPTOR = DescriptorPool().AddSerializedFile(_SCHEMA)
ModelProto = GetMessageClass(DESCRIPTOR.message_types_by_name["ModelProto"])
TrainerSpec = GetMessageClass(DESCRIPTOR.message_types_by_name["TrainerSpec"])
NormalizerSpec = GetMessageClass(DESCRIPTOR.message_types_by_name["NormalizerSpec"])
SentencePiece = GetMessageClass(ModelProto.DESCRIPTOR.nested_types_by_name["SentencePiece"])
NORMAL = SentencePiece.NORMAL
UNKNOWN = SentencePiece.UNKNOWN
CONTROL = SentencePiece.CONTROL
USER_DEFINED = SentencePiece.USER_DEFINED
UNUSED = SentencePiece.UNUSED
BYTE = SentencePiece.BYTE
