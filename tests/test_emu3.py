# SPDX-License-Identifier: Apache-2.0
import base64
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from tokenicer import Encoding, EngineConfig, Tokenicer
from tokenicer.emu3 import Emu3Tokenizer


def test_checkpoint_and_saved_emu3_use_original_ids(tmp_path):
    source = tmp_path / "original"
    source.mkdir()
    (source / "emu3.tiktoken").write_bytes(
        b"".join(base64.b64encode(bytes([i])) + b" " + str(i).encode() + b"\n" for i in range(256))
    )
    visual = ["<|image token|>", "<|image start|>", "<|image end|>"]
    visual.extend(f"<|visual token {i:06}|>" for i in range(32768))
    (source / "emu3_vision_tokens.txt").write_text("\n".join(visual))
    metadata = {"tokenizer_class": "Emu3Tokenizer", "bos_token": "<|extra_203|>", "eos_token": "<|extra_204|>",
                "pad_token": "<|endoftext|>", "auto_map": {"AutoTokenizer": ["unused.CustomTokenizer", None]}}
    (source / "tokenizer_config.json").write_text(json.dumps(metadata))
    (source / "config.json").write_text(json.dumps({"model_type": "Emu3", "pad_token_id": 151643,
                                                   "auto_map": {"AutoConfig": "unused.CustomConfig"}}))
    (source / "unused.py").write_text("raise AssertionError('checkpoint Python was executed')")
    tokenizer = Tokenicer.load(str(tmp_path), subfolder="original", trust_remote_code=True)
    assert isinstance(tokenizer.tokenizer, Emu3Tokenizer)
    sample = "x<|visual token 000000|><|visual token 032767|>e\u0301"
    ids = [120, 151854, 184621, 195, 169]
    assert tokenizer.encode(sample) == ids
    assert tokenizer.decode(ids) == sample[:-2] + "é"
    assert tokenizer.decode(ids, skip_special_tokens=True) == "xé"
    assert tokenizer.bos_token_id == 151849
    assert tokenizer.vocab_size == 184622
    saved = tmp_path / "saved"
    tokenizer.save_pretrained(saved)
    assert Tokenicer.load(str(saved)).encode(sample) == ids


@pytest.mark.parametrize("jit", [False, True])
def test_large_special_vocabulary_overlaps_and_threaded_reads(jit):
    specials = {f"«{i:07}»": 256 + i for i in range(32000)}
    specials.update({"か": 32256, "かab": 32257})
    engine = Encoding("large", pat_str="(?s:.)", mergeable_ranks={bytes([i]): i for i in range(256)},
                      special_tokens=specials, engine_config=EngineConfig(jit=jit))
    sample = "a«0031999»かab!"
    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(lambda _: engine.encode(sample, allowed_special="all"), range(20)))
    assert outputs == [[97, 32255, 32257, 33]] * 20
    with pytest.raises(ValueError, match="disallowed special token"):
        engine.encode(sample, disallowed_special=frozenset(specials))
    assert engine.encode(sample, allowed_special={"かab"}, disallowed_special=())[-2:] == [32257, 33]
