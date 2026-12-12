# libFuzzer harness

`fuzz_encoder.c` drives the published C ABI with arbitrary bytes: one
document, then a two-document batch split at an arbitrary offset, then a
decode of whatever came back. It is built against the same JIT-compiled
`_toknicer` module users load, so it fuzzes the shipping code path.

Build the module first, then link the harness against it:

```sh
python -c "import tokenicer; tokenicer.abi()"   # builds the JIT module
MODULE=$(python -c "import tokenicer.engines._jit as j, tokenicer.engines.config as c, os; print(j.native(c.EngineConfig()).__file__)")

clang -g -O1 -fsanitize=fuzzer,address,undefined \
    -I tokenicer/include \
    tests/fuzz/fuzz_encoder.c \
    "$MODULE" -o fuzz_encoder

./fuzz_encoder -max_total_time=300 -max_len=65536
```

`fuzz_sentencepiece.c` covers the ABI v3 SentencePiece entries the same way.
Each input builds a processor from a fixed vocabulary (with byte fallback,
user-defined, unused and control pieces) and a charsmap that is either taken
from the input or a valid built-in charsmap with one byte flipped, then runs
`sp_normalize`, `sp_encode`, `sp_segment` and `sp_decode`, including a decode
of the text read as raw ids. The comment at the top of the file describes the
input layout. Its init function is `tokenicer_fuzz_sp_init(api)`.

```sh
clang -g -O1 -fsanitize=fuzzer,address,undefined \
    -I tokenicer/include \
    tests/fuzz/fuzz_sentencepiece.c \
    "$MODULE" -o fuzz_sentencepiece
```

`tests/test_fuzz_native.py` compiles the same harness into a CPython driver and
runs deterministic inputs through it in CI, checking that most of them reach
encoding.

The harness calls `tokenicer_fuzz_init(api)` with the table from the module
capsule; a thin driver can fetch it with `PyCapsule_GetPointer` on
`tokenicer.abi()`, or you can link the harness into a small Python extension
that does the same. Any sanitizer report is a bug: the engine must reject
malformed input with an error code, never touch memory out of bounds.
