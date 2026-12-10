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

The harness calls `tokenicer_fuzz_init(api)` with the table from the module
capsule; a thin driver can fetch it with `PyCapsule_GetPointer` on
`tokenicer.abi()`, or you can link the harness into a small Python extension
that does the same. Any sanitizer report is a bug: the engine must reject
malformed input with an error code, never touch memory out of bounds.
