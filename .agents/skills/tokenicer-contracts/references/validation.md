<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai, Qubitium, and contributors
SPDX-License-Identifier: Apache-2.0 -->

# Validation commands

```bash
# unit, accuracy, fuzz, ABI
PYTHONPATH=. python -m pytest tests -q --ignore=tests/test_loop_models.py

# native memory safety (Linux)
mkdir -p /tmp/asan
PYINC=$(python -c "import sysconfig;print(sysconfig.get_paths()['include'])")
PYPCRINC=$(python -c "import pcre,os;print(os.path.join(os.path.dirname(pcre.__file__),'include'))")
cc -O1 -g -fPIC -shared -std=c11 -fsanitize=address \
  -I"$PYINC" -Itokenicer/_native -Itokenicer/include -I"$PYPCRINC" \
  tokenicer/_native/*.c -o /tmp/asan/_toknicer.so -pthread
LD_PRELOAD=$(cc -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=0 \
  TOKENICER_NATIVE_MODULE=/tmp/asan/_toknicer.so \
  python -m pytest tests/test_native_engine.py tests/test_fuzz_native.py -q

# style
python -m ruff check tokenicer tests benchmarks
python -m ruff format --check tokenicer tests benchmarks
```
