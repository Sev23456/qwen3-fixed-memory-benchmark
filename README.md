# Qwen3 Fixed-Memory Benchmark

Скрипты для сравнения Qwen3-4B-Base FP16 и Qwen3-14B-Base IQ4_XS по perplexity, расходу видеопамяти и задержке.

## Подготовка

Нужны Windows, NVIDIA GPU, Python 3.11 или новее и команда nvidia-smi.

1. Скачайте [Qwen3-4B-Base.f16.gguf](https://huggingface.co/mradermacher/Qwen3-4B-Base-GGUF/blob/main/Qwen3-4B-Base.f16.gguf) и [Qwen3-14B-Base.IQ4_XS.gguf](https://huggingface.co/mradermacher/Qwen3-14B-Base-GGUF/blob/main/Qwen3-14B-Base.IQ4_XS.gguf) в корень репозитория.
2. Распакуйте Windows-сборку [llama.cpp b9360](https://github.com/ggml-org/llama.cpp/releases/tag/b9360) для CUDA 13.1 и архив с библиотеками CUDA в папку bin.
3. Распакуйте [WikiText-2 Raw v1](https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip) в папку data. Тестовый файл должен находиться по пути data/wikitext-2-raw/wiki.test.raw.

## Запуск из корня репозитория

```powershell
python run_benchmark.py --phase ppl
python run_benchmark.py --phase bench
python summarize_benchmark.py
```

Фаза smoke проверяет запуск на трёх окнах для каждой модели. Фаза ppl считает perplexity по полным окнам тестового файла. Фаза bench измеряет задержку на прогретых запусках.

Исходные измерения записываются в raw, сводные — в summary.json и qwen3_fixed_memory_results.csv. Повторный запуск обновляет соответствующие файлы.
