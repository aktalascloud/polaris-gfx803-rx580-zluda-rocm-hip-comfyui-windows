# Polaris AI Toolkit · RX 580 / gfx803 · Windows x64

[Скачать / Download v0.4.11](https://github.com/aktalascloud/polaris-gfx803-rx580-zluda-rocm-hip-comfyui-windows/releases/tag/v0.4.11) · [English](#english) · [Результаты / Results](tests/results.json) · [Патчи и лицензии / Patches and licenses](patches/README.md)

**PyTorch 2.2.1+cu118 · ZLUDA 3.9.6 ROCm5 · HIP SDK 5.7.1 · rocBLAS gfx803 · ComfyUI 0.13.0**

## Русский

Онлайн-установщик для RX 580. Нужны драйвер AMD с `amdhip64.dll`, интернет и около 20 ГиБ. Драйвер не меняется. Модели в архив не входят.

1. Скачайте **Setup ZIP** и **.sha256**. Проверьте хеш в PowerShell командой ниже.
2. Распакуйте в короткий путь ASCII с правом записи. Запустите **Install.cmd**, выберите ComfyUI (Enter) и прочтите условия. Зависимости загрузятся в новую папку `runtime`.
3. В ней запустите **Check-Zluda.cmd --torch** для проверки GPU без моделей, затем **Start-ComfyUI.cmd** для [ComfyUI](http://127.0.0.1:8188).

Используйте доверенные веса. [Torch 2.2.1 устарел](patches/README.md#issue-2--kernel-launch-and-gemm), FP8/FP4 через Comfy Kitchen недоступны.

## English

Online setup for RX 580. Requires an AMD driver with `amdhip64.dll`, internet and about 20 GiB. Setup leaves the driver unchanged. Models are separate.

1. Download the **Setup ZIP** and **.sha256**. Check the hash in PowerShell below.
2. Extract to a short writable ASCII path. Run **Install.cmd**, press Enter for ComfyUI and review the terms. Setup downloads dependencies into a new `runtime` directory.
3. In that folder, run **Check-Zluda.cmd --torch** to test the GPU without models, then **Start-ComfyUI.cmd** for [ComfyUI](http://127.0.0.1:8188).

Use trusted weights. [Torch 2.2.1 is outdated](patches/README.md#issue-2--kernel-launch-and-gemm) and lacks Comfy Kitchen FP8/FP4 support.

## SHA-256 · PowerShell

~~~powershell
$zip = 'Polaris-gfx803-Windows-Setup-v0.4.11.zip'
$expected = ((Get-Content "$zip.sha256" -Raw -ErrorAction Stop) -split '\s+')[0]
if ((Get-FileHash $zip -ErrorAction Stop).Hash -ne $expected) { throw 'SHA-256 mismatch' }
'SHA-256 OK'
~~~

## Проверки / Checks

**v0.4.11** · [Упаковка / Packaging](tools/package_source.py) · [Тест / Test](tests/test_toolkit.py)

Повторная упаковка распакованных исходников даёт идентичный ZIP в той же среде Python и zlib.

Repacking the extracted source yields an identical ZIP with the same Python and zlib environment.

~~~powershell
python -B tests/test_toolkit.py
~~~

**v0.4.11 · RX 580 2048SP** · [Запись от 20.12.2026 / Test record](https://github.com/aktalascloud/polaris-gfx803-rx580-zluda-rocm-hip-comfyui-windows/blob/v0.4.11/tests/results.json#L1574-L1636)

| Тест / Test | Результат / Result |
|---|---|
| [VAE](tests/check-vae.py) | CPU — 96 точных совпадений / exact tile matches · 20 свёрток / convolutions · 4 имитации нехватки памяти / simulated OOM retries |
| [GrowMask](tests/check-grow-mask.py) | CPU — 677 совпадений / matches. Квадрат, радиус 32 / Square, radius 32 — 32 → 6 итераций / rounds |
| [CUDA + GEMM](tools/check_torch.py) | Сумма / Sum 90. Макс. ошибка относительно CPU / Max absolute error vs CPU — FP32 0.00004578, FP16 0.01899 |
| [Small-GEMM](tests/check-gemm.py) · [Контракты / Contracts](tests/check-gemm-contracts.py) | 276 численных проверок / numerical cases + 32 проверки API / API checks |
| [Сэмплеры / Samplers](tests/check-sampling.py) · [Conditioning](tests/check-conditioning.py) | CPU — 28 точных совпадений / exact matches, 16 разбиений / splits, 140 conditioning |
| ComfyUI | Small-GEMM · `VAEDecodeTiled` · `/api/jobs` HTTP 200 |

Генерацию, её скорость и полную установку с нуля в этих проверках не оценивали.

These checks did not cover generation, throughput or a full clean install.

## Опции / Options

| Флаг / Flag | По выбору / Opt-in |
|---|---|
| `-WithSmallGemmPatch` | Исправление малых матричных произведений / Tiny FP32 GEMM fix |
| `-WithTorchDirectML` | Отдельная среда / Isolated Torch DirectML |
| `-WithoutComfyUI` | Только движки / Backends only |

[Установка / Setup](tools/Install.ps1) · [Версии / Pins](profiles/) · [Запуск / Launchers](launchers/) · [Тесты / Tests](tests/) · [Откат / Rollback](patches/README.md) · [GPL-3.0-only](LICENSE)
