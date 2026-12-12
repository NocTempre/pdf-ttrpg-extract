"""Whether the NVIDIA card does work for both programs that use it: PyTorch (Docling) and ONNX Runtime (OCR).

Each is made to compute something, since a card that is seen can still have no code built for it. Exits 0 when
both work and 1 otherwise, saying what each answered. Reads no book.
"""

import sys
import time


def torch_works() -> str:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"PyTorch {torch.__version__} sees no card")
    x = torch.rand(1, 3, 256, 256, device="cuda")
    torch.nn.functional.conv2d(x, torch.rand(8, 3, 3, 3, device="cuda")).sum().item()
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    return f"PyTorch {torch.__version__} on {torch.cuda.get_device_name(0)}, {total:.1f} GB"


def ocr_works() -> str:
    from PIL import Image, ImageDraw

    from ttrpg_extract import ocr

    page = Image.new("RGB", (1200, 400), "white")
    ImageDraw.Draw(page).text((60, 120), "Vorl 12", fill="black", font_size=120)
    engine = ocr.Rapid(cuda=True)
    engine(page)  # the first call loads and warms up
    began = time.monotonic()
    read = " ".join(line.text for line in engine(page))
    if "12" not in read:
        raise RuntimeError(f"OCR ran on the card and read {read!r} for a line that says 'Vorl 12'")
    return f"OCR on the card, {time.monotonic() - began:.2f} s for a test line"


def main() -> int:
    failed = False
    for name, check in (("PyTorch", torch_works), ("OCR", ocr_works)):
        try:
            print("ok    ", check())
        except Exception as error:  # whatever is missing is the answer
            failed = True
            print("FAILED", f"{name}: {type(error).__name__}: {error}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
