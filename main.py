
import os
import time
import zipfile
from pathlib import Path

import torch
import fitz

from PIL import Image
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer


# ============================================================
# 配置
# ============================================================

# Hugging Face 仓库
HF_REPO_ID = "xiaochuan-dev/raw-pdf"
HF_REPO_TYPE = "dataset"

# PDF 文件
PDF_FILES = [
    "26李林880题-试题册（数一）.pdf",
]

# DeepSeek-OCR
MODEL_PATH = "deepseek-ai/DeepSeek-OCR"

# Hugging Face Token
HF_TOKEN = None

# 多 GPU 分配策略
# auto: 自动分配
# balanced: 尽量均匀分配到多张 GPU
DEVICE_MAP = "auto"

# 数据集目录
DATA_DIR = Path("./data")
IMAGE_DIR = DATA_DIR / "images"
LABEL_DIR = DATA_DIR / "labels"

# ZIP
ZIP_PATH = Path("./data.zip")

# PDF 渲染 DPI
PDF_DPI = 200

# OCR 提示词
PROMPT = "<image>\nConvert the document to markdown."

# 模型精度
DTYPE = torch.float16

# ============================================================


def print_gpu_info():
    """显示 GPU 信息"""

    if not torch.cuda.is_available():
        raise RuntimeError("没有检测到可用的 CUDA GPU")

    gpu_count = torch.cuda.device_count()

    print("\n========== GPU 信息 ==========")
    print(f"GPU 数量: {gpu_count}")

    for i in range(gpu_count):

        props = torch.cuda.get_device_properties(i)

        total_memory = props.total_memory / 1024**3

        print(f"\nGPU {i}: {props.name}")
        print(f"显存: {total_memory:.2f} GB")

    print("==============================\n")


def cuda_synchronize():
    """同步所有 GPU，确保计时准确"""

    if torch.cuda.is_available():

        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


def print_gpu_memory():
    """显示各 GPU 当前显存占用"""

    for i in range(torch.cuda.device_count()):

        allocated = torch.cuda.memory_allocated(i) / 1024**3
        reserved = torch.cuda.memory_reserved(i) / 1024**3

        print(
            f"GPU {i}: "
            f"已分配 {allocated:.2f} GB | "
            f"已保留 {reserved:.2f} GB"
        )


def load_model():
    """加载 DeepSeek-OCR，支持多 GPU 模型切分"""

    print("正在加载模型...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True
    )

    model = AutoModel.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=DTYPE,
        device_map=DEVICE_MAP,
        low_cpu_mem_usage=True,
        offload_folder="./model_offload"
    )

    # 注意：使用 device_map 后不能再调用 .cuda()
    model = model.eval()

    print("\n模型加载完成")
    print(f"分配策略: {DEVICE_MAP}")

    # 显示模型实际分配情况
    if hasattr(model, "hf_device_map"):

        print("\n模型设备分配:")

        for name, device in model.hf_device_map.items():
            print(f"{name}: {device}")

    print("\n当前显存占用:")
    print_gpu_memory()

    return tokenizer, model


def download_pdf(pdf_filename):
    """从 Hugging Face 下载 PDF"""

    print(f"\n正在下载: {pdf_filename}")

    pdf_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=pdf_filename,
        repo_type=HF_REPO_TYPE,
        token=HF_TOKEN
    )

    print(f"下载完成: {pdf_path}")

    return pdf_path


def render_page(page):
    """PDF 页面渲染为灰度图片"""

    zoom = PDF_DPI / 72

    matrix = fitz.Matrix(zoom, zoom)

    pix = page.get_pixmap(
        matrix=matrix,
        colorspace=fitz.csGRAY,
        alpha=False
    )

    image = Image.frombytes(
        "L",
        (pix.width, pix.height),
        pix.samples
    )

    return image


def recognize_page(
    image,
    tokenizer,
    model,
    image_path,
    page_number
):
    """识别单页"""

    print(f"\n正在识别第 {page_number} 页...")

    cuda_synchronize()

    start_time = time.perf_counter()

    result = model.infer(
        tokenizer,
        prompt=PROMPT,
        image_file=str(image_path),
        output_path="./ocr_temp",
        base_size=1024,
        image_size=640,
        crop_mode=True,
        save_results=False,
        eval_mode=True
    )

    cuda_synchronize()

    elapsed = time.perf_counter() - start_time

    if not isinstance(result, str):
        raise RuntimeError(
            f"模型没有返回文本，实际返回：{type(result)}"
        )

    token_count = len(
        tokenizer.encode(
            result,
            add_special_tokens=False
        )
    )

    speed = token_count / elapsed if elapsed > 0 else 0

    print(f"第 {page_number} 页识别完成")
    print(f"Tokens: {token_count}")
    print(f"耗时: {elapsed:.2f}s")
    print(f"速度: {speed:.2f} tokens/s")

    print_gpu_memory()

    return result


def process_pdf(pdf_filename, tokenizer, model):
    """处理一个 PDF"""

    pdf_path = download_pdf(pdf_filename)

    pdf_name = Path(pdf_filename).stem

    print(f"\n========== 开始处理 {pdf_name} ==========")

    doc = fitz.open(pdf_path)

    total_pages = len(doc)

    print(f"总页数: {total_pages}")

    success_count = 0
    failed_pages = []

    try:

        for index, page in enumerate(doc):

            page_number = index + 1

            filename = f"{pdf_name}_page_{page_number:04d}"

            image_path = IMAGE_DIR / f"{filename}.png"
            label_path = LABEL_DIR / f"{filename}.md"

            try:

                # 1. PDF 渲染
                image = render_page(page)

                # 2. 保存灰度图片
                image.save(
                    image_path,
                    format="PNG"
                )

                print(
                    f"[{page_number}/{total_pages}] "
                    f"图片保存: {image_path}"
                )

                # 3. OCR
                result = recognize_page(
                    image,
                    tokenizer,
                    model,
                    image_path,
                    page_number
                )

                # 4. 保存 Markdown
                with open(
                    label_path,
                    "w",
                    encoding="utf-8"
                ) as f:

                    f.write(result)

                print(f"标签保存: {label_path}")

                success_count += 1

                del image

            except Exception as e:

                print(
                    f"第 {page_number} 页处理失败: {e}"
                )

                failed_pages.append(page_number)

    finally:

        doc.close()

    print(f"\n========== {pdf_name} 处理结束 ==========")
    print(f"总页数: {total_pages}")
    print(f"成功: {success_count}")
    print(f"失败: {len(failed_pages)}")

    if failed_pages:
        print(f"失败页码: {failed_pages}")

    return success_count, failed_pages


def create_zip():
    """打包 data 文件夹"""

    print("\n正在打包数据集...")

    with zipfile.ZipFile(
        ZIP_PATH,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6
    ) as zip_file:

        for file_path in DATA_DIR.rglob("*"):

            if file_path.is_file():

                arcname = file_path.relative_to(
                    DATA_DIR.parent
                )

                zip_file.write(
                    file_path,
                    arcname
                )

    print(f"\n打包完成: {ZIP_PATH.resolve()}")

    print(
        f"ZIP 大小: "
        f"{ZIP_PATH.stat().st_size / 1024 / 1024:.2f} MB"
    )


def main():

    # 1. 检查 GPU
    print_gpu_info()

    # 2. 创建目录
    IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    LABEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    Path("./ocr_temp").mkdir(
        parents=True,
        exist_ok=True
    )

    # 3. 加载模型一次
    tokenizer, model = load_model()

    total_success = 0
    total_failed = 0

    # 4. 逐个处理 PDF
    for pdf_filename in PDF_FILES:

        success, failed = process_pdf(
            pdf_filename,
            tokenizer,
            model
        )

        total_success += success
        total_failed += len(failed)

    # 5. 打包
    create_zip()

    print("\n========== 全部任务完成 ==========")
    print(f"成功页面: {total_success}")
    print(f"失败页面: {total_failed}")
    print(f"图片目录: {IMAGE_DIR}")
    print(f"标签目录: {LABEL_DIR}")
    print(f"压缩包: {ZIP_PATH}")

    print("\n最终 GPU 显存占用:")
    print_gpu_memory()


if __name__ == "__main__":
    main()
