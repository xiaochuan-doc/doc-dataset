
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

# Hugging Face 中的 PDF 文件名
# 可以填写仓库中的相对路径
PDF_FILES = [
    "26李林880题-试题册（数一）.pdf",
]

# DeepSeek-OCR 模型
MODEL_PATH = "deepseek-ai/DeepSeek-OCR"

# Hugging Face Token
# 如果仓库公开，可以保持 None
HF_TOKEN = None

# 输出目录
DATA_DIR = Path("./data")
IMAGE_DIR = DATA_DIR / "images"
LABEL_DIR = DATA_DIR / "labels"

# ZIP 输出
ZIP_PATH = Path("./data.zip")

# PDF 渲染分辨率
PDF_DPI = 200

# OCR 提示词
PROMPT = "<image>\nConvert the document to markdown."

# T4 使用 float16
DTYPE = torch.float16

# ============================================================


def load_model():
    """加载 DeepSeek-OCR 模型"""

    print("正在加载模型...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True
    )

    model = AutoModel.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=DTYPE
    )

    model = model.eval().cuda()

    print("模型加载完成")

    return tokenizer, model


def download_pdf(pdf_filename):
    """
    从 Hugging Face 下载指定 PDF。

    pdf_filename:
        Hugging Face 仓库中的文件路径
    """

    print(f"\n正在从 Hugging Face 下载: {pdf_filename}")

    pdf_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=pdf_filename,
        repo_type=HF_REPO_TYPE,
        token=HF_TOKEN
    )

    print(f"下载完成: {pdf_path}")

    return pdf_path


def render_page(page):
    """将 PDF 页面渲染为灰度图片"""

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


def recognize_page(image, tokenizer, model, image_path, page_number):
    """识别单页图片"""

    print(f"正在识别第 {page_number} 页...")

    if torch.cuda.is_available():
        torch.cuda.synchronize()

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

    if torch.cuda.is_available():
        torch.cuda.synchronize()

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

    return result


def process_pdf(pdf_filename, tokenizer, model):
    """
    处理一个 Hugging Face PDF。

    1. 下载 PDF
    2. 渲染每一页
    3. 灰度化并保存图片
    4. OCR 生成 Markdown 标签
    """

    pdf_path = download_pdf(pdf_filename)

    # 使用 PDF 文件名作为数据集文件名前缀
    pdf_name = Path(pdf_filename).stem

    print(f"\n开始处理 PDF: {pdf_name}")

    doc = fitz.open(pdf_path)

    total_pages = len(doc)

    print(f"总页数: {total_pages}")

    success_count = 0
    failed_pages = []

    for index, page in enumerate(doc):

        page_number = index + 1

        # 文件名
        filename = f"{pdf_name}_page_{page_number:04d}"

        image_path = IMAGE_DIR / f"{filename}.png"
        label_path = LABEL_DIR / f"{filename}.md"

        try:

            # ----------------------------------------
            # 1. PDF 页面渲染为灰度图
            # ----------------------------------------

            image = render_page(page)

            image.save(
                image_path,
                format="PNG"
            )

            print(
                f"[{page_number}/{total_pages}] "
                f"图片保存: {image_path}"
            )

            # ----------------------------------------
            # 2. OCR 识别
            # ----------------------------------------

            result = recognize_page(
                image,
                tokenizer,
                model,
                image_path,
                page_number
            )

            # ----------------------------------------
            # 3. 保存 Markdown 标签
            # ----------------------------------------

            with open(
                label_path,
                "w",
                encoding="utf-8"
            ) as f:

                f.write(result)

            print(f"标签保存: {label_path}")

            success_count += 1

            # 释放图片内存
            del image

        except Exception as e:

            print(
                f"第 {page_number} 页处理失败: {e}"
            )

            failed_pages.append(page_number)

    doc.close()

    print(f"\nPDF 处理完成: {pdf_name}")
    print(f"总页数: {total_pages}")
    print(f"成功: {success_count}")
    print(f"失败: {len(failed_pages)}")

    if failed_pages:
        print(f"失败页码: {failed_pages}")

    return success_count, failed_pages


def create_zip():
    """将整个 data 文件夹打包为 ZIP"""

    print("\n正在打包数据集...")

    with zipfile.ZipFile(
        ZIP_PATH,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6
    ) as zip_file:

        for file_path in DATA_DIR.rglob("*"):

            if file_path.is_file():

                # 保留 data/images 和 data/labels 目录结构
                arcname = file_path.relative_to(
                    DATA_DIR.parent
                )

                zip_file.write(
                    file_path,
                    arcname
                )

    print(f"数据集打包完成: {ZIP_PATH.resolve()}")
    print(
        f"ZIP 大小: "
        f"{ZIP_PATH.stat().st_size / 1024 / 1024:.2f} MB"
    )


def main():

    # 创建目录
    IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    LABEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    os.makedirs(
        "./ocr_temp",
        exist_ok=True
    )

    # 加载模型一次
    tokenizer, model = load_model()

    total_success = 0
    total_failed = 0

    # 逐个处理指定的 PDF
    for pdf_filename in PDF_FILES:

        success, failed = process_pdf(
            pdf_filename,
            tokenizer,
            model
        )

        total_success += success
        total_failed += len(failed)

    # 所有 PDF 处理结束后统一打包
    create_zip()

    print("\n========== 全部任务完成 ==========")
    print(f"成功页面: {total_success}")
    print(f"失败页面: {total_failed}")
    print(f"图片目录: {IMAGE_DIR}")
    print(f"标签目录: {LABEL_DIR}")
    print(f"数据集压缩包: {ZIP_PATH}")


if __name__ == "__main__":
    main()
