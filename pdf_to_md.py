
import os
import torch
import fitz
import time
from PIL import Image
from transformers import AutoModel, AutoTokenizer

# ==================== 配置 ====================

MODEL_PATH = "deepseek-ai/DeepSeek-OCR"

PDF_PATH = "./bbb.pdf"
OUTPUT_PATH = "./output.md"

# PDF 渲染分辨率
PDF_DPI = 200

# OCR 提示词
PROMPT = "<image>\n<|grounding|>Convert the document to markdown."

# T4 使用 float16
DTYPE = torch.float16

# =================================================


def load_model():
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


def pdf_to_images(pdf_path):
    print(f"正在读取 PDF: {pdf_path}")

    doc = fitz.open(pdf_path)
    images = []

    zoom = PDF_DPI / 72
    matrix = fitz.Matrix(zoom, zoom)

    for page_index, page in enumerate(doc):
        pix = page.get_pixmap(
            matrix=matrix,
            colorspace=fitz.csRGB,
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        images.append(image)
        print(f"PDF 页面转换完成: {page_index + 1}/{len(doc)}")

    doc.close()
    return images



def recognize_page(image, tokenizer, model, page_number):
    print(f"正在识别第 {page_number} 页...")

    os.makedirs("./ocr_temp", exist_ok=True)

    image_path = f"./ocr_temp/page_{page_number}.png"
    image.save(image_path)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    result = model.infer(
        tokenizer,
        prompt=PROMPT,
        image_file=image_path,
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
        raise RuntimeError(f"模型没有返回文本，实际返回：{type(result)}")

    token_count = len(
        tokenizer.encode(result, add_special_tokens=False)
    )

    speed = token_count / elapsed if elapsed > 0 else 0

    print(f"第 {page_number} 页识别完成")
    print(f"Tokens: {token_count}")
    print(f"耗时: {elapsed:.2f}s")
    print(f"速度: {speed:.2f} tokens/s")

    return result
def main():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"找不到 PDF 文件: {PDF_PATH}")

    tokenizer, model = load_model()

    images = pdf_to_images(PDF_PATH)

    os.makedirs("./ocr_temp", exist_ok=True)

    results = []

    for index, image in enumerate(images):
        try:
            text = recognize_page(
                image,
                tokenizer,
                model,
                index + 1
            )

            results.append(
                f"<!-- Page {index + 1} -->\n\n{text}"
            )

            # 每页完成后立即保存，防止中断丢失进度
            with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                f.write("\n\n".join(results))

            print(f"第 {index + 1} 页识别完成")

        except Exception as e:
            print(f"第 {index + 1} 页识别失败: {e}")
            results.append(
                f"<!-- Page {index + 1}: OCR FAILED -->"
            )

    print(f"\n识别结束，结果保存至: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
