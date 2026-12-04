import os
from pathlib import Path

BASE_DIR = Path.cwd()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import time
import zipfile

import fitz
from PIL import Image
from huggingface_hub import hf_hub_download, snapshot_download
from vllm import LLM, SamplingParams
from vllm.model_executor.models.deepseek_ocr import NGramPerReqLogitsProcessor


# ============================================================
# 配置
# ============================================================

PDF_REPO = "xiaochuan-dev/raw-pdf"
PDF_FILENAME = "26李林880题-试题册（数一）.pdf"

MODEL_ID = "deepseek-ai/DeepSeek-OCR"
MODEL_DIR = BASE_DIR / "models" / "DeepSeek-OCR"

PDF_DPI = 200
PROMPT = "<image>\n<|grounding|>Convert the document to markdown."

# vLLM 参数
GPU_MEM_UTIL = 0.90     # 显存占比，OOM 就调低
MAX_NUM_SEQS = 16       # 并发序列数，显存够可以加大到 32
MAX_TOKENS = 6144
CHUNK_SIZE = 32         # 每批提交的页数，每批结束就落盘，方便续跑

RESUME = True

# 清洗相关
IMAGE_PLACEHOLDER = "![](image)"   # 图片区域的占位符，可自行修改
SAVE_RAW = True                    # 是否另存清洗前的原始输出（用于检查）

DATA_DIR = BASE_DIR / "data"
IMAGE_DIR = DATA_DIR / "images"
LABEL_DIR = DATA_DIR / "labels"
RAW_DIR = BASE_DIR / "raw"         # 不在 data 下，不会进 zip
ZIP_PATH = BASE_DIR / "data.zip"


# ============================================================
# 输出清洗：删除 <|ref|> / <|det|> 等标签
# ============================================================

# <|ref|>类别<|/ref|><|det|>[[x1,y1,x2,y2], ...]<|/det|>
REF_DET_PATTERN = re.compile(
    r"<\|ref\|>(.*?)<\|/ref\|>\s*<\|det\|>.*?<\|/det\|>",
    re.DOTALL,
)

# 句子结束符（官方 token 用的是全角竖线）
EOS_PATTERN = re.compile(r"<[｜|]end▁of▁sentence[｜|]>")

# 被 max_tokens 截断时可能留下的不完整标签
TRUNCATED_TAIL_PATTERN = re.compile(r"<\|(?:ref|det)\|>[^\n]*\Z")

# 兜底：任何残留的单个标签
STRAY_TAG_PATTERN = re.compile(r"<\|/?(?:ref|det)\|>")


def clean_output(text):
    if not text:
        return ""

    text = EOS_PATTERN.sub("", text)

    # 图片区域换成占位符，其余类别只删标签、保留后面的正文
    def repl(match):
        label = match.group(1).strip()
        return IMAGE_PLACEHOLDER if label == "image" else ""

    text = REF_DET_PATTERN.sub(repl, text)

    text = TRUNCATED_TAIL_PATTERN.sub("", text)
    text = STRAY_TAG_PATTERN.sub("", text)

    # 公式里个别特殊符号替换
    text = text.replace("\\coloneqq", ":=").replace("\\eqqcolon", "=:")

    # 压缩多余空行
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# 下载
# ============================================================

def download_model():
    print("\n========== 下载 OCR 模型 ==========")
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(repo_id=MODEL_ID, local_dir=str(MODEL_DIR))
    print(f"[Model] 模型目录：{path}")
    return str(path)


def download_pdf():
    print("\n========== 下载 PDF ==========")
    pdf_path = hf_hub_download(
        repo_id=PDF_REPO,
        filename=PDF_FILENAME,
        repo_type="dataset",
    )
    print(f"[PDF] 下载完成：{pdf_path}")
    return Path(pdf_path)


# ============================================================
# PDF 转灰度图片
# ============================================================

def label_path_of(pdf_stem, page_num):
    return LABEL_DIR / f"{pdf_stem}_page_{page_num:04d}.md"


def raw_path_of(pdf_stem, page_num):
    return RAW_DIR / f"{pdf_stem}_page_{page_num:04d}.md"


def render_pdf(pdf_path):
    print("\n========== PDF 渲染 ==========")

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    if SAVE_RAW:
        RAW_DIR.mkdir(parents=True, exist_ok=True)

    pdf_stem = pdf_path.stem
    tasks = []

    scale = PDF_DPI / 72
    matrix = fitz.Matrix(scale, scale)

    with fitz.open(pdf_path) as pdf:
        total_pages = len(pdf)
        print(f"[PDF] 总页数：{total_pages}")

        for index, page in enumerate(pdf):
            page_num = index + 1
            image_name = f"{pdf_stem}_page_{page_num:04d}.png"
            image_path = IMAGE_DIR / image_name

            if not (RESUME and image_path.exists()):
                pix = page.get_pixmap(
                    matrix=matrix,
                    colorspace=fitz.csGRAY,
                    alpha=False,
                )
                pix.save(str(image_path))

            tasks.append((page_num, str(image_path), pdf_stem))
            print(f"[Render] {page_num}/{total_pages} {image_name}")

    return tasks


# ============================================================
# vLLM 批量 OCR
# ============================================================

def run_ocr(tasks, model_path):
    print("\n========== 启动 OCR（vLLM） ==========")

    todo = []
    for page_num, image_path, pdf_stem in tasks:
        lp = label_path_of(pdf_stem, page_num)
        if RESUME and lp.exists() and lp.stat().st_size > 1:
            continue
        todo.append((page_num, image_path, pdf_stem))

    skipped = len(tasks) - len(todo)
    print(f"[OCR] 待识别 {len(todo)} 页，已跳过 {skipped} 页")

    if not todo:
        return

    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
        logits_processors=[NGramPerReqLogitsProcessor],
        gpu_memory_utilization=GPU_MEM_UTIL,
        max_num_seqs=MAX_NUM_SEQS,
        max_model_len=8192,
    )

    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=MAX_TOKENS,
        extra_args=dict(
            ngram_size=30,
            window_size=90,
            whitelist_token_ids={128821, 128822},  # <td>, </td>
        ),
        skip_special_tokens=False,
    )

    success = 0
    failed = 0
    total_tokens = 0
    start_all = time.perf_counter()

    for start in range(0, len(todo), CHUNK_SIZE):
        chunk = todo[start:start + CHUNK_SIZE]

        inputs = []
        for page_num, image_path, pdf_stem in chunk:
            with Image.open(image_path) as im:
                image = im.convert("RGB")
            inputs.append({
                "prompt": PROMPT,
                "multi_modal_data": {"image": image},
            })

        t0 = time.perf_counter()
        outputs = llm.generate(inputs, sampling)
        elapsed = time.perf_counter() - t0

        chunk_tokens = 0
        for (page_num, _, pdf_stem), out in zip(chunk, outputs):
            try:
                comp = out.outputs[0]
                raw = comp.text
                chunk_tokens += len(comp.token_ids)

                # 先存原始输出，方便检查清洗是否正确
                if SAVE_RAW:
                    with open(
                        raw_path_of(pdf_stem, page_num),
                        "w",
                        encoding="utf-8",
                    ) as f:
                        f.write(raw)

                # 清洗后再存为最终标签
                text = clean_output(raw)

                with open(
                    label_path_of(pdf_stem, page_num),
                    "w",
                    encoding="utf-8",
                ) as f:
                    f.write(text + "\n")
                success += 1
            except Exception as e:
                failed += 1
                print(f"[OCR] 第 {page_num} 页失败：{e}")

        total_tokens += chunk_tokens
        print(
            f"[OCR] {min(start + CHUNK_SIZE, len(todo))}/{len(todo)} | "
            f"本批 {len(chunk)} 页 | Tokens: {chunk_tokens} | "
            f"耗时: {elapsed:.1f}s | "
            f"速度: {chunk_tokens / max(elapsed, 1e-6):.1f} tokens/s"
        )

    total = time.perf_counter() - start_all
    print("\n========== OCR 统计 ==========")
    print(f"成功：{success}  失败：{failed}  跳过：{skipped}")
    print(f"总耗时：{total:.1f}s  平均：{total_tokens / max(total, 1e-6):.1f} tokens/s")


# ============================================================
# 打包
# ============================================================

def make_zip():
    print("\n========== 打包数据集 ==========")

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in DATA_DIR.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(BASE_DIR))

    print(f"[ZIP] 打包完成：{ZIP_PATH}")
    print(f"[ZIP] 文件大小：{ZIP_PATH.stat().st_size / 1024 / 1024:.2f} MB")


# ============================================================
# 主程序
# ============================================================

def main():
    print("====================================")
    print("   DeepSeek-OCR PDF to MD (vLLM)")
    print("====================================")

    model_path = download_model()
    pdf_path = download_pdf()

    tasks = render_pdf(pdf_path)
    if not tasks:
        raise RuntimeError("PDF 没有可处理的页面")

    run_ocr(tasks, model_path)
    make_zip()

    print("\n====================================")
    print("任务结束")
    print(f"图片目录：{IMAGE_DIR}")
    print(f"标签目录：{LABEL_DIR}")
    print(f"数据集压缩包：{ZIP_PATH}")
    print("====================================")


if __name__ == "__main__":
    main()