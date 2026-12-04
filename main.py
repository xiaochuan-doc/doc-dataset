
import os

# 必须在导入 transformers 之前设置，使用独立的模型代码缓存目录
from pathlib import Path

BASE_DIR = Path.cwd()
os.environ["HF_MODULES_CACHE"] = str(
    (BASE_DIR / ".hf_modules_patched").resolve()
)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import time
import traceback
import multiprocessing as mp
import queue
import zipfile
import shutil

import torch
import fitz

from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModel, AutoTokenizer


# ============================================================
# 配置
# ============================================================

# PDF 数据集
PDF_REPO = "xiaochuan-dev/raw-pdf"
PDF_FILENAME = "26李林880题-试题册（数一）.pdf"

# OCR 模型
MODEL_ID = "deepseek-ai/DeepSeek-OCR"
MODEL_DIR = BASE_DIR / "models" / "DeepSeek-OCR"

# GPU 配置
GPU_IDS = [0, 1]

# PDF 渲染
PDF_DPI = 200

# 模型精度
DTYPE = torch.float16

# OCR 提示词
PROMPT = "<image>\nConvert the document to markdown."

# 输出目录
DATA_DIR = BASE_DIR / "data"
IMAGE_DIR = DATA_DIR / "images"
LABEL_DIR = DATA_DIR / "labels"

# 临时目录
TEMP_DIR = BASE_DIR / "ocr_temp"

# ZIP
ZIP_PATH = BASE_DIR / "data.zip"


# ============================================================
# 修复 DeepSeek-OCR 的 dtype 冲突
# ============================================================

def patch_model_code(model_dir):
    """
    修复官方 modeling_deepseekocr.py 中的 masked_scatter_。

    原始代码：
        inputs_embeds[idx].masked_scatter_(
            images_seq_mask[idx].unsqueeze(-1).cuda(),
            images_in_this_batch
        )

    修复后：
        将视觉特征转换为 inputs_embeds 的 device 和 dtype。
    """

    source_file = model_dir / "modeling_deepseekocr.py"

    if not source_file.exists():
        raise FileNotFoundError(
            f"找不到模型代码：{source_file}"
        )

    source = source_file.read_text(encoding="utf-8")

    # 已经修复过
    if (
        "images_in_this_batch = images_in_this_batch.to(" in source
        and "dtype=inputs_embeds.dtype" in source
    ):
        print("[Patch] 模型 dtype 修复已经存在")
        return

    pattern = re.compile(
        r"(?m)^([ \t]*)inputs_embeds\[idx\]\.masked_scatter_"
        r"\(images_seq_mask\[idx\]\.unsqueeze\(-1\)\.cuda\(\),"
        r"\s*images_in_this_batch\)\s*$"
    )

    def replacement(match):
        indent = match.group(1)

        return (
            f"{indent}images_in_this_batch = images_in_this_batch.to(\n"
            f"{indent}    device=inputs_embeds.device,\n"
            f"{indent}    dtype=inputs_embeds.dtype,\n"
            f"{indent})\n"
            f"{indent}images_seq_mask_row = "
            f"images_seq_mask[idx].unsqueeze(-1).to(\n"
            f"{indent}    device=inputs_embeds.device\n"
            f"{indent})\n"
            f"{indent}inputs_embeds[idx].masked_scatter_(\n"
            f"{indent}    images_seq_mask_row,\n"
            f"{indent}    images_in_this_batch\n"
            f"{indent})"
        )

    patched_source, count = pattern.subn(replacement, source)

    if count != 1:
        raise RuntimeError(
            "无法自动修复模型代码！\n"
            f"找到的匹配数量：{count}\n"
            "请检查 modeling_deepseekocr.py 的版本，"
            "不能继续使用未修复的模型。"
        )

    # 原子替换文件，避免直接修改缓存中的共享文件
    temp_file = source_file.with_suffix(".patched.py")
    temp_file.write_text(patched_source, encoding="utf-8")
    os.replace(temp_file, source_file)

    print("[Patch] 成功修复 masked_scatter_ dtype 冲突")


# ============================================================
# 下载模型
# ============================================================

def download_model():
    print("\n========== 下载 OCR 模型 ==========")

    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)

    model_path = snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(MODEL_DIR),
    )

    model_path = Path(model_path)

    print(f"[Model] 模型目录：{model_path}")

    # 必须先修复代码，再启动 GPU worker
    patch_model_code(model_path)

    return model_path


# ============================================================
# 下载 PDF
# ============================================================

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

def render_pdf(pdf_path):
    print("\n========== PDF 渲染 ==========")

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)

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

            pix = page.get_pixmap(
                matrix=matrix,
                colorspace=fitz.csGRAY,
                alpha=False,
            )

            pix.save(str(image_path))

            tasks.append(
                (page_num, str(image_path), pdf_stem)
            )

            print(
                f"[Render] {page_num}/{total_pages} "
                f"{image_name}"
            )

    return tasks


# ============================================================
# 每张 GPU 的 OCR Worker
# ============================================================

def gpu_worker(gpu_id, tasks, result_queue, model_path):
    success_count = 0
    failed_count = 0

    try:
        # 每个进程绑定自己的 GPU
        torch.cuda.set_device(gpu_id)

        device = torch.device(f"cuda:{gpu_id}")

        torch.set_num_threads(4)

        print(f"\n[GPU {gpu_id}] 正在加载 Tokenizer")

        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
        )

        print(f"[GPU {gpu_id}] 正在加载模型")

        model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=DTYPE,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )

        model = model.eval().to(device)

        print(f"[GPU {gpu_id}] 模型加载完成")
        print(
            f"[GPU {gpu_id}] 分配到 "
            f"{len(tasks)} 个页面任务"
        )

        # 每张 GPU 使用独立临时目录
        worker_temp = TEMP_DIR / f"gpu_{gpu_id}"
        worker_temp.mkdir(parents=True, exist_ok=True)

        for page_num, image_path, pdf_stem in tasks:

            print(
                f"\n[GPU {gpu_id}] 正在识别 "
                f"{pdf_stem} 第 {page_num} 页"
            )

            try:
                start_time = time.perf_counter()

                # 官方 infer 接口
                result = model.infer(
                    tokenizer,
                    prompt=PROMPT,
                    image_file=image_path,
                    output_path=str(worker_temp),
                    base_size=1024,
                    image_size=640,
                    crop_mode=True,
                    save_results=False,
                    eval_mode=True,
                )

                torch.cuda.synchronize(device)

                elapsed = time.perf_counter() - start_time

                if result is None:
                    result = ""

                result = str(result).strip()

                # 保存 Markdown
                label_name = (
                    f"{pdf_stem}_page_{page_num:04d}.md"
                )

                label_path = LABEL_DIR / label_name

                with open(
                    label_path,
                    "w",
                    encoding="utf-8",
                ) as f:
                    f.write(result + "\n")

                # Token 统计
                token_count = len(
                    tokenizer.encode(
                        result,
                        add_special_tokens=False,
                    )
                )

                speed = (
                    token_count / elapsed
                    if elapsed > 0
                    else 0
                )

                print(
                    f"[GPU {gpu_id}] 第 {page_num} 页完成 | "
                    f"Tokens: {token_count} | "
                    f"耗时: {elapsed:.2f}s | "
                    f"速度: {speed:.2f} tokens/s"
                )

                success_count += 1

            except Exception:
                failed_count += 1

                print(
                    f"\n[GPU {gpu_id}] "
                    f"第 {page_num} 页失败"
                )

                traceback.print_exc()

        del model
        del tokenizer

        torch.cuda.empty_cache()

    except Exception:
        print(f"\n[GPU {gpu_id}] Worker 启动失败")
        traceback.print_exc()

        failed_count = len(tasks) - success_count

    finally:
        result_queue.put(
            (gpu_id, success_count, failed_count)
        )


# ============================================================
# 启动多 GPU 数据并行
# ============================================================

def run_multi_gpu(tasks, model_path):
    print("\n========== 启动多 GPU OCR ==========")

    gpu_count = torch.cuda.device_count()

    print(f"[CUDA] 检测到 {gpu_count} 张 GPU")

    if gpu_count == 0:
        raise RuntimeError("没有检测到 CUDA GPU")

    for gpu_id in GPU_IDS:
        if gpu_id >= gpu_count:
            raise RuntimeError(
                f"GPU {gpu_id} 不存在，当前只有 {gpu_count} 张 GPU"
            )

    # 轮询分配任务
    gpu_tasks = {
        gpu_id: tasks[i::len(GPU_IDS)]
        for i, gpu_id in enumerate(GPU_IDS)
    }

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()

    processes = []

    for gpu_id in GPU_IDS:
        process = ctx.Process(
            target=gpu_worker,
            args=(
                gpu_id,
                gpu_tasks[gpu_id],
                result_queue,
                str(model_path),
            ),
        )

        process.start()
        processes.append(process)

    # 等待所有 GPU 进程结束
    for process in processes:
        process.join()

    # 收集结果
    results = []

    for _ in processes:
        try:
            results.append(
                result_queue.get(timeout=15)
            )
        except queue.Empty:
            print("[Warning] 未收到某个 GPU Worker 的统计结果")

    result_queue.close()

    total_success = sum(x[1] for x in results)
    total_failed = sum(x[2] for x in results)

    print("\n========== OCR 统计 ==========")

    for gpu_id, success, failed in sorted(results):
        print(
            f"GPU {gpu_id}: "
            f"成功 {success} 页，失败 {failed} 页"
        )

    print(f"总成功：{total_success}")
    print(f"总失败：{total_failed}")

    for process in processes:
        if process.exitcode != 0:
            print(
                f"[Warning] Worker 异常退出，"
                f"exitcode={process.exitcode}"
            )


# ============================================================
# 打包数据集
# ============================================================

def make_zip():
    print("\n========== 打包数据集 ==========")

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    with zipfile.ZipFile(
        ZIP_PATH,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as zf:

        for file_path in DATA_DIR.rglob("*"):
            if file_path.is_file():
                arcname = file_path.relative_to(BASE_DIR)
                zf.write(file_path, arcname)

    print(f"[ZIP] 打包完成：{ZIP_PATH}")
    print(
        f"[ZIP] 文件大小："
        f"{ZIP_PATH.stat().st_size / 1024 / 1024:.2f} MB"
    )


# ============================================================
# 主程序
# ============================================================

def main():
    print("====================================")
    print("       DeepSeek-OCR PDF to MD")
    print("====================================")

    # 1. 下载模型并修复模型代码
    model_path = download_model()

    # 2. 下载 PDF
    pdf_path = download_pdf()

    # 3. PDF 渲染为灰度图片
    tasks = render_pdf(pdf_path)

    if not tasks:
        raise RuntimeError("PDF 没有可处理的页面")

    # 4. 双 GPU 数据并行识别
    run_multi_gpu(tasks, model_path)

    # 5. 清理临时目录
    if TEMP_DIR.exists():
        shutil.rmtree(TEMP_DIR)

    # 6. 打包
    make_zip()

    print("\n====================================")
    print("任务结束")
    print(f"图片目录：{IMAGE_DIR}")
    print(f"标签目录：{LABEL_DIR}")
    print(f"数据集压缩包：{ZIP_PATH}")
    print("====================================")


if __name__ == "__main__":
    mp.freeze_support()
    main()
