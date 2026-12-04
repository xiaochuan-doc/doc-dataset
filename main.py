
import os
import time
import zipfile
import multiprocessing as mp

from pathlib import Path

import torch
import fitz

from PIL import Image
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer


# ============================================================
# 配置
# ============================================================

# Hugging Face
HF_REPO_ID = "xiaochuan-dev/raw-pdf"
HF_REPO_TYPE = "dataset"
HF_TOKEN = None

# PDF 文件
PDF_FILES = [
    "26李林880题-试题册（数一）.pdf",
]

# DeepSeek-OCR
MODEL_PATH = "deepseek-ai/DeepSeek-OCR"

# 使用哪些 GPU
# 两张卡： [0, 1]
# 四张卡： [0, 1, 2, 3]
GPU_IDS = [0, 1]

# 模型精度
DTYPE = torch.float16

# PDF 渲染
PDF_DPI = 200

# OCR 提示词
PROMPT = "<image>\nConvert the document to markdown."

# OCR 参数
BASE_SIZE = 1024
IMAGE_SIZE = 640
CROP_MODE = True

# 输出目录
DATA_DIR = Path("./data")
IMAGE_DIR = DATA_DIR / "images"
LABEL_DIR = DATA_DIR / "labels"

# 临时目录
TEMP_DIR = Path("./ocr_temp")

# ZIP
ZIP_PATH = Path("./data.zip")

# ============================================================


def print_gpu_info():
    """显示 GPU 信息"""

    if not torch.cuda.is_available():
        raise RuntimeError("没有检测到 CUDA GPU")

    gpu_count = torch.cuda.device_count()

    print("\n========== GPU 信息 ==========")
    print(f"检测到 GPU: {gpu_count}")

    for i in range(gpu_count):

        props = torch.cuda.get_device_properties(i)

        print(
            f"GPU {i}: {props.name} | "
            f"{props.total_memory / 1024**3:.2f} GB"
        )

    print("==============================\n")

    for gpu_id in GPU_IDS:

        if gpu_id < 0 or gpu_id >= gpu_count:
            raise ValueError(f"GPU ID 无效: {gpu_id}")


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
    """将 PDF 页面渲染为灰度图片"""

    zoom = PDF_DPI / 72

    matrix = fitz.Matrix(zoom, zoom)

    pix = page.get_pixmap(
        matrix=matrix,
        colorspace=fitz.csGRAY,
        alpha=False
    )

    return Image.frombytes(
        "L",
        (pix.width, pix.height),
        pix.samples
    )


def prepare_pdf(pdf_filename):
    """
    下载 PDF 并渲染所有页面。

    返回 OCR 任务列表。
    """

    pdf_path = download_pdf(pdf_filename)

    pdf_name = Path(pdf_filename).stem

    print(f"\n========== 渲染 PDF: {pdf_name} ==========")

    doc = fitz.open(pdf_path)

    total_pages = len(doc)

    print(f"总页数: {total_pages}")

    tasks = []

    try:

        for index, page in enumerate(doc):

            page_number = index + 1

            filename = (
                f"{pdf_name}_page_{page_number:04d}"
            )

            image_path = IMAGE_DIR / f"{filename}.png"
            label_path = LABEL_DIR / f"{filename}.md"

            try:

                image = render_page(page)

                image.save(
                    image_path,
                    format="PNG"
                )

                image.close()

                tasks.append({
                    "image_path": str(image_path),
                    "label_path": str(label_path),
                    "page_number": page_number,
                    "pdf_name": pdf_name
                })

                print(
                    f"[{page_number}/{total_pages}] "
                    f"图片已保存: {image_path}"
                )

            except Exception as e:

                print(
                    f"第 {page_number} 页渲染失败: {e}"
                )

    finally:

        doc.close()

    print(f"{pdf_name} 渲染完成，共 {len(tasks)} 页")

    return tasks


# ============================================================
# GPU 工作进程
# ============================================================

def gpu_worker(gpu_id, tasks, result_queue):
    """
    一个进程对应一张 GPU。

    每个进程：
    1. 加载独立的完整模型
    2. 加载 tokenizer
    3. 处理分配到的页面
    4. 保存 Markdown
    """

    try:

        # 设置当前进程使用的 GPU
        torch.cuda.set_device(gpu_id)

        device = torch.device(f"cuda:{gpu_id}")

        print(
            f"\n[GPU {gpu_id}] "
            f"正在加载 DeepSeek-OCR..."
        )

        # 每个进程独立加载 tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True
        )

        # 每个进程加载一份完整模型
        # 不使用 device_map，不进行模型切分
        model = AutoModel.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=DTYPE
        )

        model = model.eval().to(device)

        print(
            f"[GPU {gpu_id}] 模型加载完成"
        )

        print(
            f"[GPU {gpu_id}] "
            f"分配到 {len(tasks)} 个页面任务"
        )

        # 每个 GPU 使用独立临时目录
        output_dir = TEMP_DIR / f"gpu_{gpu_id}"

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        success_count = 0
        failed_pages = []

        for task in tasks:

            image_path = task["image_path"]
            label_path = task["label_path"]
            page_number = task["page_number"]
            pdf_name = task["pdf_name"]

            print(
                f"\n[GPU {gpu_id}] "
                f"正在识别 {pdf_name} 第 {page_number} 页"
            )

            try:

                torch.cuda.synchronize(gpu_id)

                start_time = time.perf_counter()

                # OCR
                result = model.infer(
                    tokenizer,
                    prompt=PROMPT,
                    image_file=image_path,
                    output_path=str(output_dir),
                    base_size=BASE_SIZE,
                    image_size=IMAGE_SIZE,
                    crop_mode=CROP_MODE,
                    save_results=False,
                    eval_mode=True
                )

                torch.cuda.synchronize(gpu_id)

                elapsed = time.perf_counter() - start_time

                if not isinstance(result, str):

                    raise RuntimeError(
                        f"模型返回类型错误: {type(result)}"
                    )

                token_count = len(
                    tokenizer.encode(
                        result,
                        add_special_tokens=False
                    )
                )

                speed = (
                    token_count / elapsed
                    if elapsed > 0 else 0
                )

                # 保存 Markdown
                with open(
                    label_path,
                    "w",
                    encoding="utf-8"
                ) as f:

                    f.write(result)

                success_count += 1

                print(
                    f"[GPU {gpu_id}] "
                    f"第 {page_number} 页完成"
                )

                print(f"Tokens: {token_count}")
                print(f"耗时: {elapsed:.2f}s")
                print(f"速度: {speed:.2f} tokens/s")

                allocated = (
                    torch.cuda.memory_allocated(gpu_id)
                    / 1024**3
                )

                reserved = (
                    torch.cuda.memory_reserved(gpu_id)
                    / 1024**3
                )

                print(
                    f"GPU {gpu_id} 显存: "
                    f"{allocated:.2f} GB / "
                    f"已保留 {reserved:.2f} GB"
                )

            except Exception as e:

                print(
                    f"[GPU {gpu_id}] "
                    f"第 {page_number} 页失败: {e}"
                )

                failed_pages.append(
                    (pdf_name, page_number, str(e))
                )

        # 返回工作结果
        result_queue.put({
            "gpu_id": gpu_id,
            "success": success_count,
            "failed": failed_pages,
            "worker_error": None
        })

        print(
            f"\n[GPU {gpu_id}] "
            f"全部任务完成，成功 {success_count} 页"
        )

        # 释放模型
        del model
        del tokenizer

        torch.cuda.empty_cache()

    except Exception as e:

        print(
            f"\n[GPU {gpu_id}] 工作进程异常: {e}"
        )

        result_queue.put({
            "gpu_id": gpu_id,
            "success": 0,
            "failed": [],
            "worker_error": str(e)
        })


# ============================================================
# 多 GPU 数据并行调度
# ============================================================

def run_multi_gpu(tasks):
    """
    将页面任务分配给多个 GPU。

    采用轮询分配：
    GPU 0: 1, 3, 5, 7...
    GPU 1: 2, 4, 6, 8...
    """

    if not tasks:
        print("没有需要识别的页面")
        return 0, []

    gpu_count = len(GPU_IDS)

    # 创建每张 GPU 的任务列表
    gpu_tasks = {
        gpu_id: []
        for gpu_id in GPU_IDS
    }

    # 轮询分配
    for index, task in enumerate(tasks):

        gpu_id = GPU_IDS[index % gpu_count]

        gpu_tasks[gpu_id].append(task)

    print("\n========== 多 GPU 任务分配 ==========")

    for gpu_id in GPU_IDS:

        print(
            f"GPU {gpu_id}: "
            f"{len(gpu_tasks[gpu_id])} 页"
        )

    print("====================================\n")

    # 必须使用 spawn
    ctx = mp.get_context("spawn")

    result_queue = ctx.Queue()

    processes = []

    # 启动每张 GPU 对应的进程
    for gpu_id in GPU_IDS:

        assigned_tasks = gpu_tasks[gpu_id]

        if not assigned_tasks:
            continue

        process = ctx.Process(
            target=gpu_worker,
            args=(
                gpu_id,
                assigned_tasks,
                result_queue
            ),
            name=f"GPU-Worker-{gpu_id}"
        )

        process.start()

        processes.append(process)

    # 等待所有工作进程结束
    for process in processes:

        process.join()

    # 汇总结果
    total_success = 0
    all_failed = []

    for _ in processes:

        try:

            result = result_queue.get(timeout=10)

            total_success += result["success"]

            all_failed.extend(
                result["failed"]
            )

            if result["worker_error"]:

                print(
                    f"GPU {result['gpu_id']} "
                    f"进程错误: {result['worker_error']}"
                )

        except Exception as e:

            print(f"获取 GPU 工作结果失败: {e}")

    # 检查进程退出状态
    for process in processes:

        if process.exitcode != 0:

            print(
                f"警告: {process.name} "
                f"异常退出，exitcode={process.exitcode}"
            )

    result_queue.close()

    return total_success, all_failed


# ============================================================
# ZIP 打包
# ============================================================

def create_zip():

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


# ============================================================
# 主程序
# ============================================================

def main():

    # 1. GPU 检查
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

    TEMP_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 3. 下载 PDF 并渲染
    all_tasks = []

    for pdf_filename in PDF_FILES:

        tasks = prepare_pdf(pdf_filename)

        all_tasks.extend(tasks)

    print(
        f"\n全部 PDF 渲染完成，"
        f"总任务数: {len(all_tasks)}"
    )

    # 4. 多 GPU 数据并行识别
    total_success, failed_pages = run_multi_gpu(
        all_tasks
    )

    total_failed = len(failed_pages)

    # 5. 打包数据集
    create_zip()

    # 6. 最终统计
    print("\n========== 全部任务完成 ==========")

    print(f"总页面: {len(all_tasks)}")
    print(f"成功页面: {total_success}")
    print(f"失败页面: {total_failed}")

    if failed_pages:

        print("\n失败页面列表:")

        for pdf_name, page_number, error in failed_pages:

            print(
                f"{pdf_name} 第 {page_number} 页: {error}"
            )

    print(f"\n图片目录: {IMAGE_DIR}")
    print(f"标签目录: {LABEL_DIR}")
    print(f"压缩包: {ZIP_PATH.resolve()}")


if __name__ == "__main__":

    # Windows / Kaggle 均使用 spawn
    mp.freeze_support()

    main()
